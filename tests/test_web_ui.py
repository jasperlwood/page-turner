"""Phase 1 acceptance tests (Tests 1-6, 8-13 + clean exported PDF) for the local web UI."""

from __future__ import annotations

import ast
import json
import subprocess
import threading
import urllib.request
from pathlib import Path

import pymupdf
from werkzeug.serving import make_server

import pageturner.cli as cli_mod
from pageturner.cli import run_pipeline
from pageturner.models import Movement
from pageturner.web import create_app
from pageturner.web.__main__ import build_arg_parser
from pageturner.web.bar_refs import parse_bar_reference
from pageturner.web.service import _collect_warnings
from tests.synthetic.engraver import engrave_mscx_to_pdf
from tests.test_page_compression import _assert_exported_pdf_has_no_bad_soft_mask
from tests.test_turn_scoring import _render_vector_score_pdf

SYNTH_DIR = Path(__file__).parent / "synthetic"


def _make_part1_pdf(tmp_path: Path, name: str = "part1.pdf") -> Path:
    pdf_path = tmp_path / name
    engrave_mscx_to_pdf(SYNTH_DIR / "part1_rests_and_turns.mscx", pdf_path, target_dpi=150)
    return pdf_path


def _upload_pdf(client, pdf_path: Path):
    with pdf_path.open("rb") as fh:
        return client.post(
            "/api/sessions",
            data={"file": (fh, pdf_path.name)},
            content_type="multipart/form-data",
        )


def test_web_1_upload_creates_session_and_returns_turns_and_png(tmp_path: Path) -> None:
    """Acceptance 1: Uploading a synthetic PDF creates a session with pages, turns, grades, and PNGs."""
    app = create_app(work_dir=tmp_path / "sessions")
    client = app.test_client()
    pdf_path = _make_part1_pdf(tmp_path)

    resp = _upload_pdf(client, pdf_path)
    assert resp.status_code == 201
    data = resp.get_json()
    assert data["session_id"]
    assert data["output_pages"] >= 2
    assert len(data["pages"]) == data["output_pages"]
    assert len(data["turns"]) == data["output_pages"] - 1
    assert all("silence_seconds" in t and "turn_grade" in t for t in data["turns"])

    png_resp = client.get(data["pages"][0]["image_url"])
    assert png_resp.status_code == 200
    assert png_resp.data[:8] == b"\x89PNG\r\n\x1a\n"


def test_web_2_candidates_api_returns_ranked_feasible_and_infeasible(tmp_path: Path) -> None:
    """Acceptance 2: Candidates API returns ranked candidates with rest, grade, scale, spacing, feasible."""
    app = create_app(work_dir=tmp_path / "sessions")
    client = app.test_client()
    pdf_path = _make_part1_pdf(tmp_path)

    with pdf_path.open("rb") as fh:
        sess = client.post(
            "/api/sessions",
            data={"file": (fh, pdf_path.name), "include_bar_numbers": "true"},
            content_type="multipart/form-data",
        ).get_json()
    cand_resp = client.get(f"/api/sessions/{sess['session_id']}/candidates/1")
    assert cand_resp.status_code == 200
    body = cand_resp.get_json()
    cands = body["candidates"]
    assert len(cands) >= 3

    for c in cands:
        assert {"bar", "rest_seconds", "grade", "required_scale", "line_spacing_pct", "feasible"} <= set(c)
        assert isinstance(c["feasible"], bool)

    # Feasible items precede infeasible ones, sorted by score desc among feasible
    seen_infeasible = False
    feasible_scores: list[float] = []
    for c in cands:
        if c["feasible"]:
            assert not seen_infeasible
            feasible_scores.append(c["score"])
        else:
            seen_infeasible = True
    assert feasible_scores == sorted(feasible_scores, reverse=True)
    assert any(c["feasible"] is True for c in cands)
    assert any(c["feasible"] is False for c in cands)


def test_web_3_bar_reference_parser() -> None:
    """Acceptance 3: Bar-reference parser handles bare, prefixed, and movement-qualified refs & ambiguity."""
    mvts_large = [
        Movement(index=1, label="I", name="I", start_page=1, start_system=1, end_page=4, end_system=6, bar_count=250),
        Movement(index=2, label="II", name="II", start_page=5, start_system=1, end_page=7, end_system=6, bar_count=80),
    ]

    for raw in ("232", "m.232", "m232", "bar 232", "BAR  232"):
        res = parse_bar_reference(raw, mvts_large)
        assert res.ok is True, raw
        assert (res.movement_index, res.movement_label, res.bar) == (1, "I", 232)

    for raw in ("II:18", "II 18", "2:18", "2 18", "ii:m.18", "m.II 18"):
        res = parse_bar_reference(raw, mvts_large)
        assert res.ok is True, raw
        assert (res.movement_index, res.movement_label, res.bar) == (2, "II", 18)
        assert res.confirmation == "New page starts at II:18."

    start_ii = parse_bar_reference("II:1", mvts_large)
    assert start_ii.ok is True
    assert start_ii.confirmation == "New page starts at II:1 (the start of Movement II)."

    first = parse_bar_reference("I:1", mvts_large)
    assert first.ok is False
    assert "first bar of the piece" in (first.error or "")

    # Ambiguous bare bar existing in both I and II (18 <= 80 and 18 <= 250)
    amb = parse_bar_reference("18", mvts_large)
    assert amb.ok is False
    assert amb.ambiguous is True
    assert [c["bar_ref"] for c in amb.choices] == ["I:18", "II:18"]

    # Reject garbage, empty, incomplete, out-of-range
    for bad in ("abc", "", "   ", "m.", "bar", "0", "999", "III:5", "II:120"):
        res = parse_bar_reference(bad, mvts_large)
        assert res.ok is False, bad
        assert res.error


def test_web_4_non_barline_snaps_and_below_90_fix_accepted_with_warning(tmp_path: Path) -> None:
    """Manual turns are never blocked: non-barlines snap to nearest barline; <90% scale is accepted and warned."""
    app = create_app(work_dir=tmp_path / "sessions")
    client = app.test_client()
    pdf_path = _make_part1_pdf(tmp_path)

    with pdf_path.open("rb") as fh:
        sess = client.post(
            "/api/sessions",
            data={"file": (fh, pdf_path.name), "include_bar_numbers": "true"},
            content_type="multipart/form-data",
        ).get_json()
    sid = sess["session_id"]

    # Typing 4 means the new page starts at bar 4. That bar is inside the 3-6
    # multibar rest (not a barline), so the turn snaps to the barline after bar 6.
    r_nonbl = client.post(f"/api/sessions/{sid}/fix", json={"bar_ref": "4"})
    assert r_nonbl.status_code == 200
    b1 = r_nonbl.get_json()
    assert "snapped" in (b1.get("confirmation") or "").lower()
    assert any(t["cut_after_bar"] == 6 and t["locked"] for t in b1["turns"])
    snapped_turn = next(t for t in b1["turns"] if t["cut_after_bar"] == 6)
    assert any("snapped" in w.lower() for w in snapped_turn["warnings"])
    assert b1["bar_count_ok"] is True

    # Reset and verify a <90% candidate is ALSO accepted, rendered at <90% scale, and warned.
    client.post(f"/api/sessions/{sid}/reset")
    cands = client.get(f"/api/sessions/{sid}/candidates/1").get_json()["candidates"]
    below90 = next(
        c for c in cands if not c["feasible"] and c["required_scale"] < 0.90 and not c["is_piece_end"]
    )
    assert below90["selectable"] is True
    r_inf = client.post(
        f"/api/sessions/{sid}/fix",
        json={
            "movement_index": below90["movement_index"],
            "bar": below90["bar"],
            "replace_page": 1,
        },
    )
    assert r_inf.status_code == 200
    b2 = r_inf.get_json()
    assert b2["bar_count_ok"] is True
    forced_turn = next(t for t in b2["turns"] if t["cut_after_bar"] == below90["bar"])
    assert forced_turn["locked"] is True
    assert forced_turn["warnings"]
    assert any(
        any(kw in w.lower() for kw in ("shrink to", "fragment", "1-bar", "no rest"))
        for w in forced_turn["warnings"]
    )


def test_web_5_fixing_turns_preserves_locks_scale_and_bar_counts(tmp_path: Path) -> None:
    """Acceptance 5: Fixing a turn re-lays out, keeps earlier locks, >=90% scale, and valid bar counts."""
    app = create_app(work_dir=tmp_path / "sessions")
    client = app.test_client()
    pdf_path = _make_part1_pdf(tmp_path)

    with pdf_path.open("rb") as fh:
        sess = client.post(
            "/api/sessions",
            data={"file": (fh, pdf_path.name), "include_bar_numbers": "true"},
            content_type="multipart/form-data",
        ).get_json()
    sid = sess["session_id"]
    cur_t1 = sess["turns"][0]

    # Pick an alternative feasible turn on page 1
    cands1 = client.get(f"/api/sessions/{sid}/candidates/1").get_json()["candidates"]
    alt1 = next(
        c
        for c in cands1
        if c["feasible"] and (c["movement_index"], c["bar"]) != (cur_t1["movement_index"], cur_t1["cut_after_bar"])
    )
    res1 = client.post(
        f"/api/sessions/{sid}/fix",
        json={"bar_ref": alt1["page_start_ref"], "replace_page": 1},
    )
    assert res1.status_code == 200
    d1 = res1.get_json()
    assert any(t["cut_after_bar"] == alt1["bar"] and t["locked"] for t in d1["turns"])
    assert d1["min_observed_scale"] >= 0.90
    assert d1["bar_count_ok"] is True
    assert f"new page starts at {alt1['page_start_ref']}".lower() in d1["confirmation"].lower()

    # If multiple turns exist, fix a second turn and verify the first lock remains
    if d1["output_pages"] >= 3:
        cands2 = client.get(f"/api/sessions/{sid}/candidates/2").get_json()["candidates"]
        alt2 = next(c for c in cands2 if c["feasible"] and not c["is_current"])
        res2 = client.post(
            f"/api/sessions/{sid}/fix",
            json={"movement_index": alt2["movement_index"], "bar": alt2["bar"], "replace_page": 2},
        )
        if res2.status_code == 200:
            d2 = res2.get_json()
            assert any(t["cut_after_bar"] == alt1["bar"] and t["locked"] for t in d2["turns"])
            assert any(t["cut_after_bar"] == alt2["bar"] and t["locked"] for t in d2["turns"])
            assert d2["min_observed_scale"] >= 0.90
            assert d2["bar_count_ok"] is True


def test_web_6_auto_matches_cli_on_synthetic_part(tmp_path: Path) -> None:
    """Acceptance 6 (web vs CLI): Auto mode via web API matches CLI turns and bar counts identically."""
    pdf_path = _make_part1_pdf(tmp_path)
    cli_rep = run_pipeline(pdf_path, out_dir=tmp_path / "cli_out", dpi="auto", min_scale=0.90)

    app = create_app(work_dir=tmp_path / "sessions")
    client = app.test_client()
    web_rep = _upload_pdf(client, pdf_path).get_json()

    assert web_rep["output_pages"] == cli_rep["output_pages"]
    assert web_rep["bar_count_checks"] == cli_rep["bar_count_checks"]
    cli_cuts = [
        (t["movement_index"], t["orig_page"], t["orig_system"], t["cut_after_bar"], t["mid_line"])
        for t in cli_rep["turns"]
    ]
    web_cuts = [
        (t["movement_index"], t["orig_page"], t["orig_system"], t["cut_after_bar"], t["mid_line"])
        for t in web_rep["turns"]
    ]
    assert web_cuts == cli_cuts


def test_web_8_sidecar_save_and_load_roundtrip(tmp_path: Path) -> None:
    """Acceptance 8: Exporting .fixes.txt and loading it into a new session produces identical turns/pages."""
    app = create_app(work_dir=tmp_path / "sessions")
    client = app.test_client()
    pdf_path = _make_part1_pdf(tmp_path)

    s1 = _upload_pdf(client, pdf_path).get_json()
    cands1 = client.get(f"/api/sessions/{s1['session_id']}/candidates/1").get_json()["candidates"]
    alt1 = next(c for c in cands1 if c["feasible"] and not c["is_current"])
    fixed = client.post(
        f"/api/sessions/{s1['session_id']}/fix",
        json={"movement_index": alt1["movement_index"], "bar": alt1["bar"], "replace_page": 1},
    ).get_json()

    sidecar_resp = client.get(f"/api/sessions/{s1['session_id']}/sidecar")
    assert sidecar_resp.status_code == 200
    sidecar_text = sidecar_resp.data.decode("utf-8")
    locked = next(t for t in fixed["turns"] if t["locked"] and t["cut_after_bar"] == alt1["bar"])
    assert f"page starts at {locked['page_start_ref']}" in sidecar_text
    directive_lines = [ln for ln in sidecar_text.splitlines() if ln and not ln.startswith("#")]
    assert directive_lines
    assert all(not ln.startswith("turn after ") for ln in directive_lines)

    # Load into a brand-new session
    s2 = _upload_pdf(client, pdf_path).get_json()
    load_resp = client.post(
        f"/api/sessions/{s2['session_id']}/sidecar",
        json={"content": sidecar_text},
    )
    assert load_resp.status_code == 200
    reloaded = load_resp.get_json()
    assert reloaded["output_pages"] == fixed["output_pages"]
    assert [
        (t["movement_index"], t["cut_after_bar"], t["mid_line"]) for t in reloaded["turns"]
    ] == [
        (t["movement_index"], t["cut_after_bar"], t["mid_line"]) for t in fixed["turns"]
    ]
    assert reloaded["bar_count_checks"] == fixed["bar_count_checks"]


def test_web_9_multi_step_undo_restores_previous_state(tmp_path: Path) -> None:
    """Acceptance 9: Multi-step Undo restores prior turn sets cleanly."""
    app = create_app(work_dir=tmp_path / "sessions")
    client = app.test_client()
    pdf_path = _make_part1_pdf(tmp_path)

    s0 = _upload_pdf(client, pdf_path).get_json()
    sid = s0["session_id"]
    assert s0["can_undo"] is False

    cands = client.get(f"/api/sessions/{sid}/candidates/1").get_json()["candidates"]
    alt1 = next(c for c in cands if c["feasible"] and not c["is_current"])
    s1 = client.post(
        f"/api/sessions/{sid}/fix",
        json={"movement_index": alt1["movement_index"], "bar": alt1["bar"], "replace_page": 1},
    ).get_json()
    assert s1["undo_steps"] == 1

    # Second change: unlock the fixed turn
    s2 = client.post(
        f"/api/sessions/{sid}/unlock",
        json={"movement_index": alt1["movement_index"], "bar": alt1["bar"]},
    ).get_json()
    assert s2["undo_steps"] == 2
    assert s2["turns"] == s0["turns"]

    # Undo step 2 -> back to s1
    u1 = client.post(f"/api/sessions/{sid}/undo")
    assert u1.status_code == 200
    d_u1 = u1.get_json()
    assert d_u1["turns"] == s1["turns"]
    assert d_u1["undo_steps"] == 1

    # Undo step 1 -> back to s0
    u2 = client.post(f"/api/sessions/{sid}/undo")
    assert u2.status_code == 200
    d_u2 = u2.get_json()
    assert d_u2["turns"] == s0["turns"]
    assert d_u2["can_undo"] is False


def test_web_10_checks_and_warnings_present_and_mismatch_blocks_download(tmp_path: Path) -> None:
    """Acceptance 10: Every layout response includes checks & warnings; mismatch blocks PDF download."""
    app = create_app(work_dir=tmp_path / "sessions")
    client = app.test_client()
    pdf_path = _make_part1_pdf(tmp_path)

    with pdf_path.open("rb") as fh:
        sess = client.post(
            "/api/sessions",
            data={"file": (fh, pdf_path.name), "include_bar_numbers": "true"},
            content_type="multipart/form-data",
        ).get_json()
    sid = sess["session_id"]
    assert isinstance(sess["bar_count_checks"], list) and len(sess["bar_count_checks"]) == 1
    assert isinstance(sess["warnings"], list)
    assert sess["bar_count_ok"] is True

    # Simulate a bar-count mismatch in the session report and verify /download is blocked (409)
    rep_path = tmp_path / "sessions" / sid / f"{pdf_path.stem}_report.json"
    rep_data = json.loads(rep_path.read_text(encoding="utf-8"))
    rep_data["bar_count_checks"][0]["matched"] = False
    rep_data["bar_count_checks"][0]["output_bars"] -= 1
    rep_path.write_text(json.dumps(rep_data), encoding="utf-8")

    bad_sess = client.get(f"/api/sessions/{sid}").get_json()
    assert bad_sess["bar_count_ok"] is False
    assert any("mismatch" in w.lower() for w in bad_sess["warnings"])

    dl_bad = client.get(f"/api/sessions/{sid}/download")
    assert dl_bad.status_code == 409


def test_web_clean_exported_pdf_has_no_footers_or_percentages(tmp_path: Path) -> None:
    """Dec 14 requirement: Web-exported PDF has no added page numbers or percentages; bar numbers stay."""
    app = create_app(work_dir=tmp_path / "sessions")
    client = app.test_client()
    pdf_path = _make_part1_pdf(tmp_path)

    with pdf_path.open("rb") as fh:
        sess = client.post(
            "/api/sessions",
            data={"file": (fh, pdf_path.name), "include_bar_numbers": "true"},
            content_type="multipart/form-data",
        ).get_json()
    dl = client.get(f"/api/sessions/{sess['session_id']}/download")
    assert dl.status_code == 200
    assert dl.data.startswith(b"%PDF")

    with pymupdf.open(stream=dl.data, filetype="pdf") as doc:
        assert len(doc) == sess["output_pages"]
        for pg_idx, page in enumerate(doc, start=1):
            txt = page.get_text("text")
            assert f"p. {pg_idx}" not in txt
            assert "%" not in txt
            # Added/kept bar numbers remain on the page
            words = [w[4] for w in page.get_text("words")]
            assert any(w.isdigit() for w in words)


def test_web_11_default_bind_0000_and_non_localhost_request(tmp_path: Path) -> None:
    """Acceptance 11: Default host is 0.0.0.0; non-localhost Host requests receive page & static assets."""
    parser = build_arg_parser()
    assert parser.parse_args([]).host == "0.0.0.0"

    app = create_app(work_dir=tmp_path / "sessions")
    srv = make_server("127.0.0.1", 0, app)
    port = srv.server_port
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        for path in ("/", "/static/style.css", "/static/app.js"):
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                headers={"Host": f"192.168.1.42:{port}"},
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                assert resp.status == 200
                assert len(resp.read()) > 50
    finally:
        srv.shutdown()
        srv.server_close()


def test_upload_error_stays_on_the_page_and_is_shown() -> None:
    """A failed upload must not submit the form, and the server's error stays on screen."""
    web_dir = Path(__file__).resolve().parent.parent / "src" / "pageturner" / "web" / "static"
    html = (web_dir / "index.html").read_text(encoding="utf-8")
    script = (web_dir / "app.js").read_text(encoding="utf-8")
    assert html.find('id="feedbackBanner"') < html.find('id="workspaceView"')
    assert 'id="uploadForm"' in html
    button = html[html.find('id="startAutoBtn"') - 20 : html.find('id="startAutoBtn"') + 90]
    assert 'type="submit"' in button
    assert "e.preventDefault()" in script
    assert 'getElementById("uploadForm")' in script
    assert 'showFeedback("error", (data && data.error)' in script


def test_web_12_no_outbound_network_references_or_calls() -> None:
    """Acceptance 12: Static assets reference no external hosts; web Python modules make no outbound calls."""
    web_dir = Path(__file__).resolve().parent.parent / "src" / "pageturner" / "web"
    static_dir = web_dir / "static"

    for asset in static_dir.iterdir():
        if asset.is_file():
            txt = asset.read_text(encoding="utf-8")
            assert "http://" not in txt.lower(), asset.name
            assert "https://" not in txt.lower(), asset.name
            assert "//cdn" not in txt.lower(), asset.name

    forbidden_modules = {"urllib", "requests", "httpx", "aiohttp", "http.client", "ftplib"}
    for py_file in web_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_modules
                    assert alias.name not in forbidden_modules
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_modules
                assert node.module not in forbidden_modules
            elif isinstance(node, ast.Attribute) and node.attr in ("connect", "create_connection"):
                raise AssertionError(f"Unexpected outbound socket call {node.attr} in {py_file.name}")


def test_web_13_privacy_no_music_or_sidecar_files_untracked() -> None:
    """Acceptance 13: Repo working tree has no music PDFs, PNGs, or sidecars outside gitignored dirs."""
    repo_root = Path(__file__).resolve().parent.parent
    out = subprocess.check_output(
        ["git", "-C", str(repo_root), "status", "--porcelain"],
        text=True,
    )
    for line in out.splitlines():
        path_str = line[3:].strip().lower()
        assert not path_str.endswith(".pdf"), line
        assert not path_str.endswith(".png"), line
        assert not path_str.endswith(".pageturner.json"), line
        assert not path_str.endswith(".fixes.txt"), line


def test_web_warning_reasons_never_blank_and_multi_second_names_factor() -> None:
    """Turn warnings always include text after '—', and >=2s rests name the lowering factor."""
    report = {
        "tempo_sections": [],
        "flagged_crossings": [],
        "pages": [{"output_page": 2, "scale": 0.93}],
        "turns": [
            {
                "movement_label": "I",
                "cut_after_bar": 90,
                "mid_line": True,
                "flags": ["slur_crossing", "mid_line"],
                "turn_grade": "bad",
                "reason": "slur/tie crosses turn",
            }
        ],
        "needs_decision": [
            {
                "output_page": 1,
                "movement_label": "I",
                "cut_after_bar": 10,
                "silence_seconds": 0.0,
                "turn_grade": "bad",
                "why_chosen": "pickup in last beat",
            },
            {
                "output_page": 2,
                "movement_label": "I",
                "cut_after_bar": 90,
                "silence_seconds": 4.2,
                "turn_grade": "bad",
                "why_chosen": "slur/tie crosses turn",
            },
            {
                "output_page": 3,
                "movement_label": "I",
                "cut_after_bar": 110,
                "silence_seconds": 0.4,
                "turn_grade": "bad",
                "why_chosen": "",
            },
        ],
    }
    warnings = _collect_warnings(report, [])
    assert len(warnings) == 3
    for w in warnings:
        assert " — " in w
        assert w.split(" — ", 1)[1].strip() != ""

    assert "pickup in last beat" in warnings[0]
    assert "Poor/tight" not in warnings[1]
    assert "Turn warning" in warnings[1]
    assert "slur/tie crosses turn" in warnings[1]
    assert "mid-line cut" in warnings[1]
    assert "scaled to 93%" in warnings[1]
    assert "short rest" in warnings[2]


def test_web_no_turn_here_re_lays_from_auto_turn_and_sidecar_roundtrips(tmp_path: Path) -> None:
    """Removing a turn forbids that page start and re-lays from that point."""
    app = create_app(work_dir=tmp_path / "sessions")
    client = app.test_client()
    pdf_path = _make_part1_pdf(tmp_path)

    s0 = _upload_pdf(client, pdf_path).get_json()
    sid = s0["session_id"]
    first_auto = s0["turns"][0]
    assert first_auto["locked"] is False

    res = client.post(
        f"/api/sessions/{sid}/no_turn",
        json={"movement_index": first_auto["movement_index"], "bar": first_auto["cut_after_bar"]},
    )
    assert res.status_code == 200
    s1 = res.get_json()
    assert not any(
        t["movement_index"] == first_auto["movement_index"]
        and t["cut_after_bar"] == first_auto["cut_after_bar"]
        for t in s1["turns"]
    )
    assert {
        "movement_index": first_auto["movement_index"],
        "bar": first_auto["cut_after_bar"],
    } in s1["forbidden_turns"]
    assert s1["bar_count_ok"] is True
    assert s1["min_observed_scale"] >= 0.90

    sidecar_txt = client.get(f"/api/sessions/{sid}/sidecar").data.decode("utf-8")
    assert f"no page starts at {first_auto['page_start_ref']}" in sidecar_txt

    s_new = _upload_pdf(client, pdf_path).get_json()
    reloaded = client.post(
        f"/api/sessions/{s_new['session_id']}/sidecar",
        json={"content": sidecar_txt},
    ).get_json()
    assert [
        (t["movement_index"], t["cut_after_bar"], t["mid_line"]) for t in reloaded["turns"]
    ] == [
        (t["movement_index"], t["cut_after_bar"], t["mid_line"]) for t in s1["turns"]
    ]
    assert reloaded["forbidden_turns"] == s1["forbidden_turns"]


def test_web_replan_from_here_locks_prior_offers_top_alts_and_chains(tmp_path: Path) -> None:
    """Re-plan from page P locks prior pages, offers <=3 ranked alts, accepts bar ref, and re-lays after."""
    app = create_app(work_dir=tmp_path / "sessions")
    client = app.test_client()
    pdf_path = _make_part1_pdf(tmp_path)

    s0 = _upload_pdf(client, pdf_path).get_json()
    sid = s0["session_id"]

    cands_p1 = client.get(f"/api/sessions/{sid}/candidates/1").get_json()
    top_alts = cands_p1["top_alternatives"]
    assert 1 <= len(top_alts) <= 3
    for alt in top_alts:
        assert alt["feasible"] and not alt["is_current"]
        assert "rest_seconds" in alt and "scale_pct" in alt
        assert alt["grade"] in ("bad", "poor", "ok", "good", "excellent")

    alt1 = top_alts[0]
    r1 = client.post(
        f"/api/sessions/{sid}/replan",
        json={"page": 1, "movement_index": alt1["movement_index"], "bar": alt1["bar"]},
    )
    assert r1.status_code == 200
    s1 = r1.get_json()
    assert s1["turns"][0]["cut_after_bar"] == alt1["bar"]
    assert s1["turns"][0]["locked"] is True

    # Page-by-page chaining: if page 2 exists, re-plan page 2 by typing a bar_ref and verify p1 stays locked
    if s1["output_pages"] >= 3:
        cands_p2 = client.get(f"/api/sessions/{sid}/candidates/2").get_json()["top_alternatives"]
        if cands_p2:
            alt2 = cands_p2[0]
            r2 = client.post(
                f"/api/sessions/{sid}/replan",
                json={"page": 2, "bar_ref": alt2["page_start_ref"]},
            )
            assert r2.status_code == 200
            s2 = r2.get_json()
            assert s2["turns"][0]["cut_after_bar"] == alt1["bar"]
            assert s2["turns"][0]["locked"] is True
            assert s2["turns"][1]["cut_after_bar"] == alt2["bar"]
            assert s2["turns"][1]["locked"] is True

            # Now re-plan from page 1 again with a different turn -> downstream user lock (alt2) is STILL kept!
            alt1_b = next(
                (c for c in top_alts if c["bar"] != alt1["bar"]),
                None,
            )
            if alt1_b is not None:
                r3 = client.post(
                    f"/api/sessions/{sid}/replan",
                    json={"page": 1, "bar_ref": alt1_b["page_start_ref"]},
                )
                assert r3.status_code == 200
                s3 = r3.get_json()
                assert {"movement_index": alt1_b["movement_index"], "bar": alt1_b["bar"]} in s3["fixed_turns"]
                assert {"movement_index": alt2["movement_index"], "bar": alt2["bar"]} in s3["fixed_turns"]


def test_web_reset_to_auto_and_undo_steps_back_through_all_changes(tmp_path: Path) -> None:
    """Reset to Auto restores auto layout, and Undo steps back through every change including Reset."""
    app = create_app(work_dir=tmp_path / "sessions")
    client = app.test_client()

    html = client.get("/").data.decode("utf-8")
    assert 'id="listUndoBtn"' in html
    assert 'id="resetAutoBtn"' in html
    assert 'id="panelBarRefForm"' in html

    pdf_path = _make_part1_pdf(tmp_path)
    s0 = _upload_pdf(client, pdf_path).get_json()
    sid = s0["session_id"]

    # Step 1: Remove first auto turn
    t0 = s0["turns"][0]
    s1 = client.post(
        f"/api/sessions/{sid}/no_turn",
        json={"movement_index": t0["movement_index"], "bar": t0["cut_after_bar"]},
    ).get_json()
    assert s1["undo_steps"] == 1
    assert s1["has_overrides"] is True

    # Step 2: Re-plan page 1 to a top alternative
    alt1 = client.get(f"/api/sessions/{sid}/candidates/1").get_json()["top_alternatives"][0]
    s2 = client.post(
        f"/api/sessions/{sid}/replan",
        json={"page": 1, "movement_index": alt1["movement_index"], "bar": alt1["bar"]},
    ).get_json()
    assert s2["undo_steps"] == 2

    # Step 3: Reset to Auto
    s3 = client.post(f"/api/sessions/{sid}/reset").get_json()
    assert s3["turns"] == s0["turns"]
    assert s3["has_overrides"] is False
    assert s3["undo_steps"] == 3

    # Step 4..6: Undo all 3 changes one by one
    u3 = client.post(f"/api/sessions/{sid}/undo").get_json()
    assert u3["turns"] == s2["turns"]
    assert u3["undo_steps"] == 2

    u2 = client.post(f"/api/sessions/{sid}/undo").get_json()
    assert u2["turns"] == s1["turns"]
    assert u2["undo_steps"] == 1

    u1 = client.post(f"/api/sessions/{sid}/undo").get_json()
    assert u1["turns"] == s0["turns"]
    assert u1["can_undo"] is False


def test_web_user_turn_no_rest_below_90_and_clean_pdf(tmp_path: Path) -> None:
    """User turn with 0s rest and <90% scale is accepted, warns in UI, passes bar checks, and keeps PDF clean."""
    # 20 continuous busy systems (4 bars/system = 80 bars, zero rests anywhere).
    # Page 1 capacity is ~9 lines @ 100%. Typing 65 puts bar 65 at the top of the new
    # page (the turn is after bar 64, line 16) and forces ~67% (<90%) with 0s rest.
    specs = [[{"kind": "busy"} for _ in range(4)] for _ in range(20)]
    pdf_path = tmp_path / "busy_20.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8, time_sig="4/4")

    app = create_app(work_dir=tmp_path / "sessions")
    client = app.test_client()
    s0 = _upload_pdf(client, pdf_path).get_json()
    sid = s0["session_id"]

    res = client.post(
        f"/api/sessions/{sid}/fix",
        json={"bar_ref": "65", "replace_page": 1},
    )
    assert res.status_code == 200
    s1 = res.get_json()
    assert s1["bar_count_ok"] is True
    assert s1["min_observed_scale"] < 0.90
    t64 = next(t for t in s1["turns"] if t["cut_after_bar"] == 64)
    assert t64["locked"] is True
    warn_joined = " | ".join(t64["warnings"])
    assert "No rest here (0 s)" in warn_joined
    assert "shrink to" in warn_joined

    # Exported PDF remains clean (no UI warnings baked into PDF)
    dl = client.get(f"/api/sessions/{sid}/download")
    assert dl.status_code == 200
    with pymupdf.open(stream=dl.data, filetype="pdf") as doc:
        full_text = "\n".join(pg.get_text("text") for pg in doc)
        assert "No rest here" not in full_text
        assert "shrink to" not in full_text
        assert "%" not in full_text


def test_web_user_turn_overflows_to_new_page_when_cannot_fit_at_any_scale(tmp_path: Path) -> None:
    """When a user turn span cannot fit even at manual_min_scale (<50%), overflow breaks before it cleanly."""
    # 24 systems of busy notes (96 bars): 24 lines cannot fit on 1 page even at 50% scale (~39% needed).
    # Typing 85 puts bar 85 at the top of the new page, so page 2 ends at the turn after bar 84.
    specs = [[{"kind": "busy"} for _ in range(4)] for _ in range(24)]
    pdf_path = tmp_path / "busy_24_overflow.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8, time_sig="4/4")

    app = create_app(work_dir=tmp_path / "sessions")
    client = app.test_client()
    s0 = _upload_pdf(client, pdf_path).get_json()
    sid = s0["session_id"]

    res = client.post(
        f"/api/sessions/{sid}/fix",
        json={"bar_ref": "85", "replace_page": 1},
    )
    assert res.status_code == 200
    s1 = res.get_json()
    assert s1["bar_count_ok"] is True
    t84 = next(t for t in s1["turns"] if t["cut_after_bar"] == 84)
    assert t84["locked"] is True
    assert t84["output_page"] >= 2
    assert any("overflow" in w.lower() for w in t84["warnings"])


def test_web_auto_planning_replan_keep_user_turns_and_undo_reset_remove_them(tmp_path: Path) -> None:
    """User turns stay locked across Re-plan from here & auto planning, and are removed by Undo/Reset."""
    specs = [[{"kind": "busy"} for _ in range(4)] for _ in range(22)]
    specs[5][2] = {"kind": "whole_rest"}
    specs[5][3] = {"kind": "whole_rest"}  # bar 24 good rest
    specs[12][2] = {"kind": "whole_rest"}
    specs[12][3] = {"kind": "whole_rest"}  # bar 52 good rest
    specs[19][2] = {"kind": "whole_rest"}
    specs[19][3] = {"kind": "whole_rest"}  # bar 80 good rest
    pdf_path = tmp_path / "lock_keep.pdf"
    _render_vector_score_pdf(pdf_path, specs, systems_per_page=8, time_sig="4/4")

    app = create_app(work_dir=tmp_path / "sessions")
    client = app.test_client()
    s0 = _upload_pdf(client, pdf_path).get_json()
    sid = s0["session_id"]

    # Lock a page start at bar 77 (the turn after bar 76). System 19 cannot fit on page 1 at >=90%.
    r_lock = client.post(f"/api/sessions/{sid}/fix", json={"bar_ref": "77"})
    assert r_lock.status_code == 200
    s1 = r_lock.get_json()
    t76 = next(t for t in s1["turns"] if t["cut_after_bar"] == 76)
    assert t76["locked"] is True and t76["output_page"] >= 2

    # Re-plan page 1 so bar 21 starts the next page. The page start at bar 77 stays locked.
    r_replan = client.post(f"/api/sessions/{sid}/replan", json={"page": 1, "bar_ref": "21"})
    assert r_replan.status_code == 200
    s2 = r_replan.get_json()
    assert any(t["cut_after_bar"] == 20 and t["locked"] for t in s2["turns"])
    assert any(t["cut_after_bar"] == 76 and t["locked"] for t in s2["turns"])
    assert s2["bar_count_ok"] is True

    # Reset to Auto removes all user locks, Undo brings them back, second Undo restores 76-only, third Undo -> s0
    s_reset = client.post(f"/api/sessions/{sid}/reset").get_json()
    assert s_reset["turns"] == s0["turns"]
    assert s_reset["fixed_turns"] == []
    assert s_reset["bar_count_ok"] is True

    s_u1 = client.post(f"/api/sessions/{sid}/undo").get_json()
    assert any(t["cut_after_bar"] == 76 and t["locked"] for t in s_u1["turns"])
    s_u2 = client.post(f"/api/sessions/{sid}/undo").get_json()
    assert s_u2["fixed_turns"] == [{"movement_index": 1, "bar": 76}]
    s_u3 = client.post(f"/api/sessions/{sid}/undo").get_json()
    assert s_u3["turns"] == s0["turns"]


def test_web_edits_never_rerun_detection(tmp_path: Path, monkeypatch) -> None:
    """Turn fix, replan, no_turn, undo, and reset reuse cached analysis and never re-run detection."""
    app = create_app(work_dir=tmp_path / "sessions")
    client = app.test_client()
    pdf_path = _make_part1_pdf(tmp_path)

    s0 = _upload_pdf(client, pdf_path).get_json()
    sid = s0["session_id"]

    def _boom(*args, **kwargs):
        raise AssertionError("Detection must not run during turn edits!")

    for mod_attr in (
        "detect_all_systems",
        "detect_system_barlines",
        "analyze_systems_symbols",
        "reconcile_movements_and_bar_numbers",
    ):
        monkeypatch.setattr(cli_mod, mod_attr, _boom)

    cands = client.get(f"/api/sessions/{sid}/candidates/1").get_json()["candidates"]
    alt = next(c for c in cands if not c["is_current"] and not c["is_piece_end"])

    r_fix = client.post(f"/api/sessions/{sid}/fix", json={"bar_ref": alt["page_start_ref"], "replace_page": 1})
    assert r_fix.status_code == 200 and r_fix.get_json()["bar_count_ok"]

    # Also test cold _mem_cache hydration from disk cache
    app.config["SESSION_MANAGER"]._mem_cache.clear()
    r_replan = client.post(
        f"/api/sessions/{sid}/replan",
        json={"page": 1, "bar_ref": s0["turns"][0]["page_start_ref"]},
    )
    assert r_replan.status_code == 200 and r_replan.get_json()["bar_count_ok"]

    t0 = r_replan.get_json()["turns"][0]
    r_noturn = client.post(f"/api/sessions/{sid}/no_turn", json={"movement_index": t0["movement_index"], "bar": t0["cut_after_bar"]})
    assert r_noturn.status_code == 200 and r_noturn.get_json()["bar_count_ok"]

    r_undo = client.post(f"/api/sessions/{sid}/undo")
    assert r_undo.status_code == 200 and r_undo.get_json()["bar_count_ok"]

    r_reset = client.post(f"/api/sessions/{sid}/reset")
    assert r_reset.status_code == 200 and r_reset.get_json()["bar_count_ok"]


def test_download_when_working_directory_is_not_the_repo(tmp_path: Path, monkeypatch) -> None:
    """A relative session directory is stored as one absolute path, so download does not look under the package."""
    work = tmp_path / "elsewhere"
    work.mkdir()
    monkeypatch.chdir(work)
    app = create_app(work_dir=Path("out") / "web_sessions")
    session_root = app.config["SESSION_MANAGER"].work_dir
    assert session_root.is_absolute()
    assert session_root == (work / "out" / "web_sessions").resolve()

    client = app.test_client()
    created = _upload_pdf(client, _make_part1_pdf(tmp_path))
    assert created.status_code == 201
    sid = created.get_json()["session_id"]

    exported = client.get(f"/api/sessions/{sid}/sidecar")
    assert exported.status_code == 200
    assert b"page starts at" in exported.data

    downloaded = client.get(f"/api/sessions/{sid}/download")
    assert downloaded.status_code == 200
    assert downloaded.data.startswith(b"%PDF")
    written = list((session_root / sid).glob("*_ipad.pdf"))
    assert len(written) == 1
    assert written[0].is_absolute()
    assert written[0].read_bytes() == downloaded.data
    assert not (Path(app.root_path) / "out" / "web_sessions" / sid).exists()
    _assert_exported_pdf_has_no_bad_soft_mask(written[0])


def test_web_page_start_wording_edges_and_old_sidecar_round_trip(tmp_path: Path) -> None:
    """Typing a bar names the first bar of the new page. An old sidecar still makes that turn."""
    app = create_app(work_dir=tmp_path / "sessions")
    client = app.test_client()
    html = client.get("/").data.decode("utf-8")
    assert "New page starts at bar:" in html
    assert "first bar of the new page" in html
    js = client.get("/static/app.js").data.decode("utf-8")
    assert "New page starts at" in js
    assert "No new page here" in js

    pdf_path = _make_part1_pdf(tmp_path)
    s0 = _upload_pdf(client, pdf_path).get_json()
    sid = s0["session_id"]

    missing = client.post(f"/api/sessions/{sid}/fix", json={"bar_ref": "999"})
    assert missing.status_code == 400
    assert "out of range" in missing.get_json()["error"].lower()

    first = client.post(f"/api/sessions/{sid}/fix", json={"bar_ref": "I:1"})
    assert first.status_code == 400
    assert "first bar of the piece" in first.get_json()["error"].lower()
    assert first.get_json()["turns"] == s0["turns"]

    placed = client.post(f"/api/sessions/{sid}/fix", json={"bar_ref": "I:17", "replace_page": 1})
    assert placed.status_code == 200
    body = placed.get_json()
    assert body["confirmation"] == "New page starts at I:17."
    assert any(t["cut_after_bar"] == 16 and t["locked"] and t["page_start_ref"] == "I:17" for t in body["turns"])

    fresh = _upload_pdf(client, pdf_path).get_json()
    loaded = client.post(
        f"/api/sessions/{fresh['session_id']}/sidecar",
        json={"content": "turn after I:16\nno turn after I:38\n"},
    )
    assert loaded.status_code == 200
    loaded_body = loaded.get_json()
    assert any(t["cut_after_bar"] == 16 and t["page_start_ref"] == "I:17" for t in loaded_body["turns"])
    assert {"movement_index": 1, "bar": 38} in loaded_body["forbidden_turns"]

    exported = client.get(f"/api/sessions/{fresh['session_id']}/sidecar").data.decode("utf-8")
    directives = [ln for ln in exported.splitlines() if ln and not ln.startswith("#")]
    assert "page starts at I:17" in exported
    assert "no page starts at I:39" in exported
    assert all(not ln.startswith("turn after ") and not ln.startswith("no turn after ") for ln in directives)

    again = _upload_pdf(client, pdf_path).get_json()
    reloaded = client.post(
        f"/api/sessions/{again['session_id']}/sidecar",
        json={"content": exported},
    ).get_json()
    assert [
        (t["movement_index"], t["cut_after_bar"], t["mid_line"]) for t in reloaded["turns"]
    ] == [
        (t["movement_index"], t["cut_after_bar"], t["mid_line"]) for t in loaded_body["turns"]
    ]
    assert reloaded["forbidden_turns"] == loaded_body["forbidden_turns"]


def test_web_session_toggle_include_bar_numbers_keeps_cache(tmp_path: Path) -> None:
    """Creating sessions with include_bar_numbers=False and True both succeed without cache invalidation."""
    from pageturner.cache import compute_config_sha256
    from pageturner.config import Config
    from pageturner.web.service import SessionManager

    assert compute_config_sha256(Config(include_bar_numbers=False)) == compute_config_sha256(
        Config(include_bar_numbers=True)
    )

    pdf_bytes = _make_part1_pdf(tmp_path).read_bytes()
    mgr = SessionManager(work_dir=tmp_path / "sessions")

    s_off = mgr.create_session(pdf_bytes, "part1.pdf", include_bar_numbers=False)
    assert s_off["output_pages"] >= 1
    assert "candidates" in mgr.get_candidates_for_page(s_off["session_id"], 1)

    s_on = mgr.create_session(pdf_bytes, "part1.pdf", include_bar_numbers=True)
    assert s_on["output_pages"] >= 1
    assert "candidates" in mgr.get_candidates_for_page(s_on["session_id"], 1)
