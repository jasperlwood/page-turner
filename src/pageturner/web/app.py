"""Flask routes for the local Page Turner web UI."""

from __future__ import annotations

from pathlib import Path

from flask import Flask, Response, jsonify, request, send_file

from pageturner.config import Config
from pageturner.web.service import SessionManager, SessionNotFoundError


def create_app(work_dir: str | Path | None = None, cfg: Config | None = None) -> Flask:
    """Create and configure the local Flask application."""
    static_dir = Path(__file__).resolve().parent / "static"
    app = Flask(
        __name__,
        static_folder=str(static_dir),
        static_url_path="/static",
    )
    resolved_work = Path(work_dir) if work_dir is not None else (Path.cwd() / "out" / "web_sessions")
    manager = SessionManager(work_dir=resolved_work, cfg=cfg)
    app.config["SESSION_MANAGER"] = manager

    @app.errorhandler(SessionNotFoundError)
    def _handle_not_found(exc: SessionNotFoundError) -> tuple[Response, int]:
        return (jsonify({"error": str(exc)}), 404)

    @app.get("/")
    def index() -> Response:
        return send_file(static_dir / "index.html")

    @app.post("/api/sessions")
    def api_create_session() -> tuple[Response, int]:
        uploaded = request.files.get("file")
        if uploaded is None or not uploaded.filename:
            return (jsonify({"error": "Choose a PDF file to upload."}), 400)
        raw = uploaded.read()
        if not raw or not raw.lstrip().startswith(b"%PDF"):
            return (jsonify({"error": "Uploaded file is not a valid PDF."}), 400)
        try:
            raw_inc_bn = request.form.get("include_bar_numbers")
            include_bar_numbers = (
                True
                if raw_inc_bn is None
                else raw_inc_bn.strip().lower() not in ("0", "false", "no", "off")
            )
            payload = manager.create_session(
                raw, uploaded.filename, include_bar_numbers=include_bar_numbers
            )
        except Exception as exc:
            app.logger.exception("Error creating session for %s", uploaded.filename)
            return (jsonify({"error": str(exc)}), 422)
        return (jsonify(payload), 201)

    @app.get("/api/sessions/<session_id>")
    def api_get_session(session_id: str) -> Response:
        return jsonify(manager.get_session(session_id))

    @app.get("/api/sessions/<session_id>/pages/<int:page_num>.png")
    def api_page_png(session_id: str, page_num: int) -> Response:
        png_bytes = manager.render_page_png(session_id, page_num)
        return Response(png_bytes, mimetype="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/api/sessions/<session_id>/candidates/<int:page_num>")
    def api_candidates(session_id: str, page_num: int) -> Response:
        return jsonify(manager.get_candidates_for_page(session_id, page_num))

    @app.post("/api/sessions/<session_id>/fix")
    def api_fix_turn(session_id: str) -> tuple[Response, int]:
        body = request.get_json(silent=True) or {}
        status, payload = manager.apply_turn_fix(
            session_id,
            bar_ref=body.get("bar_ref"),
            movement_index=body.get("movement_index"),
            bar=body.get("bar"),
            replace_page=body.get("replace_page"),
        )
        return (jsonify(payload), status)

    @app.post("/api/sessions/<session_id>/unlock")
    def api_unlock_turn(session_id: str) -> tuple[Response, int]:
        body = request.get_json(silent=True) or {}
        if body.get("movement_index") is None or body.get("bar") is None:
            return (jsonify({"error": "Provide movement_index and bar."}), 400)
        payload = manager.unlock_turn(session_id, int(body["movement_index"]), int(body["bar"]))
        return (jsonify(payload), 200)

    @app.post("/api/sessions/<session_id>/no_turn")
    def api_no_turn(session_id: str) -> tuple[Response, int]:
        body = request.get_json(silent=True) or {}
        if body.get("movement_index") is None or body.get("bar") is None:
            return (jsonify({"error": "Provide movement_index and bar."}), 400)
        status, payload = manager.remove_turn(session_id, int(body["movement_index"]), int(body["bar"]))
        return (jsonify(payload), status)

    @app.post("/api/sessions/<session_id>/replan")
    def api_replan_from_page(session_id: str) -> tuple[Response, int]:
        body = request.get_json(silent=True) or {}
        if body.get("page") is None:
            return (jsonify({"error": "Provide page number to re-plan from."}), 400)
        status, payload = manager.replan_from_page(
            session_id,
            int(body["page"]),
            bar_ref=body.get("bar_ref"),
            movement_index=body.get("movement_index"),
            bar=body.get("bar"),
        )
        return (jsonify(payload), status)

    @app.post("/api/sessions/<session_id>/reset")
    def api_reset_to_auto(session_id: str) -> tuple[Response, int]:
        status, payload = manager.reset_to_auto(session_id)
        return (jsonify(payload), status)

    @app.post("/api/sessions/<session_id>/undo")
    def api_undo(session_id: str) -> tuple[Response, int]:
        status, payload = manager.undo(session_id)
        return (jsonify(payload), status)

    @app.get("/api/sessions/<session_id>/sidecar")
    def api_export_sidecar(session_id: str) -> Response:
        filename, text = manager.export_sidecar(session_id)
        return Response(
            text,
            mimetype="text/plain; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.post("/api/sessions/<session_id>/sidecar")
    def api_load_sidecar(session_id: str) -> tuple[Response, int]:
        content: str | None = None
        if "file" in request.files and request.files["file"].filename:
            content = request.files["file"].read().decode("utf-8", errors="replace")
        else:
            body = request.get_json(silent=True) or {}
            content = body.get("content")
        if content is None:
            return (jsonify({"error": "Upload a .fixes.txt sidecar file or JSON content."}), 400)
        status, payload = manager.load_sidecar(session_id, content)
        return (jsonify(payload), status)

    @app.get("/api/sessions/<session_id>/download")
    def api_download_pdf(session_id: str) -> Response | tuple[Response, int]:
        pdf_path, download_name, payload = manager.get_pdf_download_path(session_id)
        if not payload.get("bar_count_ok", False):
            return (
                jsonify(
                    {
                        "error": "Download blocked: bar-count check failed.",
                        "bar_count_checks": payload.get("bar_count_checks", []),
                        "warnings": payload.get("warnings", []),
                    }
                ),
                409,
            )
        return send_file(
            pdf_path,
            mimetype="application/pdf",
            as_attachment=True,
            download_name=download_name,
        )

    return app
