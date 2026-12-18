(function () {
  "use strict";

  const state = {
    selectedFile: null,
    session: null,
    activePage: null,
    panelMode: "fix",
    renderRev: 0,
  };

  const els = {
    fileBadge: document.getElementById("fileBadge"),
    toolbar: document.getElementById("toolbar"),
    undoBtn: document.getElementById("undoBtn"),
    listUndoBtn: document.getElementById("listUndoBtn"),
    resetAutoBtn: document.getElementById("resetAutoBtn"),
    overridesHint: document.getElementById("overridesHint"),
    saveSidecarBtn: document.getElementById("saveSidecarBtn"),
    loadSidecarInput: document.getElementById("loadSidecarInput"),
    downloadPdfBtn: document.getElementById("downloadPdfBtn"),
    newPdfBtn: document.getElementById("newPdfBtn"),
    uploadForm: document.getElementById("uploadForm"),
    uploadView: document.getElementById("uploadView"),
    dropZone: document.getElementById("dropZone"),
    pdfInput: document.getElementById("pdfInput"),
    selectedFileName: document.getElementById("selectedFileName"),
    startAutoBtn: document.getElementById("startAutoBtn"),
    pageByPageBtn: document.getElementById("pageByPageBtn"),
    modeHint: document.getElementById("modeHint"),
    workspaceView: document.getElementById("workspaceView"),
    barCountChecks: document.getElementById("barCountChecks"),
    summaryStats: document.getElementById("summaryStats"),
    warningsBanner: document.getElementById("warningsBanner"),
    warningCount: document.getElementById("warningCount"),
    toggleWarningsBtn: document.getElementById("toggleWarningsBtn"),
    warningsList: document.getElementById("warningsList"),
    feedbackBanner: document.getElementById("feedbackBanner"),
    feedbackMessage: document.getElementById("feedbackMessage"),
    feedbackActions: document.getElementById("feedbackActions"),
    barRefForm: document.getElementById("barRefForm"),
    barRefInput: document.getElementById("barRefInput"),
    workspaceGrid: document.querySelector(".workspace-grid"),
    pagesList: document.getElementById("pagesList"),
    candidatesPanel: document.getElementById("candidatesPanel"),
    panelTitle: document.getElementById("panelTitle"),
    panelSubtitle: document.getElementById("panelSubtitle"),
    panelBarRefForm: document.getElementById("panelBarRefForm"),
    panelBarRefInput: document.getElementById("panelBarRefInput"),
    panelActions: document.getElementById("panelActions"),
    topAlternativesBox: document.getElementById("topAlternativesBox"),
    candidatesList: document.getElementById("candidatesList"),
    closePanelBtn: document.getElementById("closePanelBtn"),
    loadingOverlay: document.getElementById("loadingOverlay"),
    loadingText: document.getElementById("loadingText"),
  };

  function setLoading(on, msg) {
    els.loadingText.textContent = msg || "Working...";
    els.loadingOverlay.classList.toggle("hidden", !on);
  }

  function showFeedback(kind, message, choicesOrNearest, actionKind) {
    els.feedbackActions.innerHTML = "";
    if (!message) {
      els.feedbackBanner.classList.add("hidden");
      return;
    }
    els.feedbackBanner.className = "card banner " + (kind === "error" ? "banner-error" : "banner-ok");
    els.feedbackMessage.textContent = message;
    els.feedbackBanner.classList.remove("hidden");

    if (Array.isArray(choicesOrNearest) && choicesOrNearest.length > 0) {
      choicesOrNearest.forEach((item) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn btn-small";
        const pageStartRef = actionKind === "nearest" ? item.page_start_ref : item.bar_ref;
        if (actionKind === "nearest") {
          btn.textContent = `${pageStartRef} (${item.rest_seconds}s ${item.grade}, ${item.scale_pct}%)`;
        } else {
          btn.textContent = `Movement ${item.movement_label}, bar ${item.bar} (${item.bar_ref})`;
        }
        btn.addEventListener("click", () => {
          if (state.panelMode === "replan" && state.activePage !== null) {
            replanFromPage({
              page: state.activePage,
              bar_ref: pageStartRef,
            });
          } else {
            applyFix({
              bar_ref: pageStartRef,
              replace_page: state.activePage,
            });
          }
        });
        els.feedbackActions.appendChild(btn);
      });
    }
  }

  function selectFile(file) {
    if (!file) return;
    state.selectedFile = file;
    els.selectedFileName.textContent = `Selected: ${file.name}`;
    els.startAutoBtn.disabled = false;
  }

  async function uploadAndStartAuto() {
    if (!state.selectedFile) return;
    setLoading(true, "Analysing score and computing page turns...");
    showFeedback(null, "");
    try {
      const fd = new FormData();
      fd.append("file", state.selectedFile);
      const incBnEl = document.getElementById("includeBarNumbersCheck");
      fd.append("include_bar_numbers", (!incBnEl || incBnEl.checked) ? "true" : "false");
      const res = await fetch("/api/sessions", { method: "POST", body: fd });
      let data = {};
      try {
        data = await res.json();
      } catch (parseErr) {
        data = { error: "Failed to process PDF." };
      }
      if (!res.ok) {
        showFeedback("error", (data && data.error) || "Failed to process PDF.");
        return;
      }
      state.renderRev += 1;
      state.session = data;
      state.activePage = null;
      renderSession();
    } catch (err) {
      showFeedback("error", String(err));
    } finally {
      setLoading(false);
    }
  }

  function renderSession() {
    const sess = state.session;
    if (!sess) return;

    els.uploadView.classList.add("hidden");
    els.workspaceView.classList.remove("hidden");
    els.toolbar.classList.remove("hidden");
    els.fileBadge.textContent = sess.filename;
    els.fileBadge.classList.remove("hidden");

    const undoLabel = sess.undo_steps > 0 ? `Undo (${sess.undo_steps})` : "Undo";
    [els.undoBtn, els.listUndoBtn].forEach((b) => {
      if (!b) return;
      b.disabled = !sess.can_undo;
      b.textContent = undoLabel;
    });
    const fixedCnt = (sess.fixed_turns || []).length;
    const noTurnCnt = (sess.forbidden_turns || []).length;
    if (els.resetAutoBtn) {
      els.resetAutoBtn.disabled = !sess.has_overrides;
    }
    if (els.overridesHint) {
      if (!sess.has_overrides) {
        els.overridesHint.textContent = "Auto layout";
      } else {
        const parts = [];
        if (fixedCnt) parts.push(`${fixedCnt} locked`);
        if (noTurnCnt) parts.push(`${noTurnCnt} removed`);
        els.overridesHint.textContent = parts.join(" · ") || "Modified layout";
      }
    }

    if (sess.bar_count_ok) {
      els.downloadPdfBtn.classList.remove("disabled");
      els.downloadPdfBtn.href = `/api/sessions/${sess.session_id}/download`;
    } else {
      els.downloadPdfBtn.classList.add("disabled");
      els.downloadPdfBtn.href = "#";
    }

    // Bar-count checks
    els.barCountChecks.innerHTML = "";
    (sess.bar_count_checks || []).forEach((chk) => {
      const pill = document.createElement("span");
      const ok = Boolean(chk.matched && chk.output_bars === chk.original_bars);
      pill.className = "check-pill " + (ok ? "ok" : "bad");
      pill.textContent = `Mvt ${chk.movement_label}: ${chk.output_bars}/${chk.original_bars} bars ${ok ? "OK" : "MISMATCH"}`;
      els.barCountChecks.appendChild(pill);
    });

    const minPct = Math.round((sess.min_observed_scale || 1) * 100);
    els.summaryStats.textContent = `${sess.output_pages} pages · ${sess.turn_count} turns · min scale ${minPct}%`;

    // Warnings
    const warnings = sess.warnings || [];
    els.warningCount.textContent = String(warnings.length);
    els.warningsList.innerHTML = "";
    warnings.forEach((w) => {
      const li = document.createElement("li");
      li.textContent = w;
      els.warningsList.appendChild(li);
    });
    els.warningsBanner.classList.toggle("hidden", warnings.length === 0);

    // Pages list
    els.pagesList.innerHTML = "";
    (sess.pages || []).forEach((p) => {
      const card = document.createElement("article");
      card.className = "page-card";

      const head = document.createElement("div");
      head.className = "page-card-head";
      const headLeft = document.createElement("div");
      headLeft.className = "page-card-head-left";
      headLeft.innerHTML = `<span>Page ${p.output_page} · ${p.line_count} lines · ${p.scale_pct}%</span><span class="muted small">${p.bar_span}</span>`;

      const headRight = document.createElement("div");
      headRight.className = "page-card-head-right";
      const replanBtn = document.createElement("button");
      replanBtn.type = "button";
      replanBtn.className = "btn btn-small replan-btn";
      replanBtn.textContent = "Re-plan from here";
      replanBtn.addEventListener("click", () => openCandidates(p.output_page, "replan"));
      headRight.appendChild(replanBtn);

      head.appendChild(headLeft);
      head.appendChild(headRight);
      card.appendChild(head);

      const img = document.createElement("img");
      img.className = "page-img";
      img.alt = `Output page ${p.output_page}`;
      img.src = `${p.image_url}?v=${state.renderRev}`;
      card.appendChild(img);

      if (p.turn_after) {
        const t = p.turn_after;
        const turnRow = document.createElement("div");
        turnRow.className = "turn-row";

        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "turn-btn" + (state.activePage === p.output_page ? " active" : "");
        btn.dataset.page = String(p.output_page);

        const left = document.createElement("div");
        left.innerHTML = `<strong>New page starts at ${t.page_start_ref}</strong>`;
        const right = document.createElement("div");
        right.style.display = "flex";
        right.style.gap = "0.4rem";
        right.style.alignItems = "center";

        if (t.locked) {
          const lk = document.createElement("span");
          lk.className = "lock-pill";
          lk.textContent = "LOCKED";
          right.appendChild(lk);
        }
        const secs = document.createElement("span");
        secs.className = "muted small";
        secs.textContent = `${t.silence_seconds}s`;
        right.appendChild(secs);

        const grade = document.createElement("span");
        grade.className = `grade-pill grade-${t.turn_grade}`;
        grade.textContent = t.turn_grade;
        right.appendChild(grade);

        btn.appendChild(left);
        btn.appendChild(right);
        btn.addEventListener("click", () => openCandidates(p.output_page, "fix"));

        const noTurnBtn = document.createElement("button");
        noTurnBtn.type = "button";
        noTurnBtn.className = "btn no-turn-btn";
        noTurnBtn.textContent = "No new page here";
        noTurnBtn.title = `No new page at ${t.page_start_ref}`;
        noTurnBtn.addEventListener("click", () => removeTurn(t.movement_index, t.cut_after_bar));

        turnRow.appendChild(btn);
        turnRow.appendChild(noTurnBtn);
        card.appendChild(turnRow);

        if (Array.isArray(t.warnings) && t.warnings.length > 0) {
          const warnBox = document.createElement("div");
          warnBox.className = "turn-warnings";
          warnBox.textContent = t.warnings.join(" · ");
          card.appendChild(warnBox);
        }
      }

      els.pagesList.appendChild(card);
    });

    if (state.activePage !== null && state.activePage <= sess.output_pages) {
      openCandidates(state.activePage, state.panelMode || "fix");
    } else {
      closeCandidates();
    }
  }

  function closeCandidates() {
    state.activePage = null;
    els.candidatesPanel.classList.add("hidden");
    els.workspaceGrid.classList.remove("with-panel");
  }

  function buildCandidateItem(c, pageNum, isReplanMode) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "cand-item" + (c.is_current ? " current" : "") + (!c.feasible ? " has-warn" : "");

    const top = document.createElement("div");
    top.className = "cand-top";
    top.innerHTML = `<span>New page starts at ${c.page_start_ref}${c.mid_line ? " (mid-line)" : ""}${c.is_current ? " · CURRENT" : ""}</span><span class="grade-pill grade-${c.grade}">${c.grade}</span>`;

    const meta = document.createElement("div");
    meta.className = "muted small";
    meta.textContent = `${c.rest_seconds}s rest · scale ${c.scale_pct}% · spacing ${c.line_spacing_pct}% · ${c.line_count} lines` +
      (c.warning_preview ? ` · Note: ${c.warning_preview}` : "");

    btn.appendChild(top);
    btn.appendChild(meta);
    btn.addEventListener("click", () => {
      if (isReplanMode) {
        replanFromPage({
          page: pageNum,
          movement_index: c.movement_index,
          bar: c.bar,
        });
      } else {
        applyFix({
          movement_index: c.movement_index,
          bar: c.bar,
          replace_page: pageNum,
        });
      }
    });
    return btn;
  }

  async function openCandidates(pageNum, mode) {
    if (!state.session) return;
    const isReplan = mode === "replan";
    state.activePage = pageNum;
    state.panelMode = isReplan ? "replan" : "fix";
    els.candidatesPanel.classList.remove("hidden");
    els.workspaceGrid.classList.add("with-panel");
    els.panelTitle.textContent = isReplan
      ? `Re-plan from Page ${pageNum}`
      : `Page ${pageNum} turn options`;
    els.panelSubtitle.textContent = isReplan
      ? "Turns before this page stay locked. Pick one of the next best turns or type a bar; everything after re-lays automatically."
      : "Ranked alternatives for the end of this page.";
    els.panelBarRefForm.classList.remove("hidden");
    els.panelBarRefInput.value = "";
    els.panelActions.innerHTML = "";
    els.topAlternativesBox.innerHTML = "";
    els.topAlternativesBox.classList.add("hidden");
    els.candidatesList.innerHTML = "<p class='muted'>Loading candidates...</p>";

    document.querySelectorAll(".turn-btn").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.page) === pageNum);
    });

    const res = await fetch(`/api/sessions/${state.session.session_id}/candidates/${pageNum}`);
    const data = await res.json();
    if (!res.ok) {
      els.candidatesList.innerHTML = `<p class="muted">${data.error || "Error loading candidates."}</p>`;
      return;
    }

    const pageObj = (state.session.pages || []).find((x) => x.output_page === pageNum);
    if (pageObj && pageObj.turn_after) {
      const noTurnBtn = document.createElement("button");
      noTurnBtn.type = "button";
      noTurnBtn.className = "btn btn-small btn-danger-outline";
      noTurnBtn.textContent = `No new page at ${pageObj.turn_after.page_start_ref}`;
      noTurnBtn.addEventListener("click", () =>
        removeTurn(pageObj.turn_after.movement_index, pageObj.turn_after.cut_after_bar)
      );
      els.panelActions.appendChild(noTurnBtn);

      if (pageObj.turn_after.locked) {
        const unlockBtn = document.createElement("button");
        unlockBtn.type = "button";
        unlockBtn.className = "btn btn-small";
        unlockBtn.textContent = `Unlock ${pageObj.turn_after.page_start_ref}`;
        unlockBtn.addEventListener("click", () =>
          unlockTurn(pageObj.turn_after.movement_index, pageObj.turn_after.cut_after_bar)
        );
        els.panelActions.appendChild(unlockBtn);
      }
    }

    const topAlts = data.top_alternatives || [];
    if (topAlts.length > 0) {
      els.topAlternativesBox.classList.remove("hidden");
      const title = document.createElement("div");
      title.className = "top-alt-title";
      title.textContent = isReplan ? "Next best turns (ranked):" : "Top ranked alternatives:";
      els.topAlternativesBox.appendChild(title);
      topAlts.forEach((c) => els.topAlternativesBox.appendChild(buildCandidateItem(c, pageNum, isReplan)));
    }

    els.candidatesList.innerHTML = "";
    const heading = document.createElement("div");
    heading.className = "all-cands-heading";
    heading.textContent = "All barline options on this page";
    els.candidatesList.appendChild(heading);
    (data.candidates || []).forEach((c) => {
      els.candidatesList.appendChild(buildCandidateItem(c, pageNum, isReplan));
    });
  }

  async function applyFix(payloadBody) {
    if (!state.session) return;
    setLoading(true, "Re-laying out with fixed turn...");
    try {
      const res = await fetch(`/api/sessions/${state.session.session_id}/fix`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payloadBody),
      });
      const data = await res.json();
      if (!res.ok) {
        if (data.ambiguous) {
          showFeedback("error", data.error, data.choices, "ambiguous");
        } else {
          showFeedback("error", data.error || "Could not apply turn.", data.nearest_candidates, "nearest");
        }
        return;
      }
      state.renderRev += 1;
      state.session = data;
      renderSession();
      showFeedback("ok", data.confirmation || "Turn updated.");
    } catch (err) {
      showFeedback("error", String(err));
    } finally {
      setLoading(false);
    }
  }

  async function removeTurn(movementIndex, bar) {
    if (!state.session) return;
    setLoading(true, "Removing turn and re-laying out from this point...");
    try {
      const res = await fetch(`/api/sessions/${state.session.session_id}/no_turn`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ movement_index: movementIndex, bar }),
      });
      const data = await res.json();
      if (!res.ok) {
        showFeedback("error", data.error || "Could not remove turn.");
        return;
      }
      state.renderRev += 1;
      state.session = data;
      renderSession();
      showFeedback("ok", data.confirmation || "Turn removed.");
    } catch (err) {
      showFeedback("error", String(err));
    } finally {
      setLoading(false);
    }
  }

  async function replanFromPage(payloadBody) {
    if (!state.session) return;
    setLoading(true, `Re-planning from page ${payloadBody.page}...`);
    try {
      const res = await fetch(`/api/sessions/${state.session.session_id}/replan`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payloadBody),
      });
      const data = await res.json();
      if (!res.ok) {
        if (data.ambiguous) {
          showFeedback("error", data.error, data.choices, "ambiguous");
        } else {
          showFeedback("error", data.error || "Could not re-plan from this page.", data.nearest_candidates, "nearest");
        }
        return;
      }
      state.renderRev += 1;
      state.session = data;
      renderSession();
      showFeedback("ok", data.confirmation || "Page re-planned.");
    } catch (err) {
      showFeedback("error", String(err));
    } finally {
      setLoading(false);
    }
  }

  async function resetToAuto() {
    if (!state.session) return;
    setLoading(true, "Resetting layout to Auto...");
    try {
      const res = await fetch(`/api/sessions/${state.session.session_id}/reset`, { method: "POST" });
      const data = await res.json();
      if (!res.ok) {
        showFeedback("error", data.error || "Could not reset layout.");
        return;
      }
      state.renderRev += 1;
      state.session = data;
      renderSession();
      showFeedback("ok", data.confirmation || "Reset to Auto.");
    } catch (err) {
      showFeedback("error", String(err));
    } finally {
      setLoading(false);
    }
  }

  async function unlockTurn(movementIndex, bar) {
    if (!state.session) return;
    setLoading(true, "Unlocking turn...");
    try {
      const res = await fetch(`/api/sessions/${state.session.session_id}/unlock`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ movement_index: movementIndex, bar }),
      });
      const data = await res.json();
      state.renderRev += 1;
      state.session = data;
      renderSession();
      showFeedback("ok", data.confirmation || "Turn unlocked.");
    } finally {
      setLoading(false);
    }
  }

  async function undoLast() {
    if (!state.session) return;
    setLoading(true, "Undoing last change...");
    try {
      const res = await fetch(`/api/sessions/${state.session.session_id}/undo`, { method: "POST" });
      const data = await res.json();
      if (!res.ok) {
        showFeedback("error", data.error || "Nothing to undo.");
        return;
      }
      state.renderRev += 1;
      state.session = data;
      renderSession();
      showFeedback("ok", data.confirmation || "Undid last change.");
    } finally {
      setLoading(false);
    }
  }

  async function loadSidecarFile(file) {
    if (!state.session || !file) return;
    setLoading(true, "Loading .fixes.txt sidecar...");
    try {
      const fd = new FormData();
      fd.append("file", file);
      const res = await fetch(`/api/sessions/${state.session.session_id}/sidecar`, {
        method: "POST",
        body: fd,
      });
      const data = await res.json();
      if (!res.ok) {
        showFeedback("error", data.error || "Failed to load sidecar.");
        return;
      }
      state.renderRev += 1;
      state.session = data;
      renderSession();
      showFeedback("ok", data.confirmation || "Sidecar loaded.");
    } finally {
      setLoading(false);
    }
  }

  // Event bindings
  els.pdfInput.addEventListener("change", (e) => selectFile(e.target.files[0]));
  els.dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    els.dropZone.classList.add("dragover");
  });
  els.dropZone.addEventListener("dragleave", () => els.dropZone.classList.remove("dragover"));
  els.dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    els.dropZone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      selectFile(e.dataTransfer.files[0]);
    }
  });

  if (els.uploadForm) {
    els.uploadForm.addEventListener("submit", (e) => {
      e.preventDefault();
      uploadAndStartAuto();
    });
  }
  els.barRefForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const val = els.barRefInput.value.trim();
    if (!val) {
      showFeedback("error", "Enter the first bar of the new page (for example: 232 or II:18).");
      return;
    }
    applyFix({ bar_ref: val, replace_page: state.activePage });
  });

  els.closePanelBtn.addEventListener("click", closeCandidates);
  els.undoBtn.addEventListener("click", undoLast);
  if (els.listUndoBtn) {
    els.listUndoBtn.addEventListener("click", undoLast);
  }
  if (els.resetAutoBtn) {
    els.resetAutoBtn.addEventListener("click", resetToAuto);
  }
  if (els.panelBarRefForm) {
    els.panelBarRefForm.addEventListener("submit", (e) => {
      e.preventDefault();
      const val = els.panelBarRefInput.value.trim();
      if (!val || state.activePage === null) return;
      if (state.panelMode === "replan") {
        replanFromPage({ page: state.activePage, bar_ref: val });
      } else {
        applyFix({ bar_ref: val, replace_page: state.activePage });
      }
    });
  }
  els.toggleWarningsBtn.addEventListener("click", () => {
    const hidden = els.warningsList.classList.toggle("hidden");
    els.toggleWarningsBtn.textContent = hidden ? "Show" : "Hide";
  });
  els.saveSidecarBtn.addEventListener("click", () => {
    if (!state.session) return;
    window.location.href = `/api/sessions/${state.session.session_id}/sidecar`;
  });
  els.loadSidecarInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) {
      loadSidecarFile(e.target.files[0]);
      e.target.value = "";
    }
  });
  els.newPdfBtn.addEventListener("click", () => {
    state.session = null;
    state.selectedFile = null;
    state.activePage = null;
    els.pdfInput.value = "";
    els.selectedFileName.textContent = "";
    els.startAutoBtn.disabled = true;
    els.workspaceView.classList.add("hidden");
    els.toolbar.classList.add("hidden");
    els.fileBadge.classList.add("hidden");
    els.uploadView.classList.remove("hidden");
    showFeedback(null, "");
  });
})();
