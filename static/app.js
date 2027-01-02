/* FilmRoom Lite — Frontend Controller */

(function () {
  const state = {
    health: null,
    teamBundle: null,
    games: [],
    activeGameId: null,
    activeGame: null,
    plays: [],
    selectedPlayId: null,
    activeView: "review",
    loopClip: true,
    autoAdvance: false,
    playbackRate: 1.0,
    playingIndividualClip: false,
    freeSeekMode: false,
    needsReviewOnly: false,
    queueFilters: {
      down: "",
      play_type: "",
      field_zone: "",
      min_yards: "",
    },
    playlists: [],
    activePlaylist: null,
    pbCatFilter: "all",
    editingPbItemId: null,
    mergingPbItemId: null,
    preflight: null,
    statsFilters: {
      scope: "game",
      opponent: "",
      phase: "All",
      formationSource: "All",
      confirmedOnly: false,
      confirmedPlayersOnly: true,
      jersey: "",
    },
    jobPollTimer: null,
    jobPollInFlight: false,
    noteSaveTimer: null,
    veoRecordings: [],
    veoSelectedIds: new Set(),
    veoRunAnalysisOnImport: true,
    veoSyncPollTimer: null,
    pipeline: null,
    pipelinePollTimer: null,
    pipelinePollInFlight: false,
    pipelineElapsedTimer: null,
    pipelineAnchorElapsed: 0,
    pipelineAnchorTime: 0,
    pipelineExpanded: false,
    wasPipelineActive: false,
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);
  const video = $("filmVideo");
  const scrubber = $("clipScrubber");

  function fmtTime(sec) {
    const s = Math.max(0, Number(sec) || 0);
    const mins = Math.floor(s / 60);
    const rem = s - mins * 60;
    return `${String(mins).padStart(2, "0")}:${rem.toFixed(1).padStart(4, "0")}`;
  }

  function fmtBytes(bytes) {
    const b = Number(bytes) || 0;
    if (b < 1024) return `${b} B`;
    if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
    if (b < 1024 * 1024 * 1024) return `${(b / (1024 * 1024)).toFixed(1)} MB`;
    return `${(b / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  }

  function fmtOrdinal(n) {
    const num = Number(n);
    if (!num) return "";
    return `${num}${["", "st", "nd", "rd", "th"][num] || "th"}`;
  }

  function fmtDD(down, dist) {
    if (down == null || down === "") return "—";
    return `${fmtOrdinal(down)} & ${dist ?? "?"}`;
  }

  function fmtElapsed(sec) {
    const s = Math.max(0, Math.round(Number(sec) || 0));
    if (s < 60) return `${s}s`;
    const m = Math.floor(s / 60);
    const rem = s % 60;
    return `${m}m ${rem}s`;
  }

  function showToast(msg, isError = false, undoOpts = null) {
    const el = $("toast");
    el.innerHTML = "";
    const span = document.createElement("span");
    span.textContent = msg;
    el.appendChild(span);
    if (undoOpts && typeof undoOpts.onUndo === "function") {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "toast-undo-btn";
      btn.textContent = undoOpts.label || "Undo";
      btn.addEventListener("click", async () => {
        clearTimeout(el._t);
        el.className = "toast";
        await undoOpts.onUndo();
      });
      el.appendChild(btn);
    }
    el.className = `toast show${isError ? " error" : ""}`;
    clearTimeout(el._t);
    el._t = setTimeout(() => {
      el.className = "toast";
    }, undoOpts ? 7000 : isError ? 6500 : 3200);
  }

  let _confirmResolver = null;

  function resolveConfirmModal(accepted) {
    const modal = $("confirmModal");
    if (modal) modal.classList.add("hidden");
    const fn = _confirmResolver;
    _confirmResolver = null;
    if (fn) fn(Boolean(accepted));
  }

  function confirmDialog({ title = "Confirm Action", message = "", confirmLabel = "Delete" }) {
    const modal = $("confirmModal");
    if (!modal) return Promise.resolve(false);
    $("confirmModalTitle").textContent = title;
    $("confirmModalMessage").textContent = message;
    $("btnConfirmOk").textContent = confirmLabel;
    modal.classList.remove("hidden");
    $("btnConfirmOk").focus();
    return new Promise((resolve) => {
      _confirmResolver = resolve;
    });
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, { cache: "no-store", ...opts });
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const ct = res.headers.get("content-type") || "";
        if (ct.includes("application/json")) {
          const err = await res.json();
          if (typeof err?.detail === "string" && err.detail.trim()) {
            detail = err.detail;
          } else if (err?.detail != null) {
            detail = JSON.stringify(err.detail);
          }
        } else {
          const txt = (await res.text()).trim();
          if (txt) detail = txt.slice(0, 300);
        }
      } catch (_) {}
      const error = new Error(detail);
      error.status = res.status;
      error.detail = detail;
      throw error;
    }
    const ct = res.headers.get("content-type") || "";
    if (ct.includes("application/json")) return res.json();
    return res.text();
  }

  function getVisiblePlays() {
    if (state.activePlaylist) {
      return state.activePlaylist.plays || [];
    }
    const qf = state.queueFilters;
    return state.plays.filter((p) => {
      if (state.needsReviewOnly && !p.needs_review) return false;
      if (qf.down && String(p.down ?? "") !== String(qf.down)) return false;
      if (qf.play_type && p.play_type !== qf.play_type) return false;
      if (qf.field_zone && String(p.field_zone || "").toLowerCase() !== qf.field_zone.toLowerCase()) return false;
      if (qf.min_yards !== "" && Number(p.yards_gained || 0) < Number(qf.min_yards)) return false;
      return true;
    });
  }

  function getSelectedPlay() {
    const pool = state.activePlaylist ? state.activePlaylist.plays || [] : state.plays;
    return pool.find((p) => p.id === state.selectedPlayId) || null;
  }

  function getSelectedPlayIndex() {
    const list = getVisiblePlays();
    return list.findIndex((p) => p.id === state.selectedPlayId);
  }

  // ==================== NAVIGATION ====================

  function switchView(viewName) {
    state.activeView = viewName;
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      const on = btn.dataset.view === viewName;
      btn.classList.toggle("active", on);
      btn.setAttribute("aria-selected", String(on));
    });
    $("viewReview").classList.toggle("active", viewName === "review");
    $("viewStats").classList.toggle("active", viewName === "stats");
    $("viewImport").classList.toggle("active", viewName === "import");
    $("viewPlaybook").classList.toggle("active", viewName === "playbook");

    if (viewName === "stats") {
      loadStats();
    } else if (viewName === "import") {
      loadHealthAndAutomation();
      loadPreflight();
      loadCachedVeoRecordings();
      pollPipelineStatusOnce();
      pollAnalysisJobOnce();
    } else if (viewName === "playbook") {
      loadTeamProfile();
    }
  }

  // ==================== DATA LOADING ====================

  async function loadHealthAndAutomation() {
    state.health = await api("/api/health");
    renderAutomationPanel();
  }

  async function loadPreflight() {
    if (!state.activeGameId) {
      state.preflight = null;
      renderPreflight();
      return;
    }
    try {
      state.preflight = await api(`/api/games/${state.activeGameId}/preflight`);
    } catch (_) {
      state.preflight = null;
    }
    renderPreflight();
  }

  function renderPreflight() {
    const box = $("preflightBox");
    if (!box) return;
    const pf = state.preflight;
    if (!pf) {
      box.className = "preflight-box";
      $("preflightBadge").textContent = "No Game";
      $("preflightBadge").className = "status-pill status-manual";
      $("preflightSummary").innerHTML = `<span class="muted">Select or import a game to check analysis readiness.</span>`;
      $("preflightWarnings").classList.add("hidden");
      return;
    }
    const ready = Boolean(pf.ready);
    box.className = `preflight-box ${ready ? "pf-ready" : "pf-warn"}`;
    const badge = $("preflightBadge");
    badge.textContent = ready ? "Ready" : `${pf.warnings.length} Check${pf.warnings.length === 1 ? "" : "s"}`;
    badge.className = `status-pill ${ready ? "status-confirmed" : "status-ai"}`;

    const pbTxt = pf.playbook_loaded
      ? `${pf.playbook_formations_count} form · ${pf.playbook_concepts_count} conc · ${pf.playbook_fronts_count} front${pf.playbook_files_count ? ` (${pf.playbook_files_count} file)` : ""}`
      : `<span style="color:var(--amber)">Not loaded</span>`;
    $("preflightSummary").innerHTML = `
      <div class="preflight-kv"><span class="muted">Our Jersey (${escapeHtml(pf.home_away)}):</span> <strong>${pf.our_jersey_color ? escapeHtml(pf.our_jersey_color) : `<span style="color:var(--amber)">Blank</span>`}</strong></div>
      <div class="preflight-kv"><span class="muted">Opponent Jersey:</span> <strong>${pf.opponent_jersey_color ? escapeHtml(pf.opponent_jersey_color) : `<span style="color:var(--amber)">Blank</span>`}</strong></div>
      <div class="preflight-kv"><span class="muted">Home / Away:</span> <strong>${escapeHtml(pf.home_away)}</strong></div>
      <div class="preflight-kv"><span class="muted">Playbook Loaded:</span> <strong>${pbTxt}</strong></div>
    `;

    const haSel = $("selGameHomeAway");
    const oppInp = $("inpGameOppJersey");
    if (haSel && !haSel.matches(":focus")) haSel.value = pf.home_away || "Home";
    if (oppInp && !oppInp.matches(":focus")) oppInp.value = pf.opponent_jersey_color || "";

    const warnBox = $("preflightWarnings");
    if (pf.warnings && pf.warnings.length) {
      warnBox.classList.remove("hidden");
      warnBox.innerHTML = `<ul>${pf.warnings.map((w) => `<li>${escapeHtml(w)}</li>`).join("")}</ul>`;
    } else {
      warnBox.classList.add("hidden");
      warnBox.innerHTML = "";
    }
  }

  async function loadTeamProfile() {
    state.teamBundle = await api("/api/team-profile");
    renderTeamProfile();
    syncCustomFormationPills();
    renderTagger();
    if (state.activeGameId) loadPreflight();
  }

  const BASE_FORMATIONS = [
    "Shotgun",
    "Under Center",
    "Pistol",
    "Empty",
    "I-Form",
    "Trips",
    "Bunch",
    "Goal Line",
    "Special",
  ];

  function getPlaybookFormations() {
    const items = (state.teamBundle?.playbook_items || []).filter((i) => i.category === "formation");
    const names = items.map((i) => i.name);
    const raw = state.teamBundle?.profile?.custom_formations || "";
    const customs = raw
      .replace(/\n/g, ",")
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    for (const c of customs) {
      if (!names.some((n) => n.toLowerCase() === c.toLowerCase())) names.push(c);
    }
    return names;
  }

  function syncCustomFormationPills() {
    const pbForms = getPlaybookFormations();
    const genericForms = state.teamBundle?.generic_formations || BASE_FORMATIONS;

    // 1. Grouped Formation dropdown (Team Playbook first, Generic / Standard below)
    const selF = $("selFormation");
    if (selF) {
      const parts = [];
      if (pbForms.length) {
        parts.push(
          `<optgroup label="Team Playbook Formations">${pbForms
            .map((f) => `<option value="${escapeHtml(f)}" data-src="playbook">${escapeHtml(f)}</option>`)
            .join("")}</optgroup>`
        );
      }
      const genFiltered = genericForms.filter((g) => !pbForms.some((p) => p.toLowerCase() === g.toLowerCase()));
      parts.push(
        `<optgroup label="Generic / Standard Formations">${genFiltered
          .map((f) => `<option value="${escapeHtml(f)}" data-src="generic">${escapeHtml(f)}</option>`)
          .join("")}</optgroup>`
      );
      selF.innerHTML = parts.join("");
    }

    // 2. Quick Formation one-tap pills (Playbook items first, then core generics)
    const grp = document.querySelector('.tagger-body .pill-group[data-field="formation"]');
    if (grp) {
      const all = [];
      for (const f of pbForms) {
        all.push({ name: f, src: "playbook" });
      }
      for (const g of BASE_FORMATIONS) {
        if (!all.some((x) => x.name.toLowerCase() === g.toLowerCase())) {
          all.push({ name: g, src: "generic" });
        }
      }
      grp.innerHTML = all
        .map(
          (item) =>
            `<button class="pill" data-val="${escapeHtml(item.name)}" data-src="${item.src}">${escapeHtml(item.name)}</button>`
        )
        .join("");
    }

    // 3. Grouped Concept / Defensive Front dropdown
    const selC = $("selConcept");
    if (selC) {
      const pbCF = (state.teamBundle?.playbook_items || []).filter(
        (i) => i.category === "concept" || i.category === "front"
      );
      const genC = state.teamBundle?.generic_concepts || [];
      const genF = state.teamBundle?.generic_fronts || [];
      const parts = [`<option value="">— None —</option>`];
      if (pbCF.length) {
        parts.push(
          `<optgroup label="Team Playbook Concepts &amp; Fronts">${pbCF
            .map(
              (it) =>
                `<option value="${escapeHtml(it.name)}" data-src="playbook">${escapeHtml(it.name)} (${it.category === "front" ? "Front" : "Concept"})</option>`
            )
            .join("")}</optgroup>`
        );
      }
      const pbNames = new Set(pbCF.map((i) => i.name.toLowerCase()));
      const genCFiltered = genC.filter((c) => !pbNames.has(c.toLowerCase()));
      if (genCFiltered.length) {
        parts.push(
          `<optgroup label="Generic / Standard Concepts">${genCFiltered
            .map((c) => `<option value="${escapeHtml(c)}" data-src="generic">${escapeHtml(c)}</option>`)
            .join("")}</optgroup>`
        );
      }
      const genFFiltered = genF.filter((f) => !pbNames.has(f.toLowerCase()));
      if (genFFiltered.length) {
        parts.push(
          `<optgroup label="Generic / Standard Defensive Fronts">${genFFiltered
            .map((f) => `<option value="${escapeHtml(f)}" data-src="generic">${escapeHtml(f)}</option>`)
            .join("")}</optgroup>`
        );
      }
      selC.innerHTML = parts.join("");
    }
  }

  function renderPlaybookItemsLibrary() {
    const listEl = $("playbookItemsList");
    const badgeEl = $("pbItemsCountBadge");
    if (!listEl) return;
    const allItems = state.teamBundle?.playbook_items || [];
    if (badgeEl) {
      badgeEl.textContent = `${allItems.length} ${allItems.length === 1 ? "Item" : "Items"}`;
      badgeEl.className = `status-pill ${allItems.length ? "status-confirmed" : "status-manual"}`;
    }
    const filtered =
      state.pbCatFilter === "all" ? allItems : allItems.filter((it) => it.category === state.pbCatFilter);

    if (!filtered.length) {
      listEl.innerHTML = `<p class="muted" style="margin:4px 0">No playbook items in this category yet. Upload a playbook PDF/image, paste text, click <strong>Re-extract from Playbook</strong>, or add one above.</p>`;
      return;
    }

    const catLabel = { formation: "Formation", concept: "Concept", front: "Def Front" };
    listEl.innerHTML = filtered
      .map((it) => {
        if (state.editingPbItemId === it.id) {
          return `
            <div class="pb-item-row" data-pb-item-id="${it.id}">
              <div class="pb-item-edit-row">
                <select class="mini-select" data-edit-cat>
                  <option value="formation" ${it.category === "formation" ? "selected" : ""}>Formation</option>
                  <option value="concept" ${it.category === "concept" ? "selected" : ""}>Concept</option>
                  <option value="front" ${it.category === "front" ? "selected" : ""}>Def Front</option>
                </select>
                <input type="text" data-edit-name value="${escapeHtml(it.name)}" placeholder="Name" />
                <select class="mini-select" data-edit-phase>
                  <option value="Offense" ${it.phase === "Offense" ? "selected" : ""}>Offense</option>
                  <option value="Defense" ${it.phase === "Defense" ? "selected" : ""}>Defense</option>
                  <option value="Special Teams" ${it.phase === "Special Teams" ? "selected" : ""}>Special Teams</option>
                </select>
                <input type="text" data-edit-aliases value="${escapeHtml(it.aliases || "")}" placeholder="Aliases" />
                <input type="text" data-edit-desc value="${escapeHtml(it.alignment_description || "")}" placeholder="Alignment cue" />
                <div class="pb-edit-btns" style="display:flex;gap:5px">
                  <button type="button" class="btn btn-primary btn-xs" data-pb-save="${it.id}">Save</button>
                  <button type="button" class="btn btn-ghost btn-xs" data-pb-cancel="1">Cancel</button>
                </div>
              </div>
            </div>`;
        }

        const mergeTargets = allItems.filter((other) => other.id !== it.id && other.category === it.category);
        const mergeUi =
          state.mergingPbItemId === it.id && mergeTargets.length
            ? `<div class="pb-item-actions" style="width:100%;margin-top:6px;padding-top:6px;border-top:1px solid var(--border)">
                <span class="muted">Merge into:</span>
                <select class="mini-select" data-merge-target="${it.id}">
                  ${mergeTargets.map((t) => `<option value="${t.id}">${escapeHtml(t.name)}</option>`).join("")}
                </select>
                <button type="button" class="btn btn-amber btn-xs" data-pb-merge-confirm="${it.id}">Confirm Merge</button>
                <button type="button" class="btn btn-ghost btn-xs" data-pb-merge-cancel="1">Cancel</button>
              </div>`
            : "";

        return `
          <div class="pb-item-row" data-pb-item-id="${it.id}">
            <div class="pb-item-main">
              <div class="pb-item-title">
                <strong>${escapeHtml(it.name)}</strong>
                <span class="src-badge src-playbook">${escapeHtml(catLabel[it.category] || it.category)}</span>
                <span class="muted">${escapeHtml(it.phase || "Offense")}</span>
                ${it.aliases ? `<span class="muted mono">(${escapeHtml(it.aliases)})</span>` : ""}
              </div>
              ${it.alignment_description ? `<div class="pb-item-desc">${escapeHtml(it.alignment_description)}</div>` : ""}
            </div>
            <div class="pb-item-actions">
              <button type="button" class="btn btn-ghost btn-xs" data-pb-edit="${it.id}">Edit</button>
              ${mergeTargets.length ? `<button type="button" class="btn btn-ghost btn-xs" data-pb-merge="${it.id}">Merge</button>` : ""}
              <button type="button" class="btn btn-danger-ghost btn-xs" data-pb-delete="${it.id}">Delete</button>
            </div>
            ${mergeUi}
          </div>`;
      })
      .join("");
  }

  function renderTeamProfile() {
    const b = state.teamBundle;
    if (!b) return;
    const p = b.profile || {};
    const roster = b.roster || [];
    const files = b.playbook_files || [];

    $("tpTeamName").value = p.team_name || "";
    $("tpHomeColor").value = p.home_jersey_color || "";
    $("tpAwayColor").value = p.away_jersey_color || "";
    $("tpHelmetNotes").value = p.helmet_pants_notes || "";
    $("tpCustomFormations").value = p.custom_formations || "";
    $("tpPlaybookText").value = p.playbook_text || "";

    // Playbook files list
    const badge = $("playbookFilesBadge");
    badge.textContent = `${files.length} ${files.length === 1 ? "File" : "Files"}`;
    badge.className = `status-pill ${files.length ? "status-confirmed" : "status-manual"}`;

    const fileList = $("playbookFileList");
    if (!files.length) {
      fileList.innerHTML = `<p class="muted" style="margin:2px 0">No playbook PDFs or diagram images uploaded yet.</p>`;
    } else {
      fileList.innerHTML = files
        .map(
          (f) => `
          <div class="playbook-file-item">
            <div class="playbook-file-left">
              ${
                f.is_image
                  ? `<img class="playbook-thumb" src="${escapeHtml(f.url)}" alt="${escapeHtml(f.label || f.original_name)}" />`
                  : `<span class="playbook-pdf-badge">PDF</span>`
              }
              <div class="playbook-file-meta">
                <div class="playbook-file-name">${escapeHtml(f.label || f.original_name)}</div>
                <div class="muted mono">${escapeHtml(f.original_name)} · ${fmtBytes(f.size_bytes)}</div>
              </div>
            </div>
            <div class="playbook-file-actions">
              <a class="btn btn-ghost btn-xs" href="${escapeHtml(f.url)}" target="_blank" rel="noopener">Open</a>
              <button class="btn btn-danger-ghost btn-xs" data-del-playbook-file="${f.id}">Delete</button>
            </div>
          </div>`
        )
        .join("");
    }

    renderPlaybookItemsLibrary();

    // Roster table
    $("rosterCountBadge").textContent = `${roster.length} ${roster.length === 1 ? "Player" : "Players"}`;
    const rBody = $("rosterTableBody");
    if (!roster.length) {
      rBody.innerHTML = `<tr><td colspan="4" class="muted" style="text-align:center;padding:12px">No players in roster yet.</td></tr>`;
    } else {
      rBody.innerHTML = roster
        .map(
          (r) => `
          <tr>
            <td class="mono"><strong>#${escapeHtml(r.jersey_number)}</strong></td>
            <td>${escapeHtml(r.player_name || "—")}</td>
            <td class="mono">${escapeHtml(r.position || "—")}</td>
            <td style="text-align:right">
              <button class="btn btn-danger-ghost btn-xs" data-del-roster="${r.id}">Remove</button>
            </td>
          </tr>`
        )
        .join("");
    }

    // Live Gemini Prompt Context Preview
    const preview = b.prompt_context_preview || "";
    $("geminiPromptPreview").textContent =
      preview || "Add jersey colours, roster entries, playbook text, or upload a PDF/diagram to include automatic team context in Gemini prompts.";
  }

  async function loadGames(selectId = null) {
    state.games = await api("/api/games");
    const sel = $("gameSelect");

    if (!state.games.length) {
      sel.innerHTML = `<option value="">No games imported</option>`;
      sel.disabled = true;
      $("btnDeleteGameTop").disabled = true;
      state.activeGameId = null;
      state.activeGame = null;
      state.plays = [];
      state.selectedPlayId = null;
      configureVideoForGame(null);
      renderPlayQueue();
      renderTagger();
      updateHud();
      if (state.activeView === "stats") {
        await loadStats();
      }
      if (state.health) {
        renderAutomationPanel();
      }
      return;
    }

    sel.disabled = false;
    $("btnDeleteGameTop").disabled = false;
    sel.innerHTML = state.games
      .map(
        (g) =>
          `<option value="${g.id}">${escapeHtml(g.title)} (${g.confirmed_count}/${g.play_count})</option>`
      )
      .join("");

    const targetId =
      selectId && state.games.some((g) => g.id === selectId)
        ? selectId
        : state.activeGameId && state.games.some((g) => g.id === state.activeGameId)
        ? state.activeGameId
        : state.games[0].id;

    sel.value = String(targetId);
    await selectGame(targetId);
  }

  async function deleteActiveGame() {
    if (!state.activeGameId || !state.activeGame) return;
    const title = state.activeGame.title;
    const ok = await confirmDialog({
      title: `Delete "${title}"?`,
      message:
        "This permanently removes the game, all tagged plays, analysis jobs, sliced clips, temp proxies, and its managed raw MP4 from disk.",
      confirmLabel: "Delete Game",
    });
    if (!ok) return;

    const deletedId = state.activeGameId;
    try {
      const res = await api(`/api/games/${deletedId}?delete_files=true`, { method: "DELETE" });
      const freedTxt = res.bytes_freed ? ` (freed ${fmtBytes(res.bytes_freed)})` : "";
      showToast(`Deleted "${title}"${freedTxt}`);
      state.activeGameId = null;
      state.activeGame = null;
      state.selectedPlayId = null;
      await loadGames();
      await loadHealthAndAutomation();
      await loadCachedVeoRecordings();
    } catch (err) {
      showToast(err.message, true);
    }
  }

  async function selectGame(gameId) {
    stopJobPolling();
    clearReviewStageAlert();
    state.activePlaylist = null;
    state.activeGameId = Number(gameId);
    state.activeGame = state.games.find((g) => g.id === state.activeGameId) || (await api(`/api/games/${gameId}`));
    state.plays = await api(`/api/games/${gameId}/plays`);

    configureVideoForGame(state.activeGame);

    const vis = getVisiblePlays();
    if (vis.length) {
      const keepExisting = vis.some((p) => p.id === state.selectedPlayId);
      selectPlay(keepExisting ? state.selectedPlayId : vis[0].id, false);
    } else if (state.plays.length) {
      selectPlay(state.plays[0].id, false);
    } else {
      state.selectedPlayId = null;
      renderPlayQueue();
      renderTagger();
    }

    loadPreflight();
    loadPlaylists();

    if (state.activeView === "stats") {
      await loadStats();
    }
    if (state.health) {
      renderAutomationPanel();
    }
    pollAnalysisJobOnce();
  }

  function configureVideoForGame(game) {
    const emptyOverlay = $("videoEmptyOverlay");
    const emptyMsg = $("videoEmptyMsg");
    if (!game) {
      state.playingIndividualClip = true;
      video.removeAttribute("data-src");
      video.removeAttribute("src");
      video.load();
      emptyMsg.textContent = "No game loaded yet.";
      emptyOverlay.classList.remove("hidden");
      return;
    }
    if (game.raw_video_exists && !game.raw_video_deleted) {
      state.playingIndividualClip = false;
      emptyOverlay.classList.add("hidden");
      const targetSrc = `/api/games/${game.id}/video`;
      if (!video.getAttribute("data-src") || video.getAttribute("data-src") !== targetSrc) {
        video.setAttribute("data-src", targetSrc);
        video.src = targetSrc;
        video.load();
      }
      scrubber.max = String(Math.max(1, game.duration_sec || 60));
    } else {
      state.playingIndividualClip = true;
      video.removeAttribute("data-src");
      video.removeAttribute("src");
      video.load();
      emptyMsg.textContent = "Raw full-game video was deleted to save disk space.";
      emptyOverlay.classList.remove("hidden");
    }
  }

  // ==================== VIDEO PLAYBACK & CLIP CONTROL ====================

  function selectPlay(playId, autoPlay = true) {
    const pool = state.activePlaylist ? state.activePlaylist.plays || [] : state.plays;
    const play = pool.find((p) => p.id === playId) || state.plays.find((p) => p.id === playId);
    if (!play) return;
    state.freeSeekMode = false;
    state.selectedPlayId = play.id;

    renderPlayQueue();
    renderTagger();
    updateHud();

    // Support cross-game Cut-Up Playlist playback
    const targetGame =
      state.games.find((g) => g.id === play.game_id) ||
      (play.game_id === state.activeGameId ? state.activeGame : null);

    if (targetGame && (!targetGame.raw_video_exists || targetGame.raw_video_deleted)) {
      state.playingIndividualClip = true;
      if (play.has_clip) {
        $("videoEmptyOverlay").classList.add("hidden");
        const clipUrl = `/api/plays/${play.id}/clip`;
        video.setAttribute("data-src", clipUrl);
        video.src = clipUrl;
        video.load();
        video.playbackRate = state.playbackRate;
        if (autoPlay) video.play().catch(() => {});
      } else {
        $("videoEmptyOverlay").classList.remove("hidden");
      }
      return;
    }

    if (targetGame && targetGame.raw_video_exists && !targetGame.raw_video_deleted) {
      state.playingIndividualClip = false;
      $("videoEmptyOverlay").classList.add("hidden");
      const targetSrc = `/api/games/${targetGame.id}/video`;
      if (!video.getAttribute("data-src") || video.getAttribute("data-src") !== targetSrc) {
        video.setAttribute("data-src", targetSrc);
        video.src = targetSrc;
        video.load();
        scrubber.max = String(Math.max(1, targetGame.duration_sec || 60));
      }
    }

    jumpToTime(play.start_sec, autoPlay);
  }

  function jumpToTime(sec, autoPlay = true) {
    const target = Math.max(0, Number(sec) || 0);
    const applySeek = () => {
      try {
        video.currentTime = target;
      } catch (_) {}
      video.playbackRate = state.playbackRate;
      if (autoPlay) {
        video.play().catch(() => {});
      }
    };

    if (video.readyState >= 1) {
      applySeek();
    } else {
      video.addEventListener("loadedmetadata", applySeek, { once: true });
    }
  }

  function jumpToGap(seekSec) {
    const game = state.activeGame;
    if (!game || !game.raw_video_exists || game.raw_video_deleted) {
      showToast("Full game video unavailable to inspect gap", true);
      return;
    }
    state.playingIndividualClip = false;
    state.freeSeekMode = true;
    $("videoEmptyOverlay").classList.add("hidden");
    const targetSrc = `/api/games/${game.id}/video`;
    if (!video.getAttribute("data-src") || video.getAttribute("data-src") !== targetSrc) {
      video.setAttribute("data-src", targetSrc);
      video.src = targetSrc;
      video.load();
      scrubber.max = String(Math.max(1, game.duration_sec || 60));
    }
    jumpToTime(seekSec, true);
    showToast(`Jumped to gap (${fmtTime(seekSec)}) — click "+ Add Play" if a play was missed`);
  }

  function replayCurrentPlay() {
    const play = getSelectedPlay();
    if (!play) return;
    state.freeSeekMode = false;
    if (state.playingIndividualClip) {
      jumpToTime(0, true);
    } else {
      jumpToTime(play.start_sec, true);
    }
  }

  function togglePlayPause() {
    if (video.paused) {
      const play = getSelectedPlay();
      if (
        play &&
        !state.playingIndividualClip &&
        !state.freeSeekMode &&
        (video.currentTime < play.start_sec || video.currentTime >= play.end_sec)
      ) {
        video.currentTime = play.start_sec;
      }
      video.playbackRate = state.playbackRate;
      video.play().catch(() => {});
    } else {
      video.pause();
    }
  }

  function goRelativePlay(delta) {
    const list = getVisiblePlays();
    if (!list.length) return;
    const idx = getSelectedPlayIndex();
    const base = idx < 0 ? 0 : idx;
    const nextIdx = Math.max(0, Math.min(list.length - 1, base + delta));
    if (nextIdx !== idx) {
      selectPlay(list[nextIdx].id, true);
    }
  }

  video.addEventListener("timeupdate", () => {
    const play = getSelectedPlay();
    $("lblCurrentTime").textContent = fmtTime(video.currentTime);
    if (!scrubber.matches(":active")) {
      scrubber.value = String(video.currentTime);
    }
    if (!play || state.freeSeekMode) return;

    if (!state.playingIndividualClip && video.currentTime >= play.end_sec) {
      if (state.loopClip && !state.autoAdvance) {
        video.currentTime = play.start_sec;
        if (!video.paused) video.play().catch(() => {});
      } else if (state.autoAdvance) {
        const list = getVisiblePlays();
        const idx = getSelectedPlayIndex();
        if (idx >= 0 && idx < list.length - 1) {
          selectPlay(list[idx + 1].id, true);
        } else {
          video.pause();
        }
      } else {
        video.pause();
      }
    }
  });

  video.addEventListener("ended", () => {
    if (state.playingIndividualClip) {
      if (state.loopClip && !state.autoAdvance) {
        video.currentTime = 0;
        video.play().catch(() => {});
      } else if (state.autoAdvance) {
        goRelativePlay(1);
      }
    }
  });

  video.addEventListener("play", () => {
    $("btnPlayPause").textContent = "Pause";
  });
  video.addEventListener("pause", () => {
    $("btnPlayPause").textContent = "Play";
  });

  scrubber.addEventListener("input", () => {
    video.currentTime = Number(scrubber.value);
    $("lblCurrentTime").textContent = fmtTime(video.currentTime);
  });

  // ==================== RENDERING REVIEW UI ====================

  function escapeHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function statusMeta(status) {
    if (status === "confirmed") return { label: "Confirmed", cls: "status-confirmed", dot: "dot-confirmed" };
    if (status === "ai_suggested") return { label: "AI Suggested", cls: "status-ai", dot: "dot-ai" };
    return { label: "Manual", cls: "status-manual", dot: "dot-manual" };
  }

  function updateHud() {
    const play = getSelectedPlay();
    if (!play) {
      $("hudPlayBadge").textContent = "No Plays";
      $("hudSituation").textContent = "Click + Add Play or run Gemini AI";
      return;
    }
    let dd = play.down ? fmtDD(play.down, play.distance) : play.phase;
    if (play.is_two_pt || play.score_flag === "likely_2pt") {
      dd = play.two_pt_result ? `2-Pt (${play.two_pt_result})` : "2-Pt Try";
    }
    const zoneTxt = play.field_zone ? ` · ${play.field_zone}` : "";
    $("hudPlayBadge").textContent = `Play #${play.play_number}`;
    $("hudSituation").textContent = `Q${play.quarter} · ${dd} · Hash ${play.hash}${zoneTxt} · ${play.formation}`;
    const sm = statusMeta(play.status);
    const badge = $("hudStatusBadge");
    badge.textContent = sm.label;
    badge.className = `status-pill ${sm.cls}`;

    $("lblClipStart").textContent = fmtTime(play.start_sec);
    $("lblClipEnd").textContent = fmtTime(play.end_sec);
  }

  function renderPlayQueue() {
    const confirmedCount = state.plays.filter((p) => p.status === "confirmed").length;
    const conflictCount = state.plays.filter((p) => p.dd_status === "conflict").length;
    const needsReviewCount = state.plays.filter((p) => p.needs_review).length;
    const deadBallCount = state.plays.filter(
      (p) =>
        p.status !== "confirmed" &&
        (p.stage2_status === "dead_ball" || (p.notes || "").toUpperCase().includes("DEAD BALL"))
    ).length;
    const visiblePlays = getVisiblePlays();

    // Update Needs Review filter buttons (desktop + mobile)
    const nrLabel = `Needs Review (${needsReviewCount})`;
    [$("btnNeedsReviewFilter"), $("btnNeedsReviewFilterMobile")].forEach((btn) => {
      if (!btn) return;
      btn.textContent = nrLabel;
      btn.classList.toggle("needs-review-active", state.needsReviewOnly);
    });
    const dbBtn = $("btnDeleteAllDeadBall");
    if (dbBtn) {
      dbBtn.classList.toggle("hidden", deadBallCount === 0);
      dbBtn.textContent = `Delete All DEAD BALL Clips (${deadBallCount})`;
    }
    const dbBtnM = $("btnDeleteAllDeadBallMobile");
    if (dbBtnM) {
      dbBtnM.classList.toggle("hidden", deadBallCount === 0);
      dbBtnM.textContent = `Delete All DEAD BALL (${deadBallCount})`;
    }

    // Update active Cut-Up Playlist banner
    const plBanner = $("playlistActiveBanner");
    if (plBanner) {
      if (state.activePlaylist) {
        plBanner.classList.remove("hidden");
        const curIdx = getSelectedPlayIndex();
        $("playlistActiveTitle").textContent = `Cut-Up: ${state.activePlaylist.playlist.name}`;
        $("playlistActiveMeta").textContent = ` (${curIdx >= 0 ? curIdx + 1 : 0} / ${visiblePlays.length} clips · Auto-Next)`;
      } else {
        plBanner.classList.add("hidden");
      }
    }

    // Detect suspicious time gaps (>= 90s and <= 8 min) between consecutive live plays
    const GAP_MIN_SEC = 90;
    const GAP_MAX_SEC = 480;
    const showGaps =
      !state.activePlaylist &&
      !state.needsReviewOnly &&
      !state.queueFilters.down &&
      !state.queueFilters.play_type &&
      !state.queueFilters.field_zone &&
      !state.queueFilters.min_yards;
    const gapBeforePlayId = new Map();
    if (showGaps && visiblePlays.length > 1) {
      let prevLive = null;
      for (const p of visiblePlays) {
        const isDead =
          p.status !== "confirmed" &&
          (p.stage2_status === "dead_ball" || (p.notes || "").toUpperCase().includes("DEAD BALL"));
        if (isDead) continue;
        if (prevLive) {
          const gapSec = (Number(p.start_sec) || 0) - (Number(prevLive.end_sec) || 0);
          if (gapSec >= GAP_MIN_SEC && gapSec <= GAP_MAX_SEC) {
            gapBeforePlayId.set(p.id, {
              prevNum: prevLive.play_number,
              nextNum: p.play_number,
              startSec: Number(prevLive.end_sec) || 0,
              endSec: Number(p.start_sec) || 0,
              gapSec,
            });
          }
        }
        prevLive = p;
      }
    }
    const gapCount = gapBeforePlayId.size;

    const filterNote =
      !state.activePlaylist && visiblePlays.length !== state.plays.length
        ? ` · showing ${visiblePlays.length}`
        : "";
    $("queueProgressText").textContent =
      `${confirmedCount} / ${state.plays.length} confirmed` +
      (conflictCount ? ` · ${conflictCount} D&D check` : "") +
      (gapCount ? ` · ${gapCount} gap(s) >90s` : "") +
      filterNote;

    // Desktop table
    const tbody = $("playQueueBody");
    if (!visiblePlays.length) {
      const emptyMsg = state.activePlaylist
        ? "No clips match this Cut-Up Playlist."
        : state.plays.length
        ? "No plays match the current queue filters. Clear filters or toggle Needs Review off."
        : 'No plays tagged yet. Click "+ Add Play" or run Gemini AI Pre-Tag.';
      tbody.innerHTML = `<tr><td colspan="13" class="muted" style="text-align:center;padding:18px">${emptyMsg}</td></tr>`;
    } else {
      tbody.innerHTML = visiblePlays
        .map((p) => {
          const active = p.id === state.selectedPlayId ? "active-row" : "";
          let ddHtml = p.down ? `${p.down}&amp;${p.distance ?? "?"}` : "—";
          if (p.is_two_pt || p.score_flag === "likely_2pt") {
            const rTag = p.two_pt_result ? ` ${escapeHtml(p.two_pt_result)}` : "";
            ddHtml = `<span class="dd-mini-flag dd-mini-2pt" style="margin-left:0">2PT${rTag}</span>`;
          } else if (p.dd_status === "verified") {
            ddHtml += `<span class="dd-mini-flag dd-mini-verified" title="Verified (Film + Calc)">&#10003;</span>`;
          } else if (p.dd_status === "conflict") {
            ddHtml += `<span class="dd-mini-flag dd-mini-conflict" title="Check D&amp;D: Film vs Calc disagree">!</span>`;
          }

          let resultHtml = escapeHtml(p.result);
          if (p.score_flag === "likely_td" && p.result !== "TD") {
            resultHtml += `<span class="dd-mini-flag dd-mini-td" title="Likely TD before PAT/2-Pt + Kickoff">TD?</span>`;
          } else if (p.score_flag === "pat") {
            resultHtml += `<span class="dd-mini-flag dd-mini-conflict" title="PAT Kick">PAT</span>`;
          } else if (p.score_flag === "possible_score") {
            resultHtml += `<span class="dd-mini-flag dd-mini-td" title="Possible Score (TD / FG / Safety)">Score?</span>`;
          }

          const formHtml =
            escapeHtml(p.formation) +
            (p.formation_source === "playbook" ? `<span class="src-badge src-playbook" title="Team Playbook">PB</span>` : "");

          const reviewDot = p.needs_review
            ? `<span class="dd-mini-flag dd-mini-conflict" title="${escapeHtml((p.needs_review_reasons || []).join(" · "))}">Rev</span>`
            : "";

          const ydsCls = p.yards_gained > 0 ? "yds-pos" : p.yards_gained < 0 ? "yds-neg" : "";
          const sm = statusMeta(p.status);
          const gapInfo = gapBeforePlayId.get(p.id);
          const gapRow = gapInfo
            ? `<tr class="gap-warning-row" data-gap-seek="${Math.round(gapInfo.startSec + 10)}">
                <td colspan="13">
                  <div class="gap-warning-inner">
                    <span>&#9888; Possible missed play &mdash; <strong>${fmtTime(gapInfo.gapSec)}</strong> gap between #${gapInfo.prevNum} and #${gapInfo.nextNum} (${fmtTime(gapInfo.startSec)} &rarr; ${fmtTime(gapInfo.endSec)})</span>
                    <button type="button" class="btn btn-ghost btn-xs" data-gap-seek-btn="${Math.round(gapInfo.startSec + 10)}">Jump to Gap</button>
                  </div>
                </td>
              </tr>`
            : "";
          return `${gapRow}
            <tr data-play-id="${p.id}" class="${active}">
              <td class="mono"><strong>${p.play_number}</strong></td>
              <td class="mono">${fmtTime(p.start_sec)}</td>
              <td>Q${escapeHtml(p.quarter)}</td>
              <td>${escapeHtml(p.phase === "Special Teams" ? "ST" : (p.phase || "—").slice(0, 3))}</td>
              <td class="mono">${ddHtml}</td>
              <td class="mono">${escapeHtml(p.hash)}</td>
              <td>${escapeHtml(p.play_type)}</td>
              <td>${formHtml}</td>
              <td>${escapeHtml(p.direction)}</td>
              <td>${resultHtml}</td>
              <td class="mono ${ydsCls}">${p.yards_gained > 0 ? "+" : ""}${p.yards_gained}</td>
              <td class="mono">${p.jersey_number ? `#${escapeHtml(p.jersey_number)}` : "—"}</td>
              <td><span class="status-pill ${sm.cls}">${sm.label}</span>${reviewDot}</td>
            </tr>`;
        })
        .join("");
    }

    // Mobile quick switcher strip
    const strip = $("mobilePlayStrip");
    strip.innerHTML = visiblePlays
      .map((p) => {
        const sm = statusMeta(p.status);
        const flagBadge =
          p.is_two_pt || p.score_flag === "likely_2pt"
            ? `<span class="dd-mini-flag dd-mini-2pt">2PT</span>`
            : p.dd_status === "conflict" || p.needs_review
            ? `<span class="dd-mini-flag dd-mini-conflict">!</span>`
            : "";
        const gapInfo = gapBeforePlayId.get(p.id);
        const gapChip = gapInfo
          ? `<button class="mobile-play-chip mobile-gap-chip" data-gap-seek-btn="${Math.round(gapInfo.startSec + 10)}" title="Possible missed play (${fmtTime(gapInfo.gapSec)} gap)">
              <span>&#9888; ${fmtTime(gapInfo.gapSec)} gap</span>
            </button>`
          : "";
        return `${gapChip}
          <button class="mobile-play-chip ${p.id === state.selectedPlayId ? "active" : ""}" data-play-id="${p.id}">
            <span class="dot-mini ${sm.dot}"></span>
            <span>#${p.play_number}</span>
            <span class="muted">${escapeHtml(p.play_type)}</span>
            ${flagBadge}
          </button>`;
      })
      .join("");
  }

  function renderDDRedundancyAndScoreBoxes(play) {
    const ddBox = $("ddRedundancyBox");
    const sfBox = $("scoreSequenceBox");
    if (!ddBox || !sfBox) return;

    const isTwoPt = Boolean(play.is_two_pt) || play.score_flag === "likely_2pt";
    const status = play.dd_status || "none";
    const hasCalc = play.calculated_down != null && play.calculated_distance != null;
    const hasAi = play.ai_down != null && play.ai_distance != null && (play.ai_dd_confidence || "none") !== "none";
    const isPenalty = play.result === "Penalty";
    const isScrimmage = ["Run", "Pass"].includes(play.play_type) && play.phase !== "Special Teams" && !isTwoPt;
    const idx = state.plays.findIndex((p) => p.id === play.id);
    const hasFollowing = idx >= 0 && idx < state.plays.length - 1;

    // 1. Redundant Down & Distance Box
    if (!isTwoPt && (status === "verified" || status === "conflict" || status === "calc_only" || status === "ai_only" || play.dd_locked || isPenalty)) {
      ddBox.className = `dd-redundancy-box${status === "verified" ? " dd-verified" : status === "conflict" ? " dd-conflict" : ""}`;
      const rows = [];

      let badgeHtml = "";
      let metaHtml = "";
      if (status === "verified") {
        badgeHtml = `<span class="dd-badge dd-badge-verified">&#10003; Verified (Film + Calc)</span>`;
        metaHtml = `<span class="muted mono">Film &amp; Drive Math agree: ${escapeHtml(fmtDD(play.ai_down, play.ai_distance))}</span>`;
      } else if (status === "conflict") {
        badgeHtml = `<span class="dd-badge dd-badge-conflict">&#9888; Check D&amp;D</span>`;
        metaHtml = `<span class="muted">Film &amp; Drive Math disagree — check for missed play, penalty, or yards</span>`;
      } else if (status === "calc_only") {
        badgeHtml = `<span class="dd-badge dd-badge-info">Calc D&amp;D: ${escapeHtml(fmtDD(play.calculated_down, play.calculated_distance))}</span>`;
        metaHtml = `<span class="muted">Markers obscured on film</span>`;
      } else if (status === "ai_only") {
        badgeHtml = `<span class="dd-badge dd-badge-info">Film D&amp;D: ${escapeHtml(fmtDD(play.ai_down, play.ai_distance))}</span>`;
        metaHtml = `<span class="muted">Confidence: ${escapeHtml(play.ai_dd_confidence || "medium")}</span>`;
      } else if (play.dd_locked) {
        badgeHtml = `<span class="dd-badge dd-badge-locked">D&amp;D Locked</span>`;
      }

      const lockPill = play.dd_locked && status !== "none" ? `<span class="dd-badge dd-badge-locked">Locked</span>` : "";
      if (badgeHtml || lockPill) {
        rows.push(`<div class="dd-top-row"><div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">${badgeHtml}${lockPill}</div>${metaHtml}</div>`);
      }

      if (status === "conflict" && hasAi && hasCalc) {
        const filmLbl = fmtDD(play.ai_down, play.ai_distance);
        const calcLbl = fmtDD(play.calculated_down, play.calculated_distance);
        const filmActive = play.down === play.ai_down && play.distance === play.ai_distance ? " active" : "";
        const calcActive = play.down === play.calculated_down && play.distance === play.calculated_distance ? " active" : "";
        rows.push(`
          <div class="dd-actions-row">
            <button type="button" class="dd-pick-btn${filmActive}" data-use-dd-source="film" data-dd-down="${play.ai_down}" data-dd-dist="${play.ai_distance}">
              Use Film: ${escapeHtml(filmLbl)} (${escapeHtml(play.ai_dd_confidence)})
            </button>
            <button type="button" class="dd-pick-btn${calcActive}" data-use-dd-source="calc" data-dd-down="${play.calculated_down}" data-dd-dist="${play.calculated_distance}">
              Use Calc: ${escapeHtml(calcLbl)}
            </button>
          </div>`);
      } else if (status === "calc_only" && hasCalc && (play.down !== play.calculated_down || play.distance !== play.calculated_distance)) {
        rows.push(`
          <div class="dd-actions-row">
            <button type="button" class="dd-pick-btn" data-use-dd-source="calc" data-dd-down="${play.calculated_down}" data-dd-dist="${play.calculated_distance}">
              Use Calc: ${escapeHtml(fmtDD(play.calculated_down, play.calculated_distance))}
            </button>
          </div>`);
      }

      if (isPenalty) {
        const curEff = play.penalty_effect || "repeat_down";
        rows.push(`
          <div class="dd-actions-row">
            <span class="muted" style="font-size:11.5px;font-weight:600">Penalty D&amp;D:</span>
            <button type="button" class="dd-pick-btn ${curEff === "repeat_down" ? "active" : ""}" data-penalty-effect="repeat_down">Repeat Down</button>
            <button type="button" class="dd-pick-btn ${curEff === "auto_first" ? "active" : ""}" data-penalty-effect="auto_first">Auto 1st</button>
            <button type="button" class="dd-pick-btn ${curEff === "loss_of_down" ? "active" : ""}" data-penalty-effect="loss_of_down">Loss of Down</button>
          </div>`);
      }

      if ((play.dd_locked || isPenalty || isScrimmage) && hasFollowing) {
        rows.push(`
          <div class="dd-actions-row">
            <button type="button" id="btnRecalcDrive" class="btn btn-secondary btn-xs" data-recalc-drive="1">
              &#8635; Recalculate following drive plays
            </button>
            ${play.dd_locked ? `<button type="button" class="btn btn-ghost btn-xs" data-unlock-dd="1">Unlock D&amp;D</button>` : ""}
          </div>`);
      }

      ddBox.innerHTML = rows.join("");
    } else {
      ddBox.className = "dd-redundancy-box hidden";
      ddBox.innerHTML = "";
    }

    // 2. Sequence-Based Score & 2-Pt Conversion Box
    const sf = play.score_flag || "";
    if (isTwoPt || sf) {
      const boxCls = isTwoPt ? "sf-likely_2pt" : `sf-${sf}`;
      sfBox.className = `score-sequence-box ${boxCls}`;
      if (isTwoPt) {
        const resVal = play.two_pt_result || "";
        sfBox.innerHTML = `
          <div class="dd-top-row">
            <span class="dd-badge dd-badge-info">Likely 2-Pt Conversion</span>
            <span class="muted" style="font-size:11.5px">Kept out of normal D&amp;D &amp; separate from regular drive stats</span>
          </div>
          <div class="dd-actions-row">
            <button type="button" class="dd-pick-btn ${resVal === "Good" ? "active" : ""}" data-two-pt-result="Good">&#10003; Good</button>
            <button type="button" class="dd-pick-btn ${resVal === "No Good" ? "bad-active" : ""}" data-two-pt-result="No Good">&#10005; No Good</button>
            <button type="button" class="btn btn-ghost btn-xs" data-two-pt-clear="1">Not 2-Pt</button>
          </div>`;
      } else if (sf === "likely_td") {
        sfBox.innerHTML = `
          <div class="dd-top-row">
            <span class="dd-badge dd-badge-verified">Likely TD</span>
            <span class="muted" style="font-size:11.5px">Detected before PAT / 2-Pt + Kickoff sequence</span>
          </div>
          ${play.result !== "TD" ? `<div class="dd-actions-row"><button type="button" class="dd-pick-btn" data-mark-td="1">Set Result: TD</button></div>` : ""}`;
      } else if (sf === "pat") {
        sfBox.innerHTML = `
          <div class="dd-top-row">
            <span class="dd-badge dd-badge-conflict">PAT</span>
            <span class="muted" style="font-size:11.5px">Extra-point kick before Kickoff · drive resets to 1st &amp; 10 after Kickoff</span>
          </div>`;
      } else if (sf === "possible_score") {
        sfBox.innerHTML = `
          <div class="dd-top-row">
            <span class="dd-badge dd-badge-verified">Possible Score (TD / FG / Safety)</span>
            <span class="muted" style="font-size:11.5px">Scrimmage play followed directly by Kickoff</span>
          </div>
          ${play.result !== "TD" ? `<div class="dd-actions-row"><button type="button" class="dd-pick-btn" data-mark-td="1">Set Result: TD</button></div>` : ""}`;
      }
    } else {
      sfBox.className = "score-sequence-box hidden";
      sfBox.innerHTML = "";
    }
  }

  function renderTagger() {
    const play = getSelectedPlay();
    if (!play) {
      $("taggerPlayHeading").textContent = "No Play Selected";
      $("taggerConfidence").textContent = "";
      if ($("ddRedundancyBox")) $("ddRedundancyBox").classList.add("hidden");
      if ($("scoreSequenceBox")) $("scoreSequenceBox").classList.add("hidden");
      if ($("btnMergeNextPlay")) $("btnMergeNextPlay").disabled = true;
      return;
    }

    $("taggerPlayHeading").textContent = `Play #${play.play_number} (${fmtTime(play.start_sec)} – ${fmtTime(play.end_sec)})`;
    const sm = statusMeta(play.status);
    const pill = $("taggerStatusPill");
    pill.textContent = sm.label;
    pill.className = `status-pill ${sm.cls}`;

    const revText = play.needs_review && play.needs_review_reasons?.length
      ? ` · Review: ${play.needs_review_reasons.join(", ")}`
      : "";
    $("taggerConfidence").textContent =
      (play.ai_confidence != null ? `AI confidence: ${Math.round(play.ai_confidence * 100)}%` : "Manual entry") + revText;

    // Enable Merge Next only when another chronological play follows in the same game
    const mergeBtn = $("btnMergeNextPlay");
    if (mergeBtn) {
      const idxInGame = state.plays.findIndex((p) => p.id === play.id);
      mergeBtn.disabled = state.activePlaylist !== null || idxInGame < 0 || idxInGame >= state.plays.length - 1;
    }

    // Sync pill groups
    document.querySelectorAll(".tagger-body .pill-group[data-field]").forEach((grp) => {
      const field = grp.dataset.field;
      const val = play[field] === null || play[field] === undefined ? "" : String(play[field]);
      grp.querySelectorAll(".pill").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.val === val);
      });
    });

    $("inpDistance").value = play.distance ?? "";
    $("inpYards").value = play.yards_gained ?? 0;
    $("inpJersey").value = play.jersey_number || "";
    $("inpFormation").value = play.formation || "";
    $("inpNotes").value = play.notes || "";

    // Sync grouped Formation selector & source badge
    const selF = $("selFormation");
    if (selF) {
      const fVal = play.formation || "";
      const hasOpt = Array.from(selF.options).some((o) => o.value === fVal);
      if (fVal && !hasOpt) {
        const extra = document.createElement("option");
        extra.value = fVal;
        extra.textContent = fVal;
        selF.appendChild(extra);
      }
      selF.value = fVal;
    }
    const fBadge = $("formationSourceBadge");
    if (fBadge) {
      const isPb = play.formation_source === "playbook";
      fBadge.textContent = isPb ? "Playbook" : "Generic";
      fBadge.className = `src-badge ${isPb ? "src-playbook" : "src-generic"}`;
    }

    // Sync grouped Concept / Front selector, custom input & source badge
    const cVal = play.concept || "";
    if ($("inpConcept")) $("inpConcept").value = cVal;
    const selC = $("selConcept");
    if (selC) {
      const hasOpt = Array.from(selC.options).some((o) => o.value === cVal);
      if (cVal && !hasOpt) {
        const extra = document.createElement("option");
        extra.value = cVal;
        extra.textContent = cVal;
        selC.appendChild(extra);
      }
      selC.value = cVal;
    }
    const cBadge = $("conceptSourceBadge");
    if (cBadge) {
      if (cVal) {
        const isPb = play.concept_source === "playbook";
        cBadge.textContent = isPb ? "Playbook" : "Generic";
        cBadge.className = `src-badge ${isPb ? "src-playbook" : "src-generic"}`;
      } else {
        cBadge.className = "src-badge src-generic hidden";
      }
    }

    renderDDRedundancyAndScoreBoxes(play);

    // Quick jersey chips combining Team Roster + jerseys tagged in this game
    const rosterList = state.teamBundle?.roster || [];
    const rosterByNum = {};
    for (const r of rosterList) rosterByNum[r.jersey_number] = r;
    const jerseys = [
      ...new Set([
        ...rosterList.map((r) => r.jersey_number),
        ...state.plays.map((p) => p.jersey_number).filter(Boolean),
      ]),
    ].sort((a, b) => (Number(a) || 999) - (Number(b) || 999));

    $("quickJerseyChips").innerHTML = jerseys
      .map((j) => {
        const info = rosterByNum[j];
        const shortName = info?.player_name ? ` ${info.player_name.split(" ").slice(-1)[0]}` : "";
        const title = info ? `${info.player_name} (${info.position || ""})` : `#${j}`;
        return `<button class="jersey-chip ${play.jersey_number === j ? "active" : ""}" data-quick-jersey="${escapeHtml(j)}" title="${escapeHtml(title)}">#${escapeHtml(j)}${escapeHtml(shortName)}</button>`;
      })
      .join("");

    updateHud();
  }

  // ==================== PLAY MUTATIONS ====================

  const DD_RELOAD_KEYS = new Set([
    "start_sec",
    "phase",
    "down",
    "distance",
    "yards_gained",
    "result",
    "play_type",
    "formation",
    "concept",
    "penalty_effect",
    "dd_locked",
    "is_two_pt",
    "two_pt_result",
    "score_flag",
  ]);

  async function patchActivePlay(patch, quiet = true) {
    const play = getSelectedPlay();
    if (!play) return null;
    try {
      const updated = await api(`/api/plays/${play.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      });
      if (state.activePlaylist) {
        const pIdx = (state.activePlaylist.plays || []).findIndex((p) => p.id === updated.id);
        if (pIdx >= 0) {
          state.activePlaylist.plays[pIdx] = { ...state.activePlaylist.plays[pIdx], ...updated };
        }
      }
      if (play.game_id === state.activeGameId && Object.keys(patch).some((k) => DD_RELOAD_KEYS.has(k))) {
        state.plays = await api(`/api/games/${state.activeGameId}/plays`);
      } else {
        const idx = state.plays.findIndex((p) => p.id === updated.id);
        if (idx >= 0) {
          state.plays[idx] = { ...state.plays[idx], ...updated };
        }
      }
      renderPlayQueue();
      renderTagger();
      updateGameDropdownCounts();
      if (!quiet) showToast("Play updated");
      return updated;
    } catch (err) {
      showToast(err.message, true);
      return null;
    }
  }

  async function recalculateDriveFromCurrentPlay() {
    const play = getSelectedPlay();
    if (!play) return;
    try {
      const res = await api(`/api/plays/${play.id}/recalculate-drive`, { method: "POST" });
      state.plays = res.plays || (await api(`/api/games/${state.activeGameId}/plays`));
      renderPlayQueue();
      renderTagger();
      const reasonLabels = {
        drive_ended: "stopped at drive end",
        locked_play: "stopped at next manually locked play",
        phase_changed: "stopped at phase change",
        end_of_game: "reached end of game",
      };
      const why = reasonLabels[res.stopped_reason] ? ` (${reasonLabels[res.stopped_reason]})` : "";
      showToast(`Recalculated ${res.updated_count} following play(s)${why}`);
    } catch (err) {
      showToast(err.message, true);
    }
  }

  async function recalculateGameDDAndScoreFlags() {
    if (!state.activeGameId) return;
    const btns = [$("btnRecalcGameDD"), $("btnRecalcGameDDMobile")].filter(Boolean);
    btns.forEach((b) => (b.disabled = true));
    try {
      const res = await api(`/api/games/${state.activeGameId}/recalculate-dd`, { method: "POST" });
      state.plays = res.plays || [];
      renderPlayQueue();
      renderTagger();
      if (state.activeView === "stats") loadStats();
      showToast(
        `Recalculated D&D & Score Flags: ${res.verified_count} verified · ${res.conflict_count} to check · ${res.score_flags_count} score/2-pt flag(s)`
      );
    } catch (err) {
      showToast(err.message, true);
    } finally {
      btns.forEach((b) => (b.disabled = false));
    }
  }

  function updateGameDropdownCounts() {
    if (!state.activeGame) return;
    state.activeGame.play_count = state.plays.length;
    state.activeGame.confirmed_count = state.plays.filter((p) => p.status === "confirmed").length;
    const opt = $("gameSelect").querySelector(`option[value="${state.activeGame.id}"]`);
    if (opt) {
      opt.textContent = `${state.activeGame.title} (${state.activeGame.confirmed_count}/${state.activeGame.play_count})`;
    }
  }

  async function confirmAndNext() {
    const play = getSelectedPlay();
    if (!play) return;
    const listBefore = getVisiblePlays();
    const idxBefore = listBefore.findIndex((p) => p.id === play.id);
    await patchActivePlay({ status: "confirmed" }, true);
    showToast(`Play #${play.play_number} confirmed`);
    const listAfter = getVisiblePlays();
    if (!listAfter.length) return;
    const nextIdx = listAfter.some((p) => p.id === play.id)
      ? Math.min(listAfter.length - 1, listAfter.findIndex((p) => p.id === play.id) + 1)
      : Math.min(listAfter.length - 1, Math.max(0, idxBefore));
    if (listAfter[nextIdx] && listAfter[nextIdx].id !== play.id) {
      selectPlay(listAfter[nextIdx].id, true);
    }
  }

  async function addNewPlayAtCurrentTime() {
    if (!state.activeGameId) return;
    const now = state.playingIndividualClip ? 0 : Math.max(0, Number(video.currentTime) || 0);
    const maxDur = state.activeGame?.duration_sec || 60;
    const startSec = Number(Math.max(0, Math.min(now, Math.max(0, maxDur - 2))).toFixed(1));
    const endSec = Number(Math.min(maxDur || startSec + 6, startSec + 5.5).toFixed(1));
    const current = getSelectedPlay();
    try {
      const created = await api(`/api/games/${state.activeGameId}/plays`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          start_sec: startSec,
          end_sec: endSec > startSec ? endSec : startSec + 4.0,
          quarter: current?.quarter || "1",
          phase: current?.phase || "Offense",
          down: 1,
          distance: 10,
          hash: current?.hash || "M",
          field_zone: current?.field_zone || "",
          play_type: "Run",
          formation: current?.formation || "Shotgun",
          direction: "Middle",
          result: "Gain",
          yards_gained: 0,
          jersey_number: "",
          notes: "",
          status: "manual",
        }),
      });
      state.plays = await api(`/api/games/${state.activeGameId}/plays`);
      updateGameDropdownCounts();
      selectPlay(created.id, false);
      showToast(`Added Play #${created.play_number} at ${fmtTime(created.start_sec)}`);
    } catch (err) {
      showToast(err.message, true);
    }
  }

  async function deleteCurrentPlay() {
    const play = getSelectedPlay();
    if (!play) return;
    const visBefore = getVisiblePlays();
    const idx = visBefore.findIndex((p) => p.id === play.id);
    const targetGameId = play.game_id || state.activeGameId;
    try {
      const res = await api(`/api/plays/${play.id}`, { method: "DELETE" });
      if (state.activePlaylist) {
        state.activePlaylist.plays = (state.activePlaylist.plays || []).filter((p) => p.id !== play.id);
      }
      state.plays = await api(`/api/games/${state.activeGameId}/plays`);
      updateGameDropdownCounts();
      const visAfter = getVisiblePlays();
      if (visAfter.length) {
        const nextIdx = Math.min(Math.max(0, idx), visAfter.length - 1);
        selectPlay(visAfter[nextIdx].id, false);
      } else {
        state.selectedPlayId = null;
        renderPlayQueue();
        renderTagger();
      }
      const deletedSnapshot = res.deleted_play;
      showToast(`Removed Play #${play.play_number} (false clip)`, false, {
        label: "Undo",
        onUndo: async () => {
          if (!deletedSnapshot) return;
          try {
            const restored = await api(`/api/games/${targetGameId}/plays/restore`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ restore_play: deletedSnapshot }),
            });
            state.plays = restored.plays || (await api(`/api/games/${state.activeGameId}/plays`));
            updateGameDropdownCounts();
            if (restored.restored_play) selectPlay(restored.restored_play.id, false);
            else {
              renderPlayQueue();
              renderTagger();
            }
            showToast(`Restored Play #${restored.restored_play?.play_number || play.play_number}`);
          } catch (err) {
            showToast(err.message, true);
          }
        },
      });
    } catch (err) {
      showToast(err.message, true);
    }
  }

  async function mergeCurrentPlayWithNext() {
    const play = getSelectedPlay();
    if (!play || state.activePlaylist) return;
    const targetGameId = play.game_id || state.activeGameId;
    try {
      const res = await api(`/api/plays/${play.id}/merge-next`, { method: "POST" });
      state.plays = res.plays || (await api(`/api/games/${state.activeGameId}/plays`));
      updateGameDropdownCounts();
      selectPlay(res.merged_play.id, false);
      const undoPayload = res.undo;
      showToast(`Merged Play #${res.merged_play.play_number} with next clip`, false, {
        label: "Undo",
        onUndo: async () => {
          if (!undoPayload) return;
          try {
            const restored = await api(`/api/games/${targetGameId}/plays/restore`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(undoPayload),
            });
            state.plays = restored.plays || (await api(`/api/games/${state.activeGameId}/plays`));
            updateGameDropdownCounts();
            selectPlay(play.id, false);
            showToast("Undid clip merge");
          } catch (err) {
            showToast(err.message, true);
          }
        },
      });
    } catch (err) {
      showToast(err.message, true);
    }
  }

  // ==================== CUT-UP PLAYLISTS ====================

  async function loadPlaylists() {
    try {
      state.playlists = await api("/api/playlists");
    } catch (_) {
      state.playlists = [];
    }
    renderPlaylistsDropdown();
  }

  function renderPlaylistsDropdown() {
    const sel = $("selPlaylist");
    const delBtn = $("btnDeletePlaylist");
    if (!sel) return;
    const prevVal = sel.value;
    const opts = [`<option value="">Saved Cut-Up Playlists (${state.playlists.length})...</option>`];
    for (const pl of state.playlists) {
      const scopeTag = pl.game_id ? "Game" : "Season";
      opts.push(`<option value="${pl.id}">${escapeHtml(pl.name)} [${scopeTag}]</option>`);
    }
    sel.innerHTML = opts.join("");
    if (prevVal && state.playlists.some((p) => String(p.id) === prevVal)) {
      sel.value = prevVal;
    }
    if (delBtn) delBtn.classList.toggle("hidden", !sel.value);
  }

  function buildActiveQueueFilterObj() {
    const qf = state.queueFilters;
    const out = {};
    if (qf.down) out.down = Number(qf.down);
    if (qf.play_type) out.play_type = qf.play_type;
    if (qf.field_zone) out.field_zone = qf.field_zone;
    if (qf.min_yards !== "") out.min_yards = Number(qf.min_yards);
    if (state.needsReviewOnly) out.needs_review = true;
    return out;
  }

  async function saveCurrentPlaylist() {
    const filters = buildActiveQueueFilterObj();
    const inp = $("inpPlaylistName");
    let name = inp ? inp.value.trim() : "";
    if (!name) {
      const parts = [];
      if (filters.down) parts.push(`${fmtOrdinal(filters.down)} Down`);
      if (filters.field_zone) parts.push(filters.field_zone);
      if (filters.play_type) parts.push(filters.play_type);
      if (filters.min_yards != null) parts.push(`${filters.min_yards}+ yds`);
      if (filters.needs_review) parts.push("Needs Review");
      name = parts.length ? parts.join(" ") : "All Game Plays";
    }
    try {
      const created = await api("/api/playlists", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name,
          game_id: state.activeGameId || null,
          filters,
        }),
      });
      if (inp) inp.value = "";
      await loadPlaylists();
      if ($("selPlaylist")) {
        $("selPlaylist").value = String(created.id);
        if ($("btnDeletePlaylist")) $("btnDeletePlaylist").classList.remove("hidden");
      }
      showToast(`Saved Cut-Up Playlist "${created.name}"`);
    } catch (err) {
      showToast(err.message, true);
    }
  }

  async function playSelectedPlaylist() {
    const sel = $("selPlaylist");
    const plId = sel ? Number(sel.value) : 0;
    if (!plId) {
      showToast("Choose a saved Cut-Up Playlist first", true);
      return;
    }
    try {
      const res = await api(`/api/playlists/${plId}/plays`);
      if (!res.plays || !res.plays.length) {
        showToast(`No plays matched "${res.playlist?.name || "playlist"}"`, true);
        return;
      }
      state.activePlaylist = res;
      state.autoAdvance = true;
      state.loopClip = false;
      $("btnToggleAutoAdvance").classList.add("active");
      $("btnToggleLoop").classList.remove("active");
      selectPlay(res.plays[0].id, true);
      showToast(`Playing Cut-Up "${res.playlist.name}" (${res.play_count} clips)`);
    } catch (err) {
      showToast(err.message, true);
    }
  }

  function exitActivePlaylist() {
    state.activePlaylist = null;
    if (state.activeGame) configureVideoForGame(state.activeGame);
    const vis = getVisiblePlays();
    if (vis.length) {
      selectPlay(vis[0].id, false);
    } else {
      renderPlayQueue();
      renderTagger();
    }
    showToast("Exited Cut-Up Playlist");
  }

  async function deleteSelectedPlaylist() {
    const sel = $("selPlaylist");
    const plId = sel ? Number(sel.value) : 0;
    if (!plId) return;
    const pl = state.playlists.find((p) => p.id === plId);
    const ok = await confirmDialog({
      title: `Delete Cut-Up "${pl?.name || "Playlist"}"?`,
      message: "This deletes the saved filter playlist (plays themselves are not deleted).",
      confirmLabel: "Delete Playlist",
    });
    if (!ok) return;
    try {
      await api(`/api/playlists/${plId}`, { method: "DELETE" });
      if (state.activePlaylist?.playlist?.id === plId) {
        state.activePlaylist = null;
      }
      await loadPlaylists();
      renderPlayQueue();
      showToast("Cut-Up Playlist deleted");
    } catch (err) {
      showToast(err.message, true);
    }
  }

  async function trimCurrentPlay(edge, delta) {
    const play = getSelectedPlay();
    if (!play) return;
    const maxDur = state.activeGame?.duration_sec || 99999;
    let start = play.start_sec;
    let end = play.end_sec;
    if (edge === "start") {
      start = Math.max(0, Math.min(end - 0.5, Number((start + delta).toFixed(1))));
    } else {
      end = Math.min(maxDur, Math.max(start + 0.5, Number((end + delta).toFixed(1))));
    }
    await patchActivePlay({ start_sec: start, end_sec: end }, true);
    if (!state.playingIndividualClip) {
      jumpToTime(edge === "start" ? start : Math.max(start, end - 1.5), true);
    }
  }

  // ==================== STATS VIEW ====================

  async function loadStats() {
    const f = state.statsFilters;
    if (f.scope === "game" && !state.activeGameId) {
      $("kpiGrid").innerHTML = `<div class="kpi-card" style="grid-column:1/-1"><div class="kpi-label">No Game Loaded</div><div class="kpi-sub">Import an MP4 or select a Veo recording in Import &amp; Sync to view coaching stats.</div></div>`;
      $("chartRunPassDown").innerHTML = `<p class="muted">No active game.</p>`;
      $("chartRunPassDistance").innerHTML = `<p class="muted">No active game.</p>`;
      $("chartHashDirection").innerHTML = `<p class="muted">No active game.</p>`;
      if ($("chartFieldZones")) $("chartFieldZones").innerHTML = `<p class="muted">No active game.</p>`;
      $("chartDiscipline").innerHTML = `<p class="muted">No active game.</p>`;
      $("formationTableWrap").innerHTML = `<p class="muted" style="padding:14px">No active game.</p>`;
      if ($("conceptTableWrap")) $("conceptTableWrap").innerHTML = `<p class="muted" style="padding:14px">No active game.</p>`;
      $("playerTableWrap").innerHTML = `<p class="muted" style="padding:14px">No active game.</p>`;
      $("jerseyFilterChips").innerHTML = "";
      if ($("statsScopeBadge")) $("statsScopeBadge").textContent = "";
      return;
    }

    const qs = new URLSearchParams({
      scope: f.scope || "game",
      phase: f.phase,
      formation_source: f.formationSource || "All",
      confirmed_only: String(f.confirmedOnly),
      confirmed_players_only: String(f.confirmedPlayersOnly),
      jersey: f.jersey,
    });
    if (state.activeGameId) qs.set("game_id", String(state.activeGameId));
    if (f.scope === "opponent" && f.opponent) qs.set("opponent", f.opponent);

    const stats = await api(`/api/stats?${qs}`);

    // Populate opponent dropdown & scope badge
    const oppSel = $("selStatsOpponent");
    const opps = stats.available_opponents || [];
    if (oppSel) {
      oppSel.classList.toggle("hidden", f.scope !== "opponent");
      if (f.scope === "opponent") {
        oppSel.innerHTML = opps.length
          ? opps.map((o) => `<option value="${escapeHtml(o)}">${escapeHtml(o)}</option>`).join("")
          : `<option value="">No opponents found</option>`;
        if (stats.opponent) {
          f.opponent = stats.opponent;
          oppSel.value = stats.opponent;
        }
      }
    }
    const badge = $("statsScopeBadge");
    if (badge) {
      const gCnt = stats.games_included || 0;
      if (stats.scope === "season") {
        badge.textContent = `All Season · ${gCnt} ${gCnt === 1 ? "game" : "games"}`;
      } else if (stats.scope === "opponent") {
        badge.textContent = stats.opponent ? `vs ${stats.opponent} · ${gCnt} ${gCnt === 1 ? "game" : "games"}` : "No opponent games";
      } else {
        badge.textContent = state.activeGame ? state.activeGame.title : "Single Game";
      }
    }

    FilmRoomCharts.renderKpis($("kpiGrid"), stats);
    FilmRoomCharts.renderRunPassByDown($("chartRunPassDown"), stats);
    FilmRoomCharts.renderRunPassByDistance($("chartRunPassDistance"), stats);
    FilmRoomCharts.renderHashDirection($("chartHashDirection"), stats);
    if ($("chartFieldZones")) FilmRoomCharts.renderFieldZones($("chartFieldZones"), stats);
    FilmRoomCharts.renderDiscipline($("chartDiscipline"), stats);
    FilmRoomCharts.renderFormations($("formationTableWrap"), stats);
    if ($("conceptTableWrap")) FilmRoomCharts.renderConcepts($("conceptTableWrap"), stats);
    FilmRoomCharts.renderPlayers($("playerTableWrap"), stats);

    // Render confirmed jersey quick filter chips
    const chips = $("jerseyFilterChips");
    const jerseys = stats.confirmed_jerseys || [];
    chips.innerHTML = [
      `<button class="jersey-chip ${!f.jersey ? "active" : ""}" data-filter-jersey="">All</button>`,
      ...jerseys.map(
        (j) =>
          `<button class="jersey-chip ${f.jersey === j ? "active" : ""}" data-filter-jersey="${escapeHtml(j)}">#${escapeHtml(j)}</button>`
      ),
    ].join("");
  }

  // ==================== GEMINI, STORAGE & VEO SYNC ====================

  function renderAutomationPanel() {
    const h = state.health;
    if (!h) return;
    const p = h.proxy_spec;
    const segModel = h.gemini_segmentation_model || "models/gemini-3.8-flash";
    const segLvl = h.gemini_segmentation_thinking_level || "medium";
    const anaModel = h.gemini_analysis_model || h.gemini_model || "models/gemini-3.8-flash";
    const anaLvl = h.gemini_analysis_thinking_level || h.gemini_thinking_level || "high";
    const rpmDelay = h.gemini_analysis_rpm_delay_sec ?? 13;
    const batchSize = h.gemini_stage2_batch_size ?? 3;
    const tagMode = h.staged_tag_mode || "baseline";
    const tagModeLabels = {
      baseline: "Baseline (5fps + 2 stills, Flash)",
      hybrid: "Hybrid (2fps + 5 stills, Flash)",
      hybrid_pro: "5fps + 2 stills, high-thinking + 5 stills on hard clips",
      hybrid_pro_batch: "5fps + 2 stills, high-thinking + Batch Overnight (50% off)",
    };
    const maxTrialSec = Number(h.max_trial_seconds || 0);
    const fmtTrialCap = (sec) =>
      sec >= 3600 && sec % 3600 === 0 ? `${sec / 3600} hr` : sec >= 60 && sec % 60 === 0 ? `${sec / 60} min` : `${sec}s`;
    const trialBadge = maxTrialSec > 0 ? ` &middot; <strong>Trial cap: ${fmtTrialCap(maxTrialSec)}</strong>` : "";
    const modeNote = `<code>${escapeHtml(tagMode)}</code> (${escapeHtml(tagModeLabels[tagMode] || tagMode)})`;
    const modeSel = $("selStagedTagMode");
    if (modeSel && modeSel.dataset.userEdited !== "1") modeSel.value = tagMode;
    const trialSel = $("selMaxTrialSeconds");
    if (trialSel && trialSel.dataset.userEdited !== "1") {
      const targetTrial = String(maxTrialSec);
      if (!Array.from(trialSel.options).some((o) => o.value === targetTrial) && maxTrialSec > 0) {
        const legacyOpt = document.createElement("option");
        legacyOpt.value = targetTrial;
        legacyOpt.textContent = `Trial: first ${fmtTrialCap(maxTrialSec)} (current .env)`;
        trialSel.appendChild(legacyOpt);
      }
      if (Array.from(trialSel.options).some((o) => o.value === targetTrial)) {
        trialSel.value = targetTrial;
      }
    }
    const stageSummary = `Stage 1 (Play Segmentation): <code>${escapeHtml(segModel)}</code> (thinking: ${escapeHtml(segLvl)}) on <strong>${p.height}p @ ${p.fps}fps</strong> ${Math.round(p.segment_seconds / 60)}-min proxies &rarr; ffmpeg clip slicing.<br/>Stage 2 (Batched Clip Analysis): <code>${escapeHtml(anaModel)}</code> (thinking: ${escapeHtml(anaLvl)}, batches of ${batchSize}, ${rpmDelay}s pacing &le;5 RPM) on multi-part play clips (4 fps).<br/>Pass 3 tag mode: ${modeNote}${trialBadge}`;
    $("geminiStatusBox").innerHTML = h.gemini_configured
      ? `<strong style="color:var(--emerald)">Gemini API Ready (Two-Stage Pipeline)</strong><br/>${stageSummary}`
      : `<strong style="color:var(--amber)">GEMINI_API_KEY not set in .env</strong><br/>Copy <code>.env.example</code> to <code>.env</code> and add <code>GEMINI_API_KEY</code> to enable AI play detection.<br/>${stageSummary}`;

    const g = state.activeGame;
    const rawLine = g
      ? g.raw_video_exists
        ? `Active game raw MP4: <strong>${fmtBytes(g.raw_video_size_bytes)}</strong> (${g.raw_video_managed ? "managed in data/videos/" : "external path"}) &middot; Sliced play clips: <strong>${g.sliced_clip_count}</strong>`
        : `Active game raw MP4: <strong style="color:var(--amber)">Deleted</strong> &middot; Sliced play clips available: <strong>${g.sliced_clip_count}</strong>`
      : "No active game selected.";

    $("storageStatsBox").innerHTML = `
      ${rawLine}<br/>
      Disk totals — Videos: <strong>${fmtBytes(h.storage.videos_bytes)}</strong> &middot; Clips: <strong>${fmtBytes(h.storage.clips_bytes)}</strong> &middot; Temp Proxies: <strong>${fmtBytes(h.storage.proxies_bytes)}</strong>
    `;

    $("chkAutoDeleteRaw").checked = Boolean(h.auto_delete_raw_after_slice);
    const disableDelete = !g || !g.raw_video_exists || !g.raw_video_managed;
    $("btnDeleteRawOnly").disabled = disableDelete;
    $("btnSliceAndDeleteRaw").disabled = disableDelete;
    $("btnSliceAllClips").disabled = !g || !g.raw_video_exists;
    $("btnDeleteGameStorage").disabled = !g;
    $("btnRunGemini").disabled = !g || !g.raw_video_exists;

    // Veo .env credentials status
    const vcred = h.veo_credentials || {};
    const cBadge = $("veoCredsBadge");
    if (vcred.configured) {
      cBadge.textContent = ".env Login Saved";
      cBadge.className = "status-pill status-confirmed";
      $("veoCredsMeta").innerHTML = `Stored locally in <code>.env</code> as <strong>${escapeHtml(vcred.email)}</strong> (password hidden). Click <strong>Auto Sign-In &amp; Save Cookies</strong> or run <code>--login-from-env</code>.`;
    } else {
      cBadge.textContent = ".env Login Not Set";
      cBadge.className = "status-pill status-manual";
      $("veoCredsMeta").innerHTML = `Optional: save <code>VEO_EMAIL</code> &amp; <code>VEO_PASSWORD</code> locally in <code>.env</code> so Playwright signs into <code>app.veo.co</code> and saves <code>veo_cookies.json</code> automatically. If 2FA or CAPTCHA triggers, use the cookie fallback on the right.`;
    }
    if (!$("inpVeoEmail").matches(":focus") && vcred.email) {
      $("inpVeoEmail").value = vcred.email;
    }

    // Veo cookies status
    const vc = h.veo_cookies || {};
    const badge = $("veoCookieBadge");
    if (vc.configured) {
      badge.textContent = `Cookies Saved (${vc.cookie_count})`;
      badge.className = "status-pill status-confirmed";
      $("veoCookieMeta").innerHTML = `Saved at <code>${escapeHtml(vc.path)}</code><br/>Cookies: <strong>${vc.cookie_count}</strong> &middot; Domains: <code>${escapeHtml((vc.domains || []).join(", "))}</code><br/>Updated: ${escapeHtml(vc.updated_at || "")}`;
    } else {
      badge.textContent = "Cookies Not Set";
      badge.className = "status-pill status-ai";
      $("veoCookieMeta").innerHTML = `No Veo cookies saved yet. Auto sign-in on the left, upload/paste <code>veo_cookies.json</code> here as a fallback for 2FA/CAPTCHA, or run <code>python scripts/veo_sync.py --save-cookies</code>.`;
    }

    if (!$("inpVeoClubUrl").matches(":focus")) {
      $("inpVeoClubUrl").value = h.veo_club_url || "";
    }
  }

  async function loadCachedVeoRecordings() {
    try {
      const res = await api("/api/veo/recordings");
      state.veoRecordings = res.recordings || [];
      // Drop selections that are now already imported
      for (const r of state.veoRecordings) {
        if (r.already_imported) state.veoSelectedIds.delete(r.external_id);
      }
      renderVeoRecordings();
    } catch (_) {}
  }

  async function fetchVeoRecordings() {
    const btn = $("btnListVeoRecordings");
    btn.disabled = true;
    btn.textContent = "Listing...";
    $("veoSyncOutput").textContent = "Checking Veo club recordings page via Playwright...";
    try {
      const res = await api("/api/veo/recordings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ club_url: $("inpVeoClubUrl").value.trim() || null }),
      });
      state.veoRecordings = res.recordings || [];
      state.veoSelectedIds.clear();
      renderVeoRecordings();
      $("veoSyncOutput").textContent = `Found ${res.count} recording(s) (${res.already_imported_count} already imported).`;
      showToast(`Found ${res.count} Veo recording(s)`);
    } catch (err) {
      $("veoSyncOutput").textContent = err.message;
      showToast(err.message, true);
    } finally {
      btn.disabled = false;
      btn.textContent = "List Veo Recordings";
    }
  }

  function renderVeoRecordings() {
    const wrap = $("veoRecordingsTableWrap");
    const recs = state.veoRecordings || [];
    const importBtn = $("btnImportSelectedVeo");

    if (!recs.length) {
      wrap.innerHTML = `<p class="muted" style="margin:0">Click <strong>List Veo Recordings</strong> to inspect available matches on your Veo club page without downloading any videos yet.</p>`;
      importBtn.disabled = true;
      importBtn.textContent = "Download & Import Selected (0)";
      return;
    }

    wrap.innerHTML = `
      <table class="play-table" id="veoRecordingsTable">
        <thead>
          <tr>
            <th style="width:34px"></th>
            <th>Recording Title</th>
            <th>Date</th>
            <th>Duration</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody>
          ${recs
            .map((r) => {
              const checked = state.veoSelectedIds.has(r.external_id) ? "checked" : "";
              const disabled = r.already_imported ? "disabled" : "";
              const badge = r.already_imported
                ? `<span class="status-pill status-confirmed">Already Imported</span>`
                : `<span class="status-pill status-manual">New</span>`;
              return `
                <tr>
                  <td><input type="checkbox" data-veo-select="${escapeHtml(r.external_id)}" ${checked} ${disabled} aria-label="Select ${escapeHtml(r.title)}" /></td>
                  <td><strong>${escapeHtml(r.title)}</strong></td>
                  <td class="mono">${escapeHtml(r.game_date || "—")}</td>
                  <td class="mono">${escapeHtml(r.duration || "—")}</td>
                  <td>${badge}</td>
                </tr>`;
            })
            .join("")}
        </tbody>
      </table>`;

    const selCount = state.veoSelectedIds.size;
    importBtn.disabled = selCount === 0;
    importBtn.textContent = `Download & Import Selected (${selCount})`;
  }

  // ==================== LIVE FILM PROCESSING PIPELINE TRACKER ====================

  const PIPELINE_STAGE_LABELS = {
    idle: "Idle",
    downloading: "Downloading",
    importing: "Importing / Probing",
    proxying: "Building 2-min Proxies",
    uploading: "Uploading to Gemini",
    analyzing: "Analysing with Gemini",
    slicing: "Slicing Clips",
    cleanup: "Cleanup",
    completed: "Completed",
    failed: "Failed",
    cancelled: "Cancelled",
  };

  function renderStepPillsHtml(steps) {
    const list = steps && steps.length
      ? steps
      : [
          { id: "download", label: "Download", status: "pending" },
          { id: "proxy_clip", label: "Proxy / Clip", status: "pending" },
          { id: "analyze", label: "AI Analyse", status: "pending" },
          { id: "cleanup", label: "Cleanup", status: "pending" },
        ];
    return list
      .map((s, idx) => {
        const icon =
          s.status === "done"
            ? "&#10003;"
            : s.status === "failed"
            ? "&#10005;"
            : s.status === "active"
            ? "&#9679;"
            : "&#9675;";
        const arrow = idx < list.length - 1 ? `<span class="pipeline-step-arrow">&#8594;</span>` : "";
        return `<span class="pipeline-step-pill ${escapeHtml(s.status)}">${icon} ${escapeHtml(s.label)}</span>${arrow}`;
      })
      .join("");
  }

  function stopPipelineElapsedTicker() {
    if (state.pipelineElapsedTimer) {
      clearInterval(state.pipelineElapsedTimer);
      state.pipelineElapsedTimer = null;
    }
  }

  function refreshPipelineElapsedDom() {
    const p = state.pipeline;
    if (!p || !p.active) return;
    const deltaSec = Math.max(0, (Date.now() - state.pipelineAnchorTime) / 1000);
    const liveSec = state.pipelineAnchorElapsed + deltaSec;
    const elapsedText = fmtElapsed(liveSec);
    const stageText = PIPELINE_STAGE_LABELS[p.stage] || p.stage || "Running";
    if ($("globalPipelineElapsed")) $("globalPipelineElapsed").textContent = elapsedText;
    if ($("cardPipelineElapsed")) $("cardPipelineElapsed").textContent = elapsedText;
    const cell = $("cardPipelineElapsedStageVal");
    if (cell) cell.textContent = `${elapsedText} · ${stageText}`;
  }

  function startPipelineElapsedTicker() {
    if (state.pipelineElapsedTimer) return;
    state.pipelineElapsedTimer = setInterval(refreshPipelineElapsedDom, 1000);
  }

  function synthesizePipelineFromJob(job) {
    if (!job) return null;
    const rawPipe = job.pipeline;
    if (rawPipe && (rawPipe.active || (rawPipe.state && rawPipe.state !== "idle"))) {
      return rawPipe;
    }
    // Fallback if analysis_jobs row is active while in-memory pipeline snapshot is idle/absent
    if (["queued", "chunking", "uploading", "analyzing", "slicing"].includes(job.status)) {
      const stageMap = {
        queued: "proxying",
        chunking: "proxying",
        uploading: "uploading",
        analyzing: "analyzing",
        slicing: "slicing",
      };
      const stage = stageMap[job.status] || "analyzing";
      const segTotal = Number(job.total_segments) || 0;
      const segCur = Math.min(segTotal, Math.max(Number(job.completed_segments) || 0, segTotal > 0 ? 1 : 0));
      let elapsedSec = 0;
      if (job.created_at) {
        const ts = Date.parse(job.created_at);
        if (!Number.isNaN(ts)) elapsedSec = Math.max(0, (Date.now() - ts) / 1000);
      }
      const proxyDone = ["uploading", "analyzing", "slicing"].includes(stage);
      const steps = [
        { id: "download", label: "Download", status: "skipped" },
        { id: "proxy_clip", label: "Proxy / Clip", status: stage === "proxying" || stage === "slicing" ? "active" : proxyDone ? "done" : "pending" },
        { id: "analyze", label: "AI Analyse", status: stage === "uploading" || stage === "analyzing" ? "active" : "pending" },
        { id: "cleanup", label: "Cleanup", status: "pending" },
      ];
      return {
        active: true,
        state: "running",
        job_type: "gemini_analysis",
        title: state.activeGame?.title || "Gemini Film Analysis",
        game_id: job.game_id || state.activeGameId,
        stage,
        progress_pct: Number(job.progress_pct) || 5,
        message: job.message || "Analysing film with Gemini...",
        download: { filename: "", bytes_downloaded: 0, total_bytes: 0, speed_bps: 0, pct: 0 },
        segments: { current: segCur, total: segTotal },
        clips: { current: 0, total: 0 },
        plays_detected: Number(job.plays_detected) || 0,
        errors: job.error ? [job.error] : [],
        error: job.error || "",
        elapsed_sec: elapsedSec,
        dismissed: false,
        retry_payload: { action: "gemini_analysis", game_id: job.game_id || state.activeGameId, replace_ai: true },
        steps,
      };
    }
    return rawPipe || null;
  }

  function renderPipelineTracker(p) {
    if (!p) return;
    const isActive = Boolean(p.active);
    const effectiveState = isActive ? "running" : (p.state || "idle");
    const normalized = { ...p, active: isActive, state: effectiveState };
    state.pipeline = normalized;

    if (isActive) {
      state.pipelineAnchorElapsed = Math.max(0, Number(normalized.elapsed_sec) || 0);
      state.pipelineAnchorTime = Date.now();
      startPipelineElapsedTicker();
    } else {
      stopPipelineElapsedTicker();
    }

    const bar = $("globalPipelineBar");
    const card = $("pipelineTrackerCard");

    const stageText = PIPELINE_STAGE_LABELS[normalized.stage] || normalized.stage || (isActive ? "Running" : "Idle");
    const elapsedText = fmtElapsed(normalized.elapsed_sec || 0);
    const pct = Math.max(0, Math.min(100, Number(normalized.progress_pct) || 0));
    const dl = normalized.download || {};
    const seg = normalized.segments || {};
    const clips = normalized.clips || {};
    const exactError = (normalized.errors && normalized.errors.length ? normalized.errors.join("\n") : normalized.error) || "";
    const canRetry = !isActive && effectiveState === "failed" && Boolean(normalized.retry_payload);
    const canDismiss = !isActive && effectiveState !== "idle";
    const cancelRequested = Boolean(normalized.cancel_requested);

    // Build compact counters summary
    const counterParts = [];
    if (dl.bytes_downloaded > 0) {
      const dlStr = dl.total_bytes > 0
        ? `${fmtBytes(dl.bytes_downloaded)} / ${fmtBytes(dl.total_bytes)} (${dl.pct || 0}%)`
        : fmtBytes(dl.bytes_downloaded);
      const spd = dl.speed_bps > 0 ? ` · ${fmtBytes(dl.speed_bps)}/s` : "";
      counterParts.push(`${dlStr}${spd}`);
    }
    if (seg.total > 0) counterParts.push(`Seg ${seg.current}/${seg.total}`);
    if (clips.total > 0) counterParts.push(`Clip ${clips.current}/${clips.total}`);
    if (normalized.plays_detected > 0) counterParts.push(`${normalized.plays_detected} plays`);
    const countersStr = counterParts.join(" · ");

    const stepsHtml = renderStepPillsHtml(normalized.steps);

    // 1. Global persistent status bar (visible across all tabs when active or un-dismissed completed/failed)
    if (bar) {
      const showBar = isActive || (effectiveState !== "idle" && !normalized.dismissed);
      bar.classList.toggle("hidden", !showBar);
      if (showBar) {
        bar.className = `pipeline-bar state-${effectiveState}`;
        $("globalPipelineDot").className = `pipeline-dot ${effectiveState}`;
        $("globalPipelineTitle").textContent = normalized.title || "Film Processing";
        $("globalPipelineStage").textContent = stageText;
        $("globalPipelineElapsed").textContent = elapsedText;
        $("globalPipelineMsg").textContent = normalized.message || stageText;
        $("globalPipelineCounters").textContent = countersStr;
        $("globalPipelinePct").textContent = `${pct}%`;
        const fill = $("globalPipelineFill");
        fill.style.width = `${pct}%`;
        fill.className = `pipeline-progress-fill ${effectiveState}`;

        if ($("btnGlobalPipelineCancel")) {
          $("btnGlobalPipelineCancel").classList.toggle("hidden", !isActive);
          $("btnGlobalPipelineCancel").disabled = cancelRequested;
          $("btnGlobalPipelineCancel").textContent = cancelRequested ? "Stopping..." : "Cancel / Stop Job";
        }
        $("btnGlobalPipelineRetry").classList.toggle("hidden", !canRetry);
        $("btnGlobalPipelineDismiss").classList.toggle("hidden", !canDismiss);

        const expanded = state.pipelineExpanded || effectiveState === "failed";
        $("globalPipelineDetails").classList.toggle("hidden", !expanded);
        $("btnGlobalPipelineExpand").setAttribute("aria-expanded", String(expanded));
        $("btnGlobalPipelineExpand").textContent = expanded ? "Hide" : "Details";
        $("globalPipelineSteps").innerHTML = stepsHtml;

        const metaBits = [];
        if (dl.filename) metaBits.push(`File: ${dl.filename}`);
        if (dl.bytes_downloaded > 0) {
          metaBits.push(
            `Download: ${fmtBytes(dl.bytes_downloaded)}` +
              (dl.total_bytes > 0 ? ` / ${fmtBytes(dl.total_bytes)} (${dl.pct || 0}%)` : "") +
              (dl.speed_bps > 0 ? ` @ ${fmtBytes(dl.speed_bps)}/s` : "")
          );
        }
        if (seg.total > 0) metaBits.push(`Proxy / AI Segments: ${seg.current} of ${seg.total}`);
        if (clips.total > 0) metaBits.push(`Sliced Clips: ${clips.current} of ${clips.total}`);
        if (normalized.plays_detected > 0) metaBits.push(`Plays Detected: ${normalized.plays_detected}`);
        metaBits.push(`Elapsed: ${elapsedText}`);
        $("globalPipelineMeta").innerHTML = metaBits.map((m) => `<span>${escapeHtml(m)}</span>`).join("");

        const errBox = $("globalPipelineError");
        if (exactError) {
          errBox.classList.remove("hidden");
          errBox.innerHTML = `<strong>Error details:</strong> ${escapeHtml(exactError).replace(/\n/g, "<br/>")}`;
        } else {
          errBox.classList.add("hidden");
          errBox.textContent = "";
        }
      }
    }

    // 2. Detailed Pipeline Tracker Card inside Import & Sync
    if (card) {
      $("cardPipelineDot").className = `pipeline-dot ${effectiveState}`;
      $("cardPipelineTitle").textContent = normalized.title ? `Film Processing — ${normalized.title}` : "Film Processing Pipeline";
      $("cardPipelineSub").textContent = effectiveState === "idle"
        ? "Live status across Download, Proxy / Clip, Gemini AI Analyse, and Cleanup"
        : `Stage: ${stageText}`;
      const stBadge = $("cardPipelineStateBadge");
      stBadge.textContent = effectiveState === "running" ? stageText : effectiveState.charAt(0).toUpperCase() + effectiveState.slice(1);
      stBadge.className = `status-pill ${
        effectiveState === "completed" ? "status-confirmed" : effectiveState === "failed" ? "status-ai" : "status-manual"
      }`;
      $("cardPipelineElapsed").textContent = elapsedText;
      if ($("btnCardPipelineCancel")) {
        $("btnCardPipelineCancel").classList.toggle("hidden", !isActive);
        $("btnCardPipelineCancel").disabled = cancelRequested;
        $("btnCardPipelineCancel").textContent = cancelRequested ? "Stopping..." : "Cancel / Stop Job";
      }
      $("btnCardPipelineRetry").classList.toggle("hidden", !canRetry);
      $("btnCardPipelineDismiss").classList.toggle("hidden", !canDismiss);

      $("cardPipelineSteps").innerHTML = stepsHtml;
      $("cardPipelineMsg").textContent =
        normalized.message || "Idle — start a Veo import, Gemini AI analysis, or ffmpeg clip slice to track live progress here.";
      $("cardPipelinePct").textContent = `${pct}%`;
      const cFill = $("cardPipelineFill");
      cFill.style.width = `${pct}%`;
      cFill.className = `pipeline-progress-fill ${effectiveState}`;

      const dlCellVal = dl.bytes_downloaded > 0
        ? `${fmtBytes(dl.bytes_downloaded)}${dl.total_bytes > 0 ? ` / ${fmtBytes(dl.total_bytes)}` : ""}${dl.speed_bps > 0 ? ` · ${fmtBytes(dl.speed_bps)}/s` : ""}`
        : dl.filename || "—";
      const segClipVal = clips.total > 0
        ? `Clip ${clips.current} / ${clips.total}`
        : seg.total > 0
        ? `Segment ${seg.current} / ${seg.total}`
        : "—";

      $("cardPipelineStats").innerHTML = `
        <div class="pipeline-stat-cell">
          <div class="pipeline-stat-label">Download</div>
          <div class="pipeline-stat-val mono" title="${escapeHtml(dl.filename || "")}">${escapeHtml(dlCellVal)}</div>
        </div>
        <div class="pipeline-stat-cell">
          <div class="pipeline-stat-label">Segments / Clips</div>
          <div class="pipeline-stat-val mono">${escapeHtml(segClipVal)}</div>
        </div>
        <div class="pipeline-stat-cell">
          <div class="pipeline-stat-label">Plays Detected</div>
          <div class="pipeline-stat-val mono">${normalized.plays_detected || 0}</div>
        </div>
        <div class="pipeline-stat-cell">
          <div class="pipeline-stat-label">Elapsed / Stage</div>
          <div id="cardPipelineElapsedStageVal" class="pipeline-stat-val mono">${escapeHtml(elapsedText)} · ${escapeHtml(stageText)}</div>
        </div>`;

      const cErr = $("cardPipelineError");
      if (exactError) {
        cErr.classList.remove("hidden");
        cErr.innerHTML = `<strong>Exact Error:</strong> ${escapeHtml(exactError).replace(/\n/g, "<br/>")}`;
      } else {
        cErr.classList.add("hidden");
        cErr.textContent = "";
      }
    }
  }

  function stopPipelinePolling() {
    if (state.pipelinePollTimer) {
      clearInterval(state.pipelinePollTimer);
      state.pipelinePollTimer = null;
    }
  }

  function stopJobPolling() {
    if (state.jobPollTimer) {
      clearInterval(state.jobPollTimer);
      state.jobPollTimer = null;
    }
  }

  function startPipelinePolling() {
    if (state.pipelinePollTimer) return;
    state.pipelinePollTimer = setInterval(pollPipelineStatusOnce, 2000);
  }

  async function pollPipelineStatusOnce() {
    if (state.pipelinePollInFlight) return;
    state.pipelinePollInFlight = true;
    try {
      let p = await api("/api/pipeline/status");
      if (!p.active && p.state === "idle" && state.activeGameId) {
        try {
          const job = await api(`/api/games/${state.activeGameId}/analysis-job`);
          const fallbackPipe = synthesizePipelineFromJob(job);
          if (fallbackPipe && (fallbackPipe.active || fallbackPipe.state !== "idle")) {
            p = fallbackPipe;
            if (["queued", "chunking", "uploading", "analyzing", "slicing"].includes(job.status)) {
              const banner = $("analysisBanner");
              if (banner) banner.classList.remove("hidden");
              if ($("analysisBannerText")) $("analysisBannerText").textContent = job.message || "Analyzing film...";
              if ($("analysisBannerPct")) $("analysisBannerPct").textContent = `${job.progress_pct || 0}%`;
              if ($("analysisBannerBar")) $("analysisBannerBar").style.width = `${job.progress_pct || 5}%`;
            }
          }
        } catch (_) {}
      }
      const prevActive = state.wasPipelineActive;
      state.wasPipelineActive = Boolean(p.active);
      renderPipelineTracker(p);

      if (p.active) {
        startPipelinePolling();
      } else {
        stopPipelinePolling();
        if (prevActive) {
          stopJobPolling();
          await loadGames(p.game_id || state.activeGameId);
          await loadHealthAndAutomation();
          await loadCachedVeoRecordings();
          if (p.state === "failed") {
            showToast(p.error || p.message || "Film processing failed", true);
          } else if (p.state === "completed") {
            showToast(p.message || "Film processing complete");
          }
        }
      }
    } catch (_) {
    } finally {
      state.pipelinePollInFlight = false;
    }
  }

  async function dismissPipelineStatus() {
    try {
      const p = await api("/api/pipeline/dismiss", { method: "POST" });
      state.pipelineExpanded = false;
      renderPipelineTracker(p);
    } catch (err) {
      showToast(err.message, true);
    }
  }

  async function cancelPipelineJob() {
    if ($("btnGlobalPipelineCancel")) {
      $("btnGlobalPipelineCancel").disabled = true;
      $("btnGlobalPipelineCancel").textContent = "Stopping...";
    }
    if ($("btnCardPipelineCancel")) {
      $("btnCardPipelineCancel").disabled = true;
      $("btnCardPipelineCancel").textContent = "Stopping...";
    }
    try {
      const p = await api("/api/pipeline/cancel", { method: "POST" });
      renderPipelineTracker(p);
      showToast("Cancellation requested — stopping active job cleanly...");
      startPipelinePolling();
    } catch (err) {
      if ($("btnGlobalPipelineCancel")) {
        $("btnGlobalPipelineCancel").disabled = false;
        $("btnGlobalPipelineCancel").textContent = "Cancel / Stop Job";
      }
      if ($("btnCardPipelineCancel")) {
        $("btnCardPipelineCancel").disabled = false;
        $("btnCardPipelineCancel").textContent = "Cancel / Stop Job";
      }
      showToast(err.message, true);
    }
  }

  async function resumeStage2Analysis() {
    if (!state.activeGameId) return;
    try {
      const modeSel = $("selStagedTagMode");
      const modeVal = modeSel && modeSel.value ? modeSel.value : "";
      const modeQs = modeVal ? `?staged_tag_mode=${encodeURIComponent(modeVal)}` : "";
      const job = await api(`/api/games/${state.activeGameId}/resume-stage2${modeQs}`, { method: "POST" });
      showToast(`Resuming Stage 2 on ${job.unanalyzed_count || "unanalyzed"} clip(s)${modeVal ? ` (${modeVal})` : ""}...`);
      state.wasPipelineActive = true;
      updateAnalysisBanner(job);
      startPipelinePolling();
      startJobPolling();
      await pollPipelineStatusOnce();
    } catch (err) {
      showToast(err.message, true);
    }
  }

  function clearReviewStageAlert() {
    const box = $("reviewStageAlert");
    if (!box) return;
    box.innerHTML = "";
    box.classList.add("hidden");
  }

  function showReviewStageAlert(message, { stage = null, canForce = false } = {}) {
    const box = $("reviewStageAlert");
    if (!box) return;
    box.innerHTML = "";
    const msgEl = document.createElement("span");
    msgEl.className = "review-stage-alert-text";
    msgEl.textContent = message;
    box.appendChild(msgEl);

    const actions = document.createElement("div");
    actions.className = "review-stage-alert-actions";
    if (canForce && stage != null) {
      const btnForce = document.createElement("button");
      btnForce.type = "button";
      btnForce.className = "btn btn-secondary btn-xs";
      btnForce.textContent = `Force re-run Pass ${stage}`;
      btnForce.addEventListener("click", () => runReviewStage(stage, true));
      actions.appendChild(btnForce);
    }
    const btnClose = document.createElement("button");
    btnClose.type = "button";
    btnClose.className = "btn btn-ghost btn-xs";
    btnClose.setAttribute("aria-label", "Dismiss error");
    btnClose.textContent = "×";
    btnClose.addEventListener("click", clearReviewStageAlert);
    actions.appendChild(btnClose);

    box.appendChild(actions);
    box.classList.remove("hidden");
  }

  async function runReviewStage(stage, forceOverride = null, escalateOnly = false) {
    clearReviewStageAlert();
    if (!state.activeGameId) {
      const msg = "Select a game first before running a review pass.";
      showReviewStageAlert(msg);
      showToast(msg, true);
      return;
    }
    const force = escalateOnly
      ? false
      : forceOverride !== null
        ? Boolean(forceOverride)
        : Boolean($("chkReviewStageForce")?.checked);
    const modeSel = $("selStagedTagMode");
    const modeVal = !escalateOnly && stage === 3 && modeSel && modeSel.value ? modeSel.value : "";
    const qsParams = new URLSearchParams();
    if (escalateOnly) qsParams.set("escalate_only", "true");
    if (force) qsParams.set("force", "true");
    if (modeVal) qsParams.set("staged_tag_mode", modeVal);
    const qs = qsParams.toString() ? `?${qsParams.toString()}` : "";
    const stageLabel = escalateOnly ? "Pass 3.5 (Second Look)" : `Pass ${stage}`;
    try {
      const job = await api(`/api/games/${state.activeGameId}/review-stage/${stage}${qs}`, { method: "POST" });
      showToast(`${stageLabel} started on ${job.eligible_count} clip(s)${modeVal ? ` (${modeVal})` : ""}${force ? " (force)" : ""}...`);
      state.wasPipelineActive = true;
      updateAnalysisBanner(job);
      startPipelinePolling();
      startJobPolling();
      await pollPipelineStatusOnce();
    } catch (err) {
      const detail = err?.detail || err?.message || `${stageLabel} request failed`;
      const prefix = err?.status ? `${stageLabel} (${err.status}): ` : `${stageLabel}: `;
      console.error("Review stage request failed:", { stage, force, escalateOnly, status: err?.status, detail });
      const canForce = !escalateOnly && !force && /force/i.test(detail);
      showReviewStageAlert(`${prefix}${detail}`, { stage, canForce });
      showToast(detail, true);
    }
  }

  async function retryPipelineJob() {
    const rp = state.pipeline?.retry_payload;
    if (!rp || !rp.action) {
      showToast("No retryable job details available", true);
      return;
    }
    try {
      if (rp.action === "veo_selective") {
        await api("/api/veo/import-selected", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            matches: rp.matches,
            run_analysis: rp.run_analysis,
            delete_raw_after_slice: rp.delete_raw_after_slice,
          }),
        });
        showToast("Retrying Veo selective import...");
        startVeoSyncPolling();
      } else if (rp.action === "veo_auto") {
        await api("/api/veo/sync", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            club_url: rp.club_url,
            dry_run: rp.dry_run,
            limit: rp.limit,
            skip_analyze: rp.skip_analyze,
            delete_raw_after_slice: rp.delete_raw_after_slice,
          }),
        });
        showToast("Retrying Veo auto-sync...");
        startVeoSyncPolling();
      } else if (rp.action === "review_stage" && rp.game_id) {
        const qs = new URLSearchParams();
        if (rp.escalate_only) qs.set("escalate_only", "true");
        if (rp.force) qs.set("force", "true");
        if (rp.staged_tag_mode) qs.set("staged_tag_mode", rp.staged_tag_mode);
        const qsStr = qs.toString() ? `?${qs.toString()}` : "";
        await api(`/api/games/${rp.game_id}/review-stage/${rp.stage}${qsStr}`, { method: "POST" });
        state.wasPipelineActive = true;
        startPipelinePolling();
        startJobPolling();
        await pollPipelineStatusOnce();
      } else if (rp.action === "resume_stage2" && rp.game_id) {
        const qs = new URLSearchParams();
        if (rp.video_processing_mode) qs.set("video_processing_mode", rp.video_processing_mode);
        if (rp.staged_tag_mode) qs.set("staged_tag_mode", rp.staged_tag_mode);
        const qsStr = qs.toString() ? `?${qs.toString()}` : "";
        const job = await api(`/api/games/${rp.game_id}/resume-stage2${qsStr}`, { method: "POST" });
        updateAnalysisBanner(job);
        showToast("Retrying Resume Stage 2...");
        startJobPolling();
      } else if (rp.action === "gemini_analysis" && rp.game_id) {
        const qs = new URLSearchParams();
        qs.set("replace_ai", rp.replace_ai !== false ? "true" : "false");
        if (rp.segment_seconds) qs.set("segment_seconds", String(rp.segment_seconds));
        if (rp.video_processing_mode) qs.set("video_processing_mode", rp.video_processing_mode);
        if (rp.staged_tag_mode) qs.set("staged_tag_mode", rp.staged_tag_mode);
        if (rp.max_trial_seconds && Number(rp.max_trial_seconds) > 0) qs.set("max_trial_seconds", String(rp.max_trial_seconds));
        const job = await api(`/api/games/${rp.game_id}/analyze?${qs.toString()}`, { method: "POST" });
        updateAnalysisBanner(job);
        showToast("Retrying Gemini AI analysis (reusing cached proxies)...");
        startJobPolling();
      } else if (rp.action === "slice_clips" && rp.game_id) {
        showToast("Retrying ffmpeg clip slicing...");
        await api(`/api/games/${rp.game_id}/slice-all`, { method: "POST" });
        await loadGames(rp.game_id);
        await loadHealthAndAutomation();
      }
      await pollPipelineStatusOnce();
    } catch (err) {
      showToast(err.message, true);
    }
  }

  async function importSelectedVeo() {
    const selected = state.veoRecordings.filter((r) => state.veoSelectedIds.has(r.external_id) && !r.already_imported);
    if (!selected.length) {
      showToast("Select at least one new recording to import", true);
      return;
    }
    try {
      await api("/api/veo/import-selected", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          matches: selected.map((m) => ({
            external_id: m.external_id,
            title: m.title,
            match_url: m.match_url,
            game_date: m.game_date || "",
            duration: m.duration || "",
          })),
          run_analysis: state.veoRunAnalysisOnImport,
        }),
      });
      const modeLabel = state.veoRunAnalysisOnImport ? "+ Gemini AI analysis" : "(video only)";
      $("veoSyncOutput").textContent = `Downloading ${selected.length} selected recording(s) ${modeLabel}...`;
      showToast(`Started importing ${selected.length} Veo recording(s)`);
      state.wasPipelineActive = true;
      await pollPipelineStatusOnce();
      startVeoSyncPolling();
    } catch (err) {
      $("veoSyncOutput").textContent = err.message;
      showToast(err.message, true);
    }
  }

  function startVeoSyncPolling() {
    clearInterval(state.veoSyncPollTimer);
    startPipelinePolling();
    state.veoSyncPollTimer = setInterval(async () => {
      try {
        const st = await api("/api/veo/sync/status");
        if (st.pipeline) renderPipelineTracker(st.pipeline);
        const msg = st.last_error || st.message || (st.running ? "Running Veo import..." : "");
        $("veoSyncOutput").textContent = msg;
        $("veoAutoSyncOutput").textContent = msg;
        if (!st.running) {
          clearInterval(state.veoSyncPollTimer);
          await loadGames();
          await loadHealthAndAutomation();
          await loadCachedVeoRecordings();
          await pollPipelineStatusOnce();
          if (st.last_error) {
            showToast(st.last_error, true);
          } else if (st.message) {
            showToast(st.message);
          }
        }
      } catch (_) {}
    }, 2000);
  }

  async function startGeminiAnalysis() {
    if (!state.activeGameId) return;
    try {
      const pf = await api(`/api/games/${state.activeGameId}/preflight`).catch(() => state.preflight);
      if (pf) {
        state.preflight = pf;
        renderPreflight();
      }
      if (pf && pf.warnings && pf.warnings.length) {
        const ok = await confirmDialog({
          title: "Pre-Flight Check Warnings",
          message: `${pf.warnings.join(" • ")} — Start Gemini analysis anyway?`,
          confirmLabel: "Run Analysis Anyway",
        });
        if (!ok) return;
      }
      const qs = new URLSearchParams();
      const segSel = $("selProxySegDuration");
      if (segSel && segSel.value) qs.set("segment_seconds", segSel.value);
      const modeSel = $("selStagedTagMode");
      const modeVal = modeSel && modeSel.value ? modeSel.value : "";
      if (modeVal) qs.set("staged_tag_mode", modeVal);
      const trialSel = $("selMaxTrialSeconds");
      const trialVal = trialSel && trialSel.value ? Number(trialSel.value) : 0;
      if (trialVal > 0) qs.set("max_trial_seconds", String(trialVal));
      const qsStr = qs.toString() ? `?${qs.toString()}` : "";
      const job = await api(`/api/games/${state.activeGameId}/analyze${qsStr}`, { method: "POST" });
      showToast(`Started Gemini analysis${modeVal ? ` (${modeVal})` : ""}${trialVal > 0 ? ` — ${trialVal}s trial` : ""}...`);
      state.wasPipelineActive = true;
      updateAnalysisBanner(job);
      startPipelinePolling();
      startJobPolling();
      await pollPipelineStatusOnce();
    } catch (err) {
      showToast(err.message, true);
    }
  }

  function updateAnalysisBanner(job) {
    const banner = $("analysisBanner");
    const statusText = $("importJobStatus");
    const resolvedPipe = synthesizePipelineFromJob(job);
    if (resolvedPipe) {
      renderPipelineTracker(resolvedPipe);
      if (resolvedPipe.active) {
        state.wasPipelineActive = true;
        startPipelinePolling();
      }
    }

    if (!job || job.status === "idle") {
      if (banner) banner.classList.add("hidden");
      return;
    }
    if (statusText) statusText.textContent = `[${job.status}] ${job.error || job.message || ""}`;
    if (["queued", "chunking", "uploading", "analyzing", "slicing"].includes(job.status)) {
      if (banner) banner.classList.remove("hidden");
      if ($("analysisBannerText")) $("analysisBannerText").textContent = job.message || "Analyzing film...";
      if ($("analysisBannerPct")) $("analysisBannerPct").textContent = `${job.progress_pct || 0}%`;
      if ($("analysisBannerBar")) $("analysisBannerBar").style.width = `${job.progress_pct || 5}%`;
    } else if (banner) {
      banner.classList.add("hidden");
    }
  }

  async function pollAnalysisJobOnce() {
    if (!state.activeGameId) return;
    try {
      const job = await api(`/api/games/${state.activeGameId}/analysis-job`);
      updateAnalysisBanner(job);
      const isJobRunning = ["queued", "chunking", "uploading", "analyzing", "slicing"].includes(job.status);
      if (isJobRunning || job.pipeline?.active) {
        state.wasPipelineActive = true;
        startPipelinePolling();
      }
      if (isJobRunning) {
        startJobPolling();
      }
    } catch (_) {}
  }

  async function clearAllPlaysForActiveGame() {
    clearReviewStageAlert();
    if (!state.activeGameId) {
      showToast("Select a game first.", true);
      return;
    }
    const title = state.activeGame?.title || `Game #${state.activeGameId}`;
    const ok = await confirmDialog({
      title: "Clear All Plays & Temp Clips?",
      message: `Delete ALL plays (including confirmed plays), sliced clips, and temporary Stage 1 proxy/cache files for "${title}"? Your raw full-game MP4 video will NOT be deleted.`,
      confirmLabel: "Clear All Plays",
    });
    if (!ok) return;
    try {
      const res = await api(`/api/games/${state.activeGameId}/plays`, { method: "DELETE" });
      const freedTxt = res.bytes_freed ? ` (${fmtBytes(res.bytes_freed)} freed)` : "";
      showToast(`Cleared ${res.deleted_count} play(s) and temp clips${freedTxt}. Raw MP4 kept.`);
      await loadGames(state.activeGameId);
      await loadHealthAndAutomation();
    } catch (err) {
      const detail = err?.detail || err?.message || "Failed to clear plays";
      showReviewStageAlert(`Clear plays: ${detail}`);
      showToast(detail, true);
    }
  }

  function startJobPolling() {
    if (state.jobPollTimer) return;
    state.jobPollTimer = setInterval(async () => {
      if (!state.activeGameId || state.jobPollInFlight) return;
      state.jobPollInFlight = true;
      try {
        const job = await api(`/api/games/${state.activeGameId}/analysis-job`);
        updateAnalysisBanner(job);
        if (job.status === "completed") {
          stopJobPolling();
          if (state.wasPipelineActive) {
            await pollPipelineStatusOnce();
          } else {
            showToast(job.message || "Gemini pre-tagging complete!");
            await loadGames(state.activeGameId);
            await loadHealthAndAutomation();
          }
        } else if (job.status === "failed") {
          stopJobPolling();
          if (state.wasPipelineActive) {
            await pollPipelineStatusOnce();
          } else {
            showToast(job.error || "Gemini analysis failed", true);
          }
        } else if (job.status === "cancelled" || (job.status === "idle" && !job.pipeline?.active)) {
          stopJobPolling();
        }
      } catch (_) {
      } finally {
        state.jobPollInFlight = false;
      }
    }, 2000);
  }

  // ==================== EVENT LISTENERS ====================

  function bindEvents() {
    // Tabs
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });

    $("gameSelect").addEventListener("change", (e) => selectGame(Number(e.target.value)));
    $("btnDeleteGameTop").addEventListener("click", deleteActiveGame);
    $("btnDeleteGameStorage").addEventListener("click", deleteActiveGame);

    // Quick CSV button in top bar
    $("btnQuickExportPlays").addEventListener("click", () => {
      if (state.activeGameId) window.location.href = `/api/games/${state.activeGameId}/export/plays.csv`;
    });

    // Shortcuts modal
    $("btnShortcuts").addEventListener("click", () => $("shortcutsModal").classList.remove("hidden"));
    $("btnCloseShortcuts").addEventListener("click", () => $("shortcutsModal").classList.add("hidden"));
    $("shortcutsModal").addEventListener("click", (e) => {
      if (e.target === $("shortcutsModal")) $("shortcutsModal").classList.add("hidden");
    });

    // Transport buttons
    $("btnPlayPause").addEventListener("click", togglePlayPause);
    $("btnReplayClip").addEventListener("click", replayCurrentPlay);
    $("btnPrevPlay").addEventListener("click", () => goRelativePlay(-1));
    $("btnNextPlay").addEventListener("click", () => goRelativePlay(1));
    $("btnFooterPrev").addEventListener("click", () => goRelativePlay(-1));
    $("btnFooterNext").addEventListener("click", () => goRelativePlay(1));
    $("btnConfirmNext").addEventListener("click", confirmAndNext);

    // Speed buttons
    document.querySelectorAll(".speed-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.playbackRate = Number(btn.dataset.speed);
        video.playbackRate = state.playbackRate;
        document.querySelectorAll(".speed-btn").forEach((b) => b.classList.toggle("active", b === btn));
      });
    });

    // Loop / Auto-Advance toggles
    $("btnToggleLoop").addEventListener("click", () => {
      state.loopClip = !state.loopClip;
      if (state.loopClip) state.autoAdvance = false;
      $("btnToggleLoop").classList.toggle("active", state.loopClip);
      $("btnToggleAutoAdvance").classList.toggle("active", state.autoAdvance);
    });

    $("btnToggleAutoAdvance").addEventListener("click", () => {
      state.autoAdvance = !state.autoAdvance;
      if (state.autoAdvance) state.loopClip = false;
      $("btnToggleAutoAdvance").classList.toggle("active", state.autoAdvance);
      $("btnToggleLoop").classList.toggle("active", state.loopClip);
    });

    // Trim buttons
    document.querySelectorAll("[data-trim]").forEach((btn) => {
      btn.addEventListener("click", () => trimCurrentPlay(btn.dataset.trim, Number(btn.dataset.delta)));
    });
    $("btnSetStartNow").addEventListener("click", () => {
      const play = getSelectedPlay();
      if (!play || state.playingIndividualClip) return;
      const t = Number(video.currentTime.toFixed(1));
      patchActivePlay({ start_sec: t, end_sec: Math.max(t + 1.0, play.end_sec) });
    });
    $("btnSetEndNow").addEventListener("click", () => {
      const play = getSelectedPlay();
      if (!play || state.playingIndividualClip) return;
      const t = Number(video.currentTime.toFixed(1));
      if (t <= play.start_sec + 0.4) {
        showToast("Whistle end must be after snap start", true);
        return;
      }
      patchActivePlay({ end_sec: t });
    });

    $("btnAddPlay").addEventListener("click", addNewPlayAtCurrentTime);
    $("btnAddPlayQueue").addEventListener("click", addNewPlayAtCurrentTime);
    $("btnDeletePlay").addEventListener("click", deleteCurrentPlay);
    if ($("btnMergeNextPlay")) $("btnMergeNextPlay").addEventListener("click", mergeCurrentPlayWithNext);
    $("btnAnalyzeFromQueue").addEventListener("click", startGeminiAnalysis);

    // Needs Review filter toggle (desktop + mobile)
    const toggleNeedsReview = () => {
      state.needsReviewOnly = !state.needsReviewOnly;
      state.activePlaylist = null;
      const vis = getVisiblePlays();
      if (vis.length && !vis.some((p) => p.id === state.selectedPlayId)) {
        selectPlay(vis[0].id, false);
      } else {
        renderPlayQueue();
        renderTagger();
      }
    };
    if ($("btnNeedsReviewFilter")) $("btnNeedsReviewFilter").addEventListener("click", toggleNeedsReview);
    if ($("btnNeedsReviewFilterMobile")) $("btnNeedsReviewFilterMobile").addEventListener("click", toggleNeedsReview);

    const deleteAllDeadBallClips = async () => {
      if (!state.activeGameId) return;
      const targets = state.plays.filter(
        (p) =>
          p.status !== "confirmed" &&
          (p.stage2_status === "dead_ball" || (p.notes || "").toUpperCase().includes("DEAD BALL"))
      );
      if (!targets.length) return;
      const longCount = targets.filter((p) => (Number(p.end_sec) || 0) - (Number(p.start_sec) || 0) >= 18).length;
      const longWarn = longCount
        ? `\n\nWarning: ${longCount} of these are long clips (≥18s) that could hide a late snap — consider checking them before deleting.`
        : "";
      const ok = await confirmDialog({
        title: "Delete All DEAD BALL Clips?",
        message: `Remove ${targets.length} non-confirmed clip(s) tagged DEAD BALL from this game and delete their sliced clip files? Confirmed plays are kept.${longWarn}`,
        confirmLabel: `Delete ${targets.length} DEAD BALL Clip(s)`,
        danger: true,
      });
      if (!ok) return;
      try {
        const res = await api(`/api/games/${state.activeGameId}/plays/dead-ball`, { method: "DELETE" });
        state.plays = res.plays || [];
        const vis = getVisiblePlays();
        if (vis.length) {
          if (!vis.some((p) => p.id === state.selectedPlayId)) {
            selectPlay(vis[0].id, false);
          } else {
            renderPlayQueue();
            renderTagger();
          }
        } else {
          state.selectedPlayId = null;
          renderPlayQueue();
          renderTagger();
        }
        showToast(`Deleted ${res.deleted_count} DEAD BALL clip(s)`);
        loadStats().catch(() => {});
      } catch (err) {
        showToast(err.message, true);
      }
    };
    if ($("btnDeleteAllDeadBall")) $("btnDeleteAllDeadBall").addEventListener("click", deleteAllDeadBallClips);
    if ($("btnDeleteAllDeadBallMobile")) $("btnDeleteAllDeadBallMobile").addEventListener("click", deleteAllDeadBallClips);

    // Queue filters & Cut-Up Playlists
    const onQueueFilterChange = () => {
      state.activePlaylist = null;
      state.queueFilters.down = $("qfDown") ? $("qfDown").value : "";
      state.queueFilters.play_type = $("qfType") ? $("qfType").value : "";
      state.queueFilters.field_zone = $("qfZone") ? $("qfZone").value : "";
      state.queueFilters.min_yards = $("qfMinYards") ? $("qfMinYards").value.trim() : "";
      const vis = getVisiblePlays();
      if (vis.length && !vis.some((p) => p.id === state.selectedPlayId)) {
        selectPlay(vis[0].id, false);
      } else {
        renderPlayQueue();
      }
    };
    ["qfDown", "qfType", "qfZone"].forEach((id) => {
      if ($(id)) $(id).addEventListener("change", onQueueFilterChange);
    });
    if ($("qfMinYards")) $("qfMinYards").addEventListener("input", onQueueFilterChange);
    if ($("btnSavePlaylist")) $("btnSavePlaylist").addEventListener("click", saveCurrentPlaylist);
    if ($("btnPlayPlaylist")) $("btnPlayPlaylist").addEventListener("click", playSelectedPlaylist);
    if ($("btnExitPlaylist")) $("btnExitPlaylist").addEventListener("click", exitActivePlaylist);
    if ($("btnDeletePlaylist")) $("btnDeletePlaylist").addEventListener("click", deleteSelectedPlaylist);
    if ($("selPlaylist")) {
      $("selPlaylist").addEventListener("change", (e) => {
        if ($("btnDeletePlaylist")) $("btnDeletePlaylist").classList.toggle("hidden", !e.target.value);
      });
    }

    $("btnDownloadClip").addEventListener("click", () => {
      const play = getSelectedPlay();
      if (!play) return;
      window.location.href = `/api/plays/${play.id}/clip?download=true`;
      showToast(`Slicing Play #${play.play_number} clip with ffmpeg...`);
    });

    // Queue table & mobile play strip clicks
    $("playQueueBody").addEventListener("click", (e) => {
      const gapEl = e.target.closest("[data-gap-seek-btn], tr[data-gap-seek]");
      if (gapEl) {
        const seekSec = Number(gapEl.dataset.gapSeekBtn ?? gapEl.dataset.gapSeek ?? 0);
        jumpToGap(seekSec);
        return;
      }
      const tr = e.target.closest("tr[data-play-id]");
      if (tr) selectPlay(Number(tr.dataset.playId), true);
    });
    $("mobilePlayStrip").addEventListener("click", (e) => {
      const gapBtn = e.target.closest("[data-gap-seek-btn]");
      if (gapBtn) {
        const seekSec = Number(gapBtn.dataset.gapSeekBtn ?? 0);
        jumpToGap(seekSec);
        return;
      }
      const btn = e.target.closest("button[data-play-id]");
      if (btn) selectPlay(Number(btn.dataset.playId), true);
    });

    // One-tap tagger pills
    document.querySelectorAll(".tagger-body .pill-group[data-field]").forEach((grp) => {
      grp.addEventListener("click", (e) => {
        const btn = e.target.closest(".pill");
        if (!btn) return;
        const field = grp.dataset.field;
        let val = btn.dataset.val;
        if (field === "down") val = val === "" ? null : Number(val);
        // Allow toggling Field Zone pill off when tapped again
        if (field === "field_zone") {
          const play = getSelectedPlay();
          if (play && String(play.field_zone || "") === val) val = "";
        }
        patchActivePlay({ [field]: val });
      });
    });

    // Numeric steppers & inputs
    document.querySelectorAll("[data-step]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const play = getSelectedPlay();
        if (!play) return;
        const field = btn.dataset.step;
        const delta = Number(btn.dataset.delta);
        const cur = Number(play[field] ?? 0);
        const next = field === "distance" ? Math.max(0, cur + delta) : cur + delta;
        patchActivePlay({ [field]: next });
      });
    });

    document.querySelectorAll("[data-set-distance]").forEach((btn) => {
      btn.addEventListener("click", () => patchActivePlay({ distance: Number(btn.dataset.setDistance) }));
    });

    $("inpDistance").addEventListener("change", (e) => {
      const v = e.target.value === "" ? null : Number(e.target.value);
      patchActivePlay({ distance: v });
    });

    $("inpYards").addEventListener("change", (e) => {
      patchActivePlay({ yards_gained: Number(e.target.value || 0) });
    });

    $("inpJersey").addEventListener("change", (e) => {
      patchActivePlay({ jersey_number: e.target.value.replace("#", "").trim() });
    });

    if ($("selFormation")) {
      $("selFormation").addEventListener("change", (e) => {
        const v = e.target.value.trim();
        if (v) patchActivePlay({ formation: v });
      });
    }

    $("inpFormation").addEventListener("change", (e) => {
      const v = e.target.value.trim();
      if (v) patchActivePlay({ formation: v });
    });

    if ($("selConcept")) {
      $("selConcept").addEventListener("change", (e) => {
        patchActivePlay({ concept: e.target.value.trim() });
      });
    }

    if ($("inpConcept")) {
      $("inpConcept").addEventListener("change", (e) => {
        patchActivePlay({ concept: e.target.value.trim() });
      });
    }

    $("inpNotes").addEventListener("input", (e) => {
      clearTimeout(state.noteSaveTimer);
      const val = e.target.value;
      state.noteSaveTimer = setTimeout(() => patchActivePlay({ notes: val }), 450);
    });

    $("quickJerseyChips").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-quick-jersey]");
      if (btn) patchActivePlay({ jersey_number: btn.dataset.quickJersey });
    });

    // Stats scope, filters & exports
    if ($("statsScopeFilter")) {
      $("statsScopeFilter").addEventListener("click", (e) => {
        const btn = e.target.closest("[data-scope]");
        if (!btn) return;
        state.statsFilters.scope = btn.dataset.scope;
        $("statsScopeFilter")
          .querySelectorAll(".pill")
          .forEach((p) => p.classList.toggle("active", p === btn));
        loadStats();
      });
    }

    if ($("selStatsOpponent")) {
      $("selStatsOpponent").addEventListener("change", (e) => {
        state.statsFilters.opponent = e.target.value;
        loadStats();
      });
    }

    $("statsPhaseFilter").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-phase]");
      if (!btn) return;
      state.statsFilters.phase = btn.dataset.phase;
      $("statsPhaseFilter")
        .querySelectorAll(".pill")
        .forEach((p) => p.classList.toggle("active", p === btn));
      loadStats();
    });

    if ($("statsFormSourceFilter")) {
      $("statsFormSourceFilter").addEventListener("click", (e) => {
        const btn = e.target.closest("[data-fsrc]");
        if (!btn) return;
        state.statsFilters.formationSource = btn.dataset.fsrc;
        $("statsFormSourceFilter")
          .querySelectorAll(".pill")
          .forEach((p) => p.classList.toggle("active", p === btn));
        loadStats();
      });
    }

    $("chkConfirmedOnly").addEventListener("change", (e) => {
      state.statsFilters.confirmedOnly = e.target.checked;
      loadStats();
    });

    $("chkConfirmedPlayersOnly").addEventListener("change", (e) => {
      state.statsFilters.confirmedPlayersOnly = e.target.checked;
      loadStats();
    });

    $("inpJerseyFilter").addEventListener("input", (e) => {
      state.statsFilters.jersey = e.target.value.replace("#", "").trim();
      loadStats();
    });

    $("jerseyFilterChips").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-filter-jersey]");
      if (!btn) return;
      state.statsFilters.jersey = btn.dataset.filterJersey;
      $("inpJerseyFilter").value = state.statsFilters.jersey;
      loadStats();
    });

    function buildStatsExportQuery(includePlayerFilters = false) {
      const f = state.statsFilters || {};
      const scope = f.scope || "game";
      const qs = new URLSearchParams({
        scope,
        phase: f.phase || "All",
        formation_source: f.formationSource || "All",
        confirmed_only: String(Boolean(f.confirmedOnly)),
      });
      if (scope === "game" && state.activeGameId) qs.set("game_id", String(state.activeGameId));
      if (scope === "opponent" && f.opponent) qs.set("opponent", f.opponent);
      if (includePlayerFilters) {
        qs.set("confirmed_players_only", String(f.confirmedPlayersOnly !== false));
        if (f.jersey) qs.set("jersey", f.jersey);
      }
      return qs;
    }

    $("btnExportPlaysCsv").addEventListener("click", () => {
      const scope = state.statsFilters.scope || "game";
      if (scope === "game" && !state.activeGameId) return;
      window.location.href = `/api/export/plays.csv?${buildStatsExportQuery(false)}`;
    });

    if ($("btnExportPlaysJson")) {
      $("btnExportPlaysJson").addEventListener("click", () => {
        const scope = state.statsFilters.scope || "game";
        if (scope === "game" && !state.activeGameId) return;
        window.location.href = `/api/export/plays.json?${buildStatsExportQuery(false)}`;
      });
    }

    $("btnExportStatsCsv").addEventListener("click", () => {
      const scope = state.statsFilters.scope || "game";
      if (scope === "game" && !state.activeGameId) return;
      window.location.href = `/api/stats/export.csv?${buildStatsExportQuery(true)}`;
    });

    // Import subtabs
    document.querySelectorAll("[data-import-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.importMode;
        document.querySelectorAll("[data-import-mode]").forEach((b) => b.classList.toggle("active", b === btn));
        $("formUploadGame").classList.toggle("hidden", mode !== "upload");
        $("formLocalGame").classList.toggle("hidden", mode !== "local");
      });
    });

    // Upload MP4 Form
    $("formUploadGame").addEventListener("submit", async (e) => {
      e.preventDefault();
      const fd = new FormData();
      fd.append("title", $("upTitle").value.trim());
      fd.append("opponent", $("upOpponent").value.trim());
      fd.append("game_date", $("upDate").value);
      fd.append("file", $("upFile").files[0]);
      $("btnUploadSubmit").disabled = true;
      $("btnUploadSubmit").textContent = "Uploading...";
      try {
        const game = await api("/api/games/upload", { method: "POST", body: fd });
        showToast(`Imported "${game.title}"`);
        e.target.reset();
        await loadGames(game.id);
        await loadHealthAndAutomation();
        switchView("review");
      } catch (err) {
        showToast(err.message, true);
      } finally {
        $("btnUploadSubmit").disabled = false;
        $("btnUploadSubmit").textContent = "Import & Open Film";
      }
    });

    // Local Path Form
    $("formLocalGame").addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        const game = await api("/api/games/local", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            title: $("locTitle").value.trim(),
            opponent: $("locOpponent").value.trim(),
            game_date: $("locDate").value,
            video_path: $("locPath").value.trim(),
          }),
        });
        showToast(`Linked local film "${game.title}"`);
        e.target.reset();
        await loadGames(game.id);
        await loadHealthAndAutomation();
        switchView("review");
      } catch (err) {
        showToast(err.message, true);
      }
    });

    // Gemini & Storage buttons
    $("btnRunGemini").addEventListener("click", startGeminiAnalysis);
    document.querySelectorAll(".btn-review-stage").forEach((b) => {
      b.addEventListener("click", () => runReviewStage(Number(b.dataset.stage), null, b.dataset.escalateOnly === "1"));
    });
    if ($("btnResumeStage2")) {
      $("btnResumeStage2").addEventListener("click", resumeStage2Analysis);
    }
    if ($("btnClearAllPlays")) {
      $("btnClearAllPlays").addEventListener("click", clearAllPlaysForActiveGame);
    }
    if ($("selProxySegDuration")) {
      $("selProxySegDuration").addEventListener("change", (e) => {
        e.target.dataset.userEdited = "1";
      });
    }
    if ($("selStagedTagMode")) {
      $("selStagedTagMode").addEventListener("change", async (e) => {
        e.target.dataset.userEdited = "1";
        try {
          state.health = await api("/api/settings", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ staged_tag_mode: e.target.value }),
          });
          renderAutomationPanel();
          showToast(`Pass 3 tag mode saved: ${e.target.value}`);
        } catch (err) {
          showToast(err.message, true);
        }
      });
    }
    if ($("selMaxTrialSeconds")) {
      $("selMaxTrialSeconds").addEventListener("change", async (e) => {
        e.target.dataset.userEdited = "1";
        const val = Number(e.target.value || 0);
        try {
          state.health = await api("/api/settings", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ max_trial_seconds: val }),
          });
          renderAutomationPanel();
          showToast(val > 0 ? `Stage 1 trial cap saved: first ${val}s` : "Stage 1 trial cap disabled (full game)");
        } catch (err) {
          showToast(err.message, true);
        }
      });
    }

    if ($("btnSaveGamePreflight")) {
      $("btnSaveGamePreflight").addEventListener("click", async () => {
        if (!state.activeGameId) return;
        try {
          const updated = await api(`/api/games/${state.activeGameId}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              home_away: $("selGameHomeAway") ? $("selGameHomeAway").value : "Home",
              opponent_jersey_color: $("inpGameOppJersey") ? $("inpGameOppJersey").value.trim() : "",
            }),
          });
          state.activeGame = updated;
          const idx = state.games.findIndex((g) => g.id === updated.id);
          if (idx >= 0) state.games[idx] = updated;
          await loadPreflight();
          showToast("Saved game Home/Away & opponent jersey colour");
        } catch (err) {
          showToast(err.message, true);
        }
      });
    }

    if ($("btnBackupDb")) {
      $("btnBackupDb").addEventListener("click", () => {
        window.location.href = "/api/backup/db";
        showToast("Downloading timestamped SQLite backup (filmroom.db)...");
      });
    }

    if ($("btnImportExportCsv")) {
      $("btnImportExportCsv").addEventListener("click", () => {
        if (state.activeGameId) window.location.href = `/api/games/${state.activeGameId}/export/plays.csv`;
      });
    }

    if ($("btnImportExportJson")) {
      $("btnImportExportJson").addEventListener("click", () => {
        if (state.activeGameId) window.location.href = `/api/games/${state.activeGameId}/export/plays.json`;
      });
    }

    $("chkAutoDeleteRaw").addEventListener("change", async (e) => {
      try {
        state.health = await api("/api/settings", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ auto_delete_raw_after_slice: e.target.checked }),
        });
        renderAutomationPanel();
        showToast("Storage preference saved");
      } catch (err) {
        showToast(err.message, true);
      }
    });

    $("btnSliceAllClips").addEventListener("click", async () => {
      if (!state.activeGameId) return;
      $("btnSliceAllClips").disabled = true;
      startPipelinePolling();
      try {
        const res = await api(`/api/games/${state.activeGameId}/slice-all`, { method: "POST" });
        showToast(
          res.raw_deleted
            ? `Sliced ${res.sliced_count} clips & freed ${fmtBytes(res.bytes_freed)}!`
            : `Sliced ${res.sliced_count} play clips via ffmpeg`
        );
        await loadGames(state.activeGameId);
        await loadHealthAndAutomation();
      } catch (err) {
        showToast(err.message, true);
      } finally {
        $("btnSliceAllClips").disabled = false;
        await pollPipelineStatusOnce();
      }
    });

    $("btnSliceAndDeleteRaw").addEventListener("click", async () => {
      if (!state.activeGameId) return;
      const ok = await confirmDialog({
        title: "Slice Clips & Delete Raw MP4?",
        message: "Slice all play clips via ffmpeg and then permanently delete the raw full-game MP4 from data/videos/?",
        confirmLabel: "Slice & Delete Raw",
      });
      if (!ok) return;
      startPipelinePolling();
      try {
        const res = await api(`/api/games/${state.activeGameId}/raw-video?slice_clips_first=true`, {
          method: "DELETE",
        });
        showToast(`Sliced ${res.sliced_count} clips and freed ${fmtBytes(res.bytes_freed)}!`);
        await loadGames(state.activeGameId);
        await loadHealthAndAutomation();
      } catch (err) {
        showToast(err.message, true);
      } finally {
        await pollPipelineStatusOnce();
      }
    });

    $("btnDeleteRawOnly").addEventListener("click", async () => {
      if (!state.activeGameId) return;
      const ok = await confirmDialog({
        title: "Delete Raw Full-Game MP4?",
        message: "Delete the raw full-game MP4 from data/videos/? Tagged plays, stats, and any sliced clips are kept.",
        confirmLabel: "Delete Raw MP4",
      });
      if (!ok) return;
      try {
        const res = await api(`/api/games/${state.activeGameId}/raw-video?slice_clips_first=false`, {
          method: "DELETE",
        });
        showToast(`Deleted raw MP4 and freed ${fmtBytes(res.bytes_freed)}`);
        await loadGames(state.activeGameId);
        await loadHealthAndAutomation();
      } catch (err) {
        showToast(err.message, true);
      }
    });

    // Veo .env Credentials & Auto Sign-In controls
    $("btnSaveVeoCreds").addEventListener("click", async () => {
      const email = $("inpVeoEmail").value.trim();
      const password = $("inpVeoPassword").value;
      if (!email || !password) {
        showToast("Enter both Veo email and password to save to .env", true);
        return;
      }
      try {
        await api("/api/veo/credentials", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ email, password }),
        });
        $("inpVeoPassword").value = "";
        await loadHealthAndAutomation();
        showToast("Saved Veo credentials locally to .env");
      } catch (err) {
        showToast(err.message, true);
      }
    });

    $("btnClearVeoCreds").addEventListener("click", async () => {
      const ok = await confirmDialog({
        title: "Clear Veo .env Login?",
        message: "Remove VEO_EMAIL and VEO_PASSWORD from local .env?",
        confirmLabel: "Clear Login",
      });
      if (!ok) return;
      try {
        await api("/api/veo/credentials", { method: "DELETE" });
        $("inpVeoEmail").value = "";
        $("inpVeoPassword").value = "";
        $("veoLoginOutput").textContent = "";
        await loadHealthAndAutomation();
        showToast("Cleared Veo credentials from .env");
      } catch (err) {
        showToast(err.message, true);
      }
    });

    $("btnVeoAutoLogin").addEventListener("click", async () => {
      const email = $("inpVeoEmail").value.trim() || null;
      const password = $("inpVeoPassword").value || null;
      $("btnVeoAutoLogin").disabled = true;
      $("veoLoginOutput").textContent = "Signing into app.veo.co via Playwright...";
      try {
        const res = await api("/api/veo/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ email, password, save_to_env: true }),
        });
        $("inpVeoPassword").value = "";
        $("veoLoginOutput").textContent = `Signed in! Saved ${res.cookies?.cookie_count || 0} cookies to veo_cookies.json.`;
        await loadHealthAndAutomation();
        showToast("Signed into Veo and saved veo_cookies.json");
      } catch (err) {
        $("veoLoginOutput").textContent = err.message;
        showToast(err.message, true);
      } finally {
        $("btnVeoAutoLogin").disabled = false;
      }
    });

    // Veo Cookies & Sync controls
    $("btnSaveVeoUrl").addEventListener("click", async () => {
      try {
        state.health = await api("/api/settings", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ veo_club_url: $("inpVeoClubUrl").value.trim() }),
        });
        renderAutomationPanel();
        showToast("Saved Veo club URL");
      } catch (err) {
        showToast(err.message, true);
      }
    });

    $("btnSaveCookiesPaste").addEventListener("click", async () => {
      const raw = $("txtVeoCookies").value.trim();
      if (!raw) {
        showToast("Paste veo_cookies.json content first", true);
        return;
      }
      try {
        const status = await api("/api/veo/cookies", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ cookies_json: raw }),
        });
        $("txtVeoCookies").value = "";
        await loadHealthAndAutomation();
        showToast(`Saved ${status.cookie_count} Veo cookies securely`);
      } catch (err) {
        showToast(err.message, true);
      }
    });

    $("btnUploadCookies").addEventListener("click", async () => {
      const f = $("inpVeoCookieFile").files[0];
      if (!f) {
        showToast("Select a veo_cookies.json file first", true);
        return;
      }
      const fd = new FormData();
      fd.append("file", f);
      try {
        const status = await api("/api/veo/cookies/upload", { method: "POST", body: fd });
        $("inpVeoCookieFile").value = "";
        await loadHealthAndAutomation();
        showToast(`Uploaded ${status.cookie_count} Veo cookies`);
      } catch (err) {
        showToast(err.message, true);
      }
    });

    $("btnDeleteCookies").addEventListener("click", async () => {
      const ok = await confirmDialog({
        title: "Remove Saved Cookies?",
        message: "Remove saved veo_cookies.json from disk?",
        confirmLabel: "Remove Cookies",
      });
      if (!ok) return;
      try {
        await api("/api/veo/cookies", { method: "DELETE" });
        await loadHealthAndAutomation();
        showToast("Removed Veo cookies");
      } catch (err) {
        showToast(err.message, true);
      }
    });

    // Veo Import Mode toggle (Selective vs Automatic Sync)
    document.querySelectorAll("[data-veo-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.veoMode;
        document.querySelectorAll("[data-veo-mode]").forEach((b) => b.classList.toggle("active", b === btn));
        $("veoPaneSelective").classList.toggle("hidden", mode !== "selective");
        $("veoPaneAuto").classList.toggle("hidden", mode !== "auto");
      });
    });

    // Post-import analysis option (Queue Gemini Analysis vs Import Video Only)
    $("veoPostImportMode").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-run-analysis]");
      if (!btn) return;
      state.veoRunAnalysisOnImport = btn.dataset.runAnalysis === "true";
      $("veoPostImportMode")
        .querySelectorAll(".pill")
        .forEach((p) => p.classList.toggle("active", p === btn));
    });

    $("btnListVeoRecordings").addEventListener("click", fetchVeoRecordings);

    $("btnVeoSelectNew").addEventListener("click", () => {
      for (const r of state.veoRecordings) {
        if (!r.already_imported) state.veoSelectedIds.add(r.external_id);
      }
      renderVeoRecordings();
    });

    $("btnVeoClearSelection").addEventListener("click", () => {
      state.veoSelectedIds.clear();
      renderVeoRecordings();
    });

    $("veoRecordingsTableWrap").addEventListener("change", (e) => {
      const chk = e.target.closest("input[data-veo-select]");
      if (!chk) return;
      const id = chk.dataset.veoSelect;
      if (chk.checked) state.veoSelectedIds.add(id);
      else state.veoSelectedIds.delete(id);
      const selCount = state.veoSelectedIds.size;
      $("btnImportSelectedVeo").disabled = selCount === 0;
      $("btnImportSelectedVeo").textContent = `Download & Import Selected (${selCount})`;
    });

    $("btnImportSelectedVeo").addEventListener("click", importSelectedVeo);

    $("btnRunVeoSync").addEventListener("click", async () => {
      try {
        await api("/api/veo/sync", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            club_url: $("inpVeoClubUrl").value.trim() || null,
            skip_analyze: $("chkAutoSyncSkipAnalyze").checked,
          }),
        });
        $("veoAutoSyncOutput").textContent = "Automatic Veo sync started in background...";
        showToast("Started automatic Veo sync");
        state.wasPipelineActive = true;
        await pollPipelineStatusOnce();
        startVeoSyncPolling();
      } catch (err) {
        $("veoAutoSyncOutput").textContent = err.message;
        showToast(err.message, true);
      }
    });

    // Team Profile, Roster & Playbook forms
    $("formTeamProfile").addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        state.teamBundle = await api("/api/team-profile", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            team_name: $("tpTeamName").value.trim(),
            home_jersey_color: $("tpHomeColor").value.trim(),
            away_jersey_color: $("tpAwayColor").value.trim(),
            helmet_pants_notes: $("tpHelmetNotes").value.trim(),
            custom_formations: $("tpCustomFormations").value.trim(),
            playbook_text: $("tpPlaybookText").value.trim(),
          }),
        });
        renderTeamProfile();
        syncCustomFormationPills();
        renderTagger();
        loadPreflight();
        showToast("Team profile & playbook saved (auto-used by Gemini)");
      } catch (err) {
        showToast(err.message, true);
      }
    });

    $("formUploadPlaybookFile").addEventListener("submit", async (e) => {
      e.preventDefault();
      const f = $("pbFileInput").files[0];
      if (!f) {
        showToast("Choose a PDF or diagram image first", true);
        return;
      }
      const fd = new FormData();
      fd.append("file", f);
      fd.append("label", $("pbFileLabel").value.trim());
      $("btnUploadPlaybookFile").disabled = true;
      try {
        const res = await api("/api/team-profile/playbook-files", { method: "POST", body: fd });
        state.teamBundle = res;
        e.target.reset();
        renderTeamProfile();
        syncCustomFormationPills();
        renderTagger();
        loadPreflight();
        const extCnt = res.extracted_count || 0;
        showToast(
          extCnt > 0
            ? `Uploaded playbook file & extracted ${extCnt} formation/concept/front item(s)`
            : "Uploaded playbook file for Gemini context"
        );
      } catch (err) {
        showToast(err.message, true);
      } finally {
        $("btnUploadPlaybookFile").disabled = false;
      }
    });

    $("playbookFileList").addEventListener("click", async (e) => {
      const btn = e.target.closest("[data-del-playbook-file]");
      if (!btn) return;
      const ok = await confirmDialog({
        title: "Remove Playbook File?",
        message: "Remove this uploaded playbook file from disk and Gemini context?",
        confirmLabel: "Remove File",
      });
      if (!ok) return;
      try {
        state.teamBundle = await api(`/api/team-profile/playbook-files/${btn.dataset.delPlaybookFile}`, {
          method: "DELETE",
        });
        renderTeamProfile();
        loadPreflight();
        showToast("Playbook file removed");
      } catch (err) {
        showToast(err.message, true);
      }
    });

    // Playbook Library (Formations, Concepts & Defensive Fronts)
    if ($("pbLibCatFilter")) {
      $("pbLibCatFilter").addEventListener("click", (e) => {
        const btn = e.target.closest("[data-pb-cat]");
        if (!btn) return;
        state.pbCatFilter = btn.dataset.pbCat;
        $("pbLibCatFilter")
          .querySelectorAll(".pill")
          .forEach((p) => p.classList.toggle("active", p === btn));
        renderPlaybookItemsLibrary();
      });
    }

    if ($("formAddPlaybookItem")) {
      $("formAddPlaybookItem").addEventListener("submit", async (e) => {
        e.preventDefault();
        const name = $("pbItemName").value.trim();
        if (!name) return;
        try {
          state.teamBundle = await api("/api/team-profile/playbook-items", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              category: $("pbItemCat").value,
              name,
              phase: $("pbItemPhase").value,
              aliases: $("pbItemAliases").value.trim(),
              alignment_description: $("pbItemDesc").value.trim(),
            }),
          });
          $("pbItemName").value = "";
          $("pbItemAliases").value = "";
          $("pbItemDesc").value = "";
          renderTeamProfile();
          syncCustomFormationPills();
          renderTagger();
          loadPreflight();
          showToast(`Added "${name}" to Team Playbook`);
        } catch (err) {
          showToast(err.message, true);
        }
      });
    }

    if ($("btnReextractPlaybook")) {
      $("btnReextractPlaybook").addEventListener("click", async () => {
        const btn = $("btnReextractPlaybook");
        btn.disabled = true;
        btn.textContent = "Extracting...";
        try {
          const res = await api("/api/team-profile/playbook-items/extract", { method: "POST" });
          state.teamBundle = res;
          renderTeamProfile();
          syncCustomFormationPills();
          renderTagger();
          loadPreflight();
          showToast(`Extracted ${res.extracted_count || 0} item(s) from playbook (${res.extraction_method || "text"})`);
        } catch (err) {
          showToast(err.message, true);
        } finally {
          btn.disabled = false;
          btn.textContent = "Re-extract from Playbook";
        }
      });
    }

    if ($("playbookItemsList")) {
      $("playbookItemsList").addEventListener("click", async (e) => {
        const editBtn = e.target.closest("[data-pb-edit]");
        if (editBtn) {
          state.editingPbItemId = Number(editBtn.dataset.pbEdit);
          state.mergingPbItemId = null;
          renderPlaybookItemsLibrary();
          return;
        }
        if (e.target.closest("[data-pb-cancel]")) {
          state.editingPbItemId = null;
          renderPlaybookItemsLibrary();
          return;
        }
        const saveBtn = e.target.closest("[data-pb-save]");
        if (saveBtn) {
          const id = Number(saveBtn.dataset.pbSave);
          const row = saveBtn.closest(".pb-item-row");
          const payload = {
            category: row.querySelector("[data-edit-cat]").value,
            name: row.querySelector("[data-edit-name]").value.trim(),
            phase: row.querySelector("[data-edit-phase]").value,
            aliases: row.querySelector("[data-edit-aliases]").value.trim(),
            alignment_description: row.querySelector("[data-edit-desc]").value.trim(),
          };
          if (!payload.name) {
            showToast("Name cannot be blank", true);
            return;
          }
          try {
            state.teamBundle = await api(`/api/team-profile/playbook-items/${id}`, {
              method: "PUT",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(payload),
            });
            state.editingPbItemId = null;
            renderTeamProfile();
            syncCustomFormationPills();
            if (state.activeGameId) {
              state.plays = await api(`/api/games/${state.activeGameId}/plays`);
              renderPlayQueue();
              renderTagger();
            }
            showToast(`Updated "${payload.name}"`);
          } catch (err) {
            showToast(err.message, true);
          }
          return;
        }
        const mergeBtn = e.target.closest("[data-pb-merge]");
        if (mergeBtn) {
          const id = Number(mergeBtn.dataset.pbMerge);
          state.mergingPbItemId = state.mergingPbItemId === id ? null : id;
          state.editingPbItemId = null;
          renderPlaybookItemsLibrary();
          return;
        }
        if (e.target.closest("[data-pb-merge-cancel]")) {
          state.mergingPbItemId = null;
          renderPlaybookItemsLibrary();
          return;
        }
        const mergeConfirm = e.target.closest("[data-pb-merge-confirm]");
        if (mergeConfirm) {
          const sourceId = Number(mergeConfirm.dataset.pbMergeConfirm);
          const row = mergeConfirm.closest(".pb-item-row");
          const sel = row.querySelector(`[data-merge-target="${sourceId}"]`);
          const targetId = sel ? Number(sel.value) : 0;
          if (!targetId) return;
          try {
            const res = await api("/api/team-profile/playbook-items/merge", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ source_id: sourceId, target_id: targetId }),
            });
            state.teamBundle = res;
            state.mergingPbItemId = null;
            renderTeamProfile();
            syncCustomFormationPills();
            if (state.activeGameId) {
              state.plays = await api(`/api/games/${state.activeGameId}/plays`);
              renderPlayQueue();
              renderTagger();
            }
            loadPreflight();
            showToast(`Merged into "${res.target?.name || "target"}" (${res.rewritten_plays || 0} plays updated)`);
          } catch (err) {
            showToast(err.message, true);
          }
          return;
        }
        const delBtn = e.target.closest("[data-pb-delete]");
        if (delBtn) {
          const id = Number(delBtn.dataset.pbDelete);
          try {
            state.teamBundle = await api(`/api/team-profile/playbook-items/${id}`, { method: "DELETE" });
            renderTeamProfile();
            syncCustomFormationPills();
            renderTagger();
            loadPreflight();
            showToast("Playbook item deleted");
          } catch (err) {
            showToast(err.message, true);
          }
        }
      });
    }

    // Confirmation modal bindings
    $("btnConfirmOk").addEventListener("click", () => resolveConfirmModal(true));
    $("btnConfirmCancel").addEventListener("click", () => resolveConfirmModal(false));
    $("btnConfirmCancelX").addEventListener("click", () => resolveConfirmModal(false));
    $("confirmModal").addEventListener("click", (e) => {
      if (e.target === $("confirmModal")) resolveConfirmModal(false);
    });

    $("formAddRoster").addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        state.teamBundle = await api("/api/team-profile/roster", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            jersey_number: $("rosJersey").value.trim(),
            player_name: $("rosName").value.trim(),
            position: $("rosPos").value.trim(),
          }),
        });
        e.target.reset();
        renderTeamProfile();
        renderTagger();
        showToast("Roster player saved");
      } catch (err) {
        showToast(err.message, true);
      }
    });

    $("rosterTableBody").addEventListener("click", async (e) => {
      const btn = e.target.closest("[data-del-roster]");
      if (!btn) return;
      try {
        state.teamBundle = await api(`/api/team-profile/roster/${btn.dataset.delRoster}`, { method: "DELETE" });
        renderTeamProfile();
        renderTagger();
        showToast("Roster player removed");
      } catch (err) {
        showToast(err.message, true);
      }
    });

    $("btnBulkRosterImport").addEventListener("click", async () => {
      const lines = $("txtBulkRoster").value.trim();
      if (!lines) {
        showToast("Paste at least one roster line first", true);
        return;
      }
      try {
        const res = await api("/api/team-profile/roster/bulk", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ lines }),
        });
        state.teamBundle = res;
        $("txtBulkRoster").value = "";
        renderTeamProfile();
        renderTagger();
        showToast(`Imported ${res.added} roster player(s)`);
      } catch (err) {
        showToast(err.message, true);
      }
    });

    // Desktop Keyboard Shortcuts
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        if (_confirmResolver) {
          resolveConfirmModal(false);
          return;
        }
        $("shortcutsModal").classList.add("hidden");
        return;
      }
      if (_confirmResolver) return;
      if (state.activeView !== "review") return;

      const tag = (e.target.tagName || "").toLowerCase();
      if (tag === "input" || tag === "textarea" || tag === "select") return;

      if (e.key === "?") {
        e.preventDefault();
        $("shortcutsModal").classList.toggle("hidden");
      } else if (e.code === "Space") {
        e.preventDefault();
        togglePlayPause();
      } else if (e.key === "Enter") {
        e.preventDefault();
        confirmAndNext();
      } else if (e.key === "r" || e.key === "R") {
        e.preventDefault();
        replayCurrentPlay();
      } else if (e.key === "l" || e.key === "L") {
        e.preventDefault();
        $("btnToggleLoop").click();
      } else if (e.key === "j" || e.key === "J" || (e.key === "ArrowLeft" && !e.shiftKey)) {
        e.preventDefault();
        goRelativePlay(-1);
      } else if (e.key === "k" || e.key === "K" || (e.key === "ArrowRight" && !e.shiftKey)) {
        e.preventDefault();
        goRelativePlay(1);
      } else if (e.key === "ArrowLeft" && e.shiftKey) {
        e.preventDefault();
        video.currentTime = Math.max(0, video.currentTime - 1);
      } else if (e.key === "ArrowRight" && e.shiftKey) {
        e.preventDefault();
        video.currentTime = video.currentTime + 1;
      } else if (e.key === "[") {
        e.preventDefault();
        $("btnSetStartNow").click();
      } else if (e.key === "]") {
        e.preventDefault();
        $("btnSetEndNow").click();
      } else if (e.key === "n" || e.key === "N") {
        e.preventDefault();
        addNewPlayAtCurrentTime();
      } else if (["1", "2", "3", "4"].includes(e.key)) {
        e.preventDefault();
        patchActivePlay({ down: Number(e.key) });
      } else if (e.key === "q" || e.key === "Q") {
        e.preventDefault();
        patchActivePlay({ hash: "L" });
      } else if (e.key === "w" || e.key === "W") {
        e.preventDefault();
        patchActivePlay({ hash: "M" });
      } else if (e.key === "e" || e.key === "E") {
        e.preventDefault();
        patchActivePlay({ hash: "R" });
      }
    });

    // Redundant D&D & Penalty Effect controls
    $("ddRedundancyBox").addEventListener("click", async (e) => {
      const pickBtn = e.target.closest("[data-use-dd-source]");
      if (pickBtn) {
        const down = Number(pickBtn.dataset.ddDown);
        const distance = Number(pickBtn.dataset.ddDist);
        const src = pickBtn.dataset.useDdSource === "film" ? "Film" : "Calc";
        await patchActivePlay({ down, distance, dd_locked: 1 }, true);
        showToast(`Applied ${src} D&D: ${fmtDD(down, distance)} (locked)`);
        return;
      }
      const penBtn = e.target.closest("[data-penalty-effect]");
      if (penBtn) {
        const eff = penBtn.dataset.penaltyEffect;
        await patchActivePlay({ penalty_effect: eff }, true);
        showToast(`Penalty effect set: ${penBtn.textContent.trim()}`);
        return;
      }
      if (e.target.closest("[data-recalc-drive]")) {
        await recalculateDriveFromCurrentPlay();
        return;
      }
      if (e.target.closest("[data-unlock-dd]")) {
        await patchActivePlay({ dd_locked: 0 }, true);
        showToast("D&D unlocked for this play");
      }
    });

    // Sequence-Based Score & 2-Pt Conversion controls
    $("scoreSequenceBox").addEventListener("click", async (e) => {
      const twoPtBtn = e.target.closest("[data-two-pt-result]");
      if (twoPtBtn) {
        const res = twoPtBtn.dataset.twoPtResult;
        await patchActivePlay(
          { is_two_pt: 1, two_pt_result: res, down: null, distance: null, status: "confirmed" },
          true
        );
        showToast(`2-Pt Conversion marked: ${res}`);
        return;
      }
      if (e.target.closest("[data-two-pt-clear]")) {
        await patchActivePlay({ is_two_pt: 0, two_pt_result: "not_2pt", score_flag: "" }, true);
        showToast("Cleared 2-Pt flag for this play");
        return;
      }
      if (e.target.closest("[data-mark-td]")) {
        await patchActivePlay({ result: "TD" }, true);
        showToast("Play result updated to TD");
      }
    });

    // Retroactive Recalculate D&D & Score Flags buttons (Desktop + Mobile)
    $("btnRecalcGameDD").addEventListener("click", recalculateGameDDAndScoreFlags);
    $("btnRecalcGameDDMobile").addEventListener("click", recalculateGameDDAndScoreFlags);

    // Live Pipeline Tracker controls
    $("btnGlobalPipelineExpand").addEventListener("click", () => {
      state.pipelineExpanded = !state.pipelineExpanded;
      if (state.pipeline) renderPipelineTracker(state.pipeline);
    });
    $("btnGlobalPipelineCancel").addEventListener("click", cancelPipelineJob);
    $("btnCardPipelineCancel").addEventListener("click", cancelPipelineJob);
    $("btnGlobalPipelineDismiss").addEventListener("click", dismissPipelineStatus);
    $("btnCardPipelineDismiss").addEventListener("click", dismissPipelineStatus);
    $("btnGlobalPipelineRetry").addEventListener("click", retryPipelineJob);
    $("btnCardPipelineRetry").addEventListener("click", retryPipelineJob);

    // Refresh live job status immediately when a backgrounded mobile/desktop tab becomes visible
    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "visible") {
        pollPipelineStatusOnce();
        pollAnalysisJobOnce();
      }
    });
  }

  // ==================== INIT ====================

  async function init() {
    bindEvents();
    try {
      await Promise.all([loadHealthAndAutomation(), loadTeamProfile(), pollPipelineStatusOnce()]);
      await loadGames();
    } catch (err) {
      showToast(`Failed to initialize: ${err.message}`, true);
    }
  }

  init();
})();
