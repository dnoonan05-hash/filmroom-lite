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
    statsFilters: {
      phase: "All",
      confirmedOnly: false,
      confirmedPlayersOnly: true,
      jersey: "",
    },
    jobPollTimer: null,
    noteSaveTimer: null,
    veoRecordings: [],
    veoSelectedIds: new Set(),
    veoRunAnalysisOnImport: true,
    veoSyncPollTimer: null,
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

  function showToast(msg, isError = false) {
    const el = $("toast");
    el.textContent = msg;
    el.className = `toast show${isError ? " error" : ""}`;
    clearTimeout(el._t);
    el._t = setTimeout(() => {
      el.className = "toast";
    }, 3200);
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
    const res = await fetch(url, opts);
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const err = await res.json();
        detail = err.detail || detail;
      } catch (_) {}
      throw new Error(detail);
    }
    const ct = res.headers.get("content-type") || "";
    if (ct.includes("application/json")) return res.json();
    return res.text();
  }

  function getSelectedPlay() {
    return state.plays.find((p) => p.id === state.selectedPlayId) || null;
  }

  function getSelectedPlayIndex() {
    return state.plays.findIndex((p) => p.id === state.selectedPlayId);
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
      loadCachedVeoRecordings();
    } else if (viewName === "playbook") {
      loadTeamProfile();
    }
  }

  // ==================== DATA LOADING ====================

  async function loadHealthAndAutomation() {
    state.health = await api("/api/health");
    renderAutomationPanel();
  }

  async function loadTeamProfile() {
    state.teamBundle = await api("/api/team-profile");
    renderTeamProfile();
    syncCustomFormationPills();
    renderTagger();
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

  function syncCustomFormationPills() {
    const grp = document.querySelector('.tagger-body .pill-group[data-field="formation"]');
    if (!grp) return;
    const raw = state.teamBundle?.profile?.custom_formations || "";
    const customs = raw
      .replace(/\n/g, ",")
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    const all = [...BASE_FORMATIONS];
    for (const c of customs) {
      if (!all.some((x) => x.toLowerCase() === c.toLowerCase())) {
        all.push(c);
      }
    }
    grp.innerHTML = all
      .map((f) => `<button class="pill" data-val="${escapeHtml(f)}">${escapeHtml(f)}</button>`)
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
    state.activeGameId = Number(gameId);
    state.activeGame = state.games.find((g) => g.id === state.activeGameId) || (await api(`/api/games/${gameId}`));
    state.plays = await api(`/api/games/${gameId}/plays`);

    configureVideoForGame(state.activeGame);

    if (state.plays.length) {
      const keepExisting = state.plays.some((p) => p.id === state.selectedPlayId);
      selectPlay(keepExisting ? state.selectedPlayId : state.plays[0].id, false);
    } else {
      state.selectedPlayId = null;
      renderPlayQueue();
      renderTagger();
    }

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
    const play = state.plays.find((p) => p.id === playId);
    if (!play) return;
    state.selectedPlayId = play.id;

    renderPlayQueue();
    renderTagger();
    updateHud();

    // If raw game video was deleted, try playing individual sliced clip
    if (state.activeGame && (!state.activeGame.raw_video_exists || state.activeGame.raw_video_deleted)) {
      if (play.has_clip) {
        $("videoEmptyOverlay").classList.add("hidden");
        const clipUrl = `/api/plays/${play.id}/clip`;
        video.src = clipUrl;
        video.load();
        video.playbackRate = state.playbackRate;
        if (autoPlay) video.play().catch(() => {});
      } else {
        $("videoEmptyOverlay").classList.remove("hidden");
      }
      return;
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

  function replayCurrentPlay() {
    const play = getSelectedPlay();
    if (!play) return;
    if (state.playingIndividualClip) {
      jumpToTime(0, true);
    } else {
      jumpToTime(play.start_sec, true);
    }
  }

  function togglePlayPause() {
    if (video.paused) {
      const play = getSelectedPlay();
      if (play && !state.playingIndividualClip && (video.currentTime < play.start_sec || video.currentTime >= play.end_sec)) {
        video.currentTime = play.start_sec;
      }
      video.playbackRate = state.playbackRate;
      video.play().catch(() => {});
    } else {
      video.pause();
    }
  }

  function goRelativePlay(delta) {
    if (!state.plays.length) return;
    const idx = getSelectedPlayIndex();
    const nextIdx = Math.max(0, Math.min(state.plays.length - 1, idx + delta));
    if (nextIdx !== idx) {
      selectPlay(state.plays[nextIdx].id, true);
    }
  }

  video.addEventListener("timeupdate", () => {
    const play = getSelectedPlay();
    $("lblCurrentTime").textContent = fmtTime(video.currentTime);
    if (!scrubber.matches(":active")) {
      scrubber.value = String(video.currentTime);
    }
    if (!play) return;

    if (!state.playingIndividualClip && video.currentTime >= play.end_sec) {
      if (state.loopClip && !state.autoAdvance) {
        video.currentTime = play.start_sec;
        if (!video.paused) video.play().catch(() => {});
      } else if (state.autoAdvance) {
        const idx = getSelectedPlayIndex();
        if (idx < state.plays.length - 1) {
          selectPlay(state.plays[idx + 1].id, true);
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
    const dd = play.down ? `${play.down}${["", "st", "nd", "rd", "th"][play.down] || "th"} & ${play.distance ?? "?"}` : play.phase;
    $("hudPlayBadge").textContent = `Play #${play.play_number}`;
    $("hudSituation").textContent = `Q${play.quarter} · ${dd} · Hash ${play.hash} · ${play.formation}`;
    const sm = statusMeta(play.status);
    const badge = $("hudStatusBadge");
    badge.textContent = sm.label;
    badge.className = `status-pill ${sm.cls}`;

    $("lblClipStart").textContent = fmtTime(play.start_sec);
    $("lblClipEnd").textContent = fmtTime(play.end_sec);
  }

  function renderPlayQueue() {
    const confirmedCount = state.plays.filter((p) => p.status === "confirmed").length;
    $("queueProgressText").textContent = `${confirmedCount} / ${state.plays.length} confirmed`;

    // Desktop table
    const tbody = $("playQueueBody");
    if (!state.plays.length) {
      tbody.innerHTML = `<tr><td colspan="13" class="muted" style="text-align:center;padding:18px">No plays tagged yet. Click "+ Add Play" or run Gemini AI Pre-Tag.</td></tr>`;
    } else {
      tbody.innerHTML = state.plays
        .map((p) => {
          const active = p.id === state.selectedPlayId ? "active-row" : "";
          const dd = p.down ? `${p.down}&${p.distance ?? "?"}` : "—";
          const ydsCls = p.yards_gained > 0 ? "yds-pos" : p.yards_gained < 0 ? "yds-neg" : "";
          const sm = statusMeta(p.status);
          return `
            <tr data-play-id="${p.id}" class="${active}">
              <td class="mono"><strong>${p.play_number}</strong></td>
              <td class="mono">${fmtTime(p.start_sec)}</td>
              <td>Q${escapeHtml(p.quarter)}</td>
              <td>${escapeHtml(p.phase === "Special Teams" ? "ST" : p.phase.slice(0, 3))}</td>
              <td class="mono">${escapeHtml(dd)}</td>
              <td class="mono">${escapeHtml(p.hash)}</td>
              <td>${escapeHtml(p.play_type)}</td>
              <td>${escapeHtml(p.formation)}</td>
              <td>${escapeHtml(p.direction)}</td>
              <td>${escapeHtml(p.result)}</td>
              <td class="mono ${ydsCls}">${p.yards_gained > 0 ? "+" : ""}${p.yards_gained}</td>
              <td class="mono">${p.jersey_number ? `#${escapeHtml(p.jersey_number)}` : "—"}</td>
              <td><span class="status-pill ${sm.cls}">${sm.label}</span></td>
            </tr>`;
        })
        .join("");
    }

    // Mobile quick switcher strip
    const strip = $("mobilePlayStrip");
    strip.innerHTML = state.plays
      .map((p) => {
        const sm = statusMeta(p.status);
        return `
          <button class="mobile-play-chip ${p.id === state.selectedPlayId ? "active" : ""}" data-play-id="${p.id}">
            <span class="dot-mini ${sm.dot}"></span>
            <span>#${p.play_number}</span>
            <span class="muted">${escapeHtml(p.play_type)}</span>
          </button>`;
      })
      .join("");
  }

  function renderTagger() {
    const play = getSelectedPlay();
    if (!play) {
      $("taggerPlayHeading").textContent = "No Play Selected";
      $("taggerConfidence").textContent = "";
      return;
    }

    $("taggerPlayHeading").textContent = `Play #${play.play_number} (${fmtTime(play.start_sec)} – ${fmtTime(play.end_sec)})`;
    const sm = statusMeta(play.status);
    const pill = $("taggerStatusPill");
    pill.textContent = sm.label;
    pill.className = `status-pill ${sm.cls}`;

    $("taggerConfidence").textContent =
      play.ai_confidence != null ? `AI confidence: ${Math.round(play.ai_confidence * 100)}%` : "Manual entry";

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

  async function patchActivePlay(patch, quiet = true) {
    const play = getSelectedPlay();
    if (!play) return null;
    try {
      const updated = await api(`/api/plays/${play.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      });
      const idx = state.plays.findIndex((p) => p.id === updated.id);
      if (idx >= 0) {
        state.plays[idx] = { ...state.plays[idx], ...updated };
      }
      // If timestamps changed, reload list order
      if ("start_sec" in patch) {
        state.plays = await api(`/api/games/${state.activeGameId}/plays`);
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
    await patchActivePlay({ status: "confirmed" }, true);
    showToast(`Play #${play.play_number} confirmed`);
    const idx = getSelectedPlayIndex();
    if (idx < state.plays.length - 1) {
      selectPlay(state.plays[idx + 1].id, true);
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
    const ok = await confirmDialog({
      title: `Delete Play #${play.play_number}?`,
      message: "This removes the play tag and its cached sliced clip.",
      confirmLabel: "Delete Play",
    });
    if (!ok) return;
    const idx = getSelectedPlayIndex();
    try {
      await api(`/api/plays/${play.id}`, { method: "DELETE" });
      state.plays = await api(`/api/games/${state.activeGameId}/plays`);
      updateGameDropdownCounts();
      if (state.plays.length) {
        const nextIdx = Math.min(idx, state.plays.length - 1);
        selectPlay(state.plays[nextIdx].id, false);
      } else {
        state.selectedPlayId = null;
        renderPlayQueue();
        renderTagger();
      }
      showToast("Play deleted");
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
    if (!state.activeGameId) {
      $("kpiGrid").innerHTML = `<div class="kpi-card" style="grid-column:1/-1"><div class="kpi-label">No Game Loaded</div><div class="kpi-sub">Import an MP4 or select a Veo recording in Import &amp; Sync to view coaching stats.</div></div>`;
      $("chartRunPassDown").innerHTML = `<p class="muted">No active game.</p>`;
      $("chartRunPassDistance").innerHTML = `<p class="muted">No active game.</p>`;
      $("chartHashDirection").innerHTML = `<p class="muted">No active game.</p>`;
      $("chartDiscipline").innerHTML = `<p class="muted">No active game.</p>`;
      $("formationTableWrap").innerHTML = `<p class="muted" style="padding:14px">No active game.</p>`;
      $("playerTableWrap").innerHTML = `<p class="muted" style="padding:14px">No active game.</p>`;
      $("jerseyFilterChips").innerHTML = "";
      return;
    }
    const f = state.statsFilters;
    const qs = new URLSearchParams({
      phase: f.phase,
      confirmed_only: String(f.confirmedOnly),
      confirmed_players_only: String(f.confirmedPlayersOnly),
      jersey: f.jersey,
    });
    const stats = await api(`/api/games/${state.activeGameId}/stats?${qs}`);

    FilmRoomCharts.renderKpis($("kpiGrid"), stats);
    FilmRoomCharts.renderRunPassByDown($("chartRunPassDown"), stats);
    FilmRoomCharts.renderRunPassByDistance($("chartRunPassDistance"), stats);
    FilmRoomCharts.renderHashDirection($("chartHashDirection"), stats);
    FilmRoomCharts.renderDiscipline($("chartDiscipline"), stats);
    FilmRoomCharts.renderFormations($("formationTableWrap"), stats);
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
    $("geminiStatusBox").innerHTML = h.gemini_configured
      ? `<strong style="color:var(--emerald)">Gemini API Ready</strong> &middot; Model: <code>${escapeHtml(h.gemini_model)}</code><br/>Proxy profile: <strong>${p.height}p @ ${p.fps}fps (${escapeHtml(p.video_bitrate)})</strong>, <strong>${Math.round(p.segment_seconds / 60)}-min segments</strong> (${p.overlap_seconds}s overlap), resumable Files API upload, automatic proxy cleanup.`
      : `<strong style="color:var(--amber)">GEMINI_API_KEY not set in .env</strong><br/>Copy <code>.env.example</code> to <code>.env</code> and add <code>GEMINI_API_KEY</code> to enable AI play detection. Proxy profile: ${p.height}p @ ${p.fps}fps (${escapeHtml(p.video_bitrate)}), ${Math.round(p.segment_seconds / 60)}-min segments with auto-cleanup.`;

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
      startVeoSyncPolling();
    } catch (err) {
      $("veoSyncOutput").textContent = err.message;
      showToast(err.message, true);
    }
  }

  function startVeoSyncPolling() {
    clearInterval(state.veoSyncPollTimer);
    state.veoSyncPollTimer = setInterval(async () => {
      try {
        const st = await api("/api/veo/sync/status");
        const msg = st.last_error || st.message || (st.running ? "Running Veo import..." : "");
        $("veoSyncOutput").textContent = msg;
        $("veoAutoSyncOutput").textContent = msg;
        if (!st.running) {
          clearInterval(state.veoSyncPollTimer);
          await loadGames();
          await loadHealthAndAutomation();
          await loadCachedVeoRecordings();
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
      const job = await api(`/api/games/${state.activeGameId}/analyze`, { method: "POST" });
      showToast("Started Gemini 720p/5fps proxy analysis...");
      updateAnalysisBanner(job);
      startJobPolling();
    } catch (err) {
      showToast(err.message, true);
    }
  }

  function updateAnalysisBanner(job) {
    const banner = $("analysisBanner");
    const statusText = $("importJobStatus");
    if (!job || job.status === "idle") {
      banner.classList.add("hidden");
      return;
    }
    statusText.textContent = `[${job.status}] ${job.message || ""}`;
    if (["queued", "chunking", "uploading", "analyzing"].includes(job.status)) {
      banner.classList.remove("hidden");
      $("analysisBannerText").textContent = job.message || "Analyzing film...";
      $("analysisBannerPct").textContent = `${job.progress_pct || 0}%`;
      $("analysisBannerBar").style.width = `${job.progress_pct || 5}%`;
    } else {
      banner.classList.add("hidden");
    }
  }

  async function pollAnalysisJobOnce() {
    if (!state.activeGameId) return;
    const job = await api(`/api/games/${state.activeGameId}/analysis-job`);
    updateAnalysisBanner(job);
    if (["queued", "chunking", "uploading", "analyzing"].includes(job.status)) {
      startJobPolling();
    }
  }

  function startJobPolling() {
    clearInterval(state.jobPollTimer);
    state.jobPollTimer = setInterval(async () => {
      if (!state.activeGameId) return;
      try {
        const job = await api(`/api/games/${state.activeGameId}/analysis-job`);
        updateAnalysisBanner(job);
        if (job.status === "completed") {
          clearInterval(state.jobPollTimer);
          showToast(job.message || "Gemini pre-tagging complete!");
          await loadGames(state.activeGameId);
          await loadHealthAndAutomation();
        } else if (job.status === "failed") {
          clearInterval(state.jobPollTimer);
          showToast(job.error || "Gemini analysis failed", true);
        }
      } catch (_) {}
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
    $("btnAnalyzeFromQueue").addEventListener("click", startGeminiAnalysis);

    $("btnDownloadClip").addEventListener("click", () => {
      const play = getSelectedPlay();
      if (!play) return;
      window.location.href = `/api/plays/${play.id}/clip?download=true`;
      showToast(`Slicing Play #${play.play_number} clip with ffmpeg...`);
    });

    // Queue table & mobile play strip clicks
    $("playQueueBody").addEventListener("click", (e) => {
      const tr = e.target.closest("tr[data-play-id]");
      if (tr) selectPlay(Number(tr.dataset.playId), true);
    });
    $("mobilePlayStrip").addEventListener("click", (e) => {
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

    $("inpFormation").addEventListener("change", (e) => {
      const v = e.target.value.trim();
      if (v) patchActivePlay({ formation: v });
    });

    $("inpNotes").addEventListener("input", (e) => {
      clearTimeout(state.noteSaveTimer);
      const val = e.target.value;
      state.noteSaveTimer = setTimeout(() => patchActivePlay({ notes: val }), 450);
    });

    $("quickJerseyChips").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-quick-jersey]");
      if (btn) patchActivePlay({ jersey_number: btn.dataset.quickJersey });
    });

    // Stats filters & exports
    $("statsPhaseFilter").addEventListener("click", (e) => {
      const btn = e.target.closest("[data-phase]");
      if (!btn) return;
      state.statsFilters.phase = btn.dataset.phase;
      $("statsPhaseFilter")
        .querySelectorAll(".pill")
        .forEach((p) => p.classList.toggle("active", p === btn));
      loadStats();
    });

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

    $("btnExportPlaysCsv").addEventListener("click", () => {
      if (state.activeGameId) window.location.href = `/api/games/${state.activeGameId}/export/plays.csv`;
    });

    $("btnExportStatsCsv").addEventListener("click", () => {
      if (!state.activeGameId) return;
      const qs = new URLSearchParams({
        phase: state.statsFilters.phase,
        confirmed_only: String(state.statsFilters.confirmedOnly),
      });
      window.location.href = `/api/games/${state.activeGameId}/export/stats.csv?${qs}`;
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
      try {
        const res = await api(`/api/games/${state.activeGameId}/raw-video?slice_clips_first=true`, {
          method: "DELETE",
        });
        showToast(`Sliced ${res.sliced_count} clips and freed ${fmtBytes(res.bytes_freed)}!`);
        await loadGames(state.activeGameId);
        await loadHealthAndAutomation();
      } catch (err) {
        showToast(err.message, true);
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
        state.teamBundle = await api("/api/team-profile/playbook-files", { method: "POST", body: fd });
        e.target.reset();
        renderTeamProfile();
        showToast("Uploaded playbook file for Gemini context");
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
        showToast("Playbook file removed");
      } catch (err) {
        showToast(err.message, true);
      }
    });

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
  }

  // ==================== INIT ====================

  async function init() {
    bindEvents();
    try {
      await Promise.all([loadHealthAndAutomation(), loadTeamProfile()]);
      await loadGames();
    } catch (err) {
      showToast(`Failed to initialize: ${err.message}`, true);
    }
  }

  init();
})();
