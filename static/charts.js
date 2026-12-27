/* Coaching Tendencies Charts & Tables Renderer (Zero External Dependencies) */

window.FilmRoomCharts = (function () {
  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderKpis(container, stats) {
    const s = stats.summary;
    const rp = stats.run_pass_overall;
    const ex = stats.explosive;
    const dc = stats.discipline;

    const cards = [
      {
        label: "Total Plays",
        val: s.total_plays,
        sub: `${s.confirmed_plays} confirmed (${s.confirmed_pct}%)`,
      },
      {
        label: "Run / Pass Split",
        val: `${rp.run_pct}% / ${rp.pass_pct}%`,
        sub: `${rp.run_count} Run · ${rp.pass_count} Pass`,
      },
      {
        label: "Avg Yards / Play",
        val: s.avg_yards_per_play.toFixed(1),
        sub: `${s.total_yards} net scrimmage yds`,
      },
      {
        label: "Success Rate",
        val: `${s.overall_success_rate}%`,
        sub: "Down-and-distance efficiency",
      },
      {
        label: "Explosive Rate",
        val: `${ex.rate_pct}%`,
        sub: `${ex.total} plays (${ex.run_explosives}R / ${ex.pass_explosives}P)`,
      },
      {
        label: "Turnovers / Pen",
        val: `${dc.turnovers} / ${dc.penalties}`,
        sub: `${dc.interceptions} INT · ${dc.fumbles} FUM · ${dc.sacks} Sack`,
      },
    ];

    const tp = stats.two_point_conversions;
    if (tp && tp.attempts > 0) {
      cards.push({
        label: "2-Pt Conversions",
        val: `${tp.good}/${tp.attempts} (${tp.conversion_pct}%)`,
        sub: `${tp.good} Good · ${tp.no_good} No Good${tp.unconfirmed ? ` · ${tp.unconfirmed} Unconfirmed` : ""} (separate)`,
      });
    }

    container.innerHTML = cards
      .map(
        (c) => `
        <div class="kpi-card">
          <div class="kpi-label">${esc(c.label)}</div>
          <div class="kpi-value">${esc(c.val)}</div>
          <div class="kpi-sub">${esc(c.sub)}</div>
        </div>`
      )
      .join("");
  }

  function renderStackedRows(container, rows, labelKey) {
    if (!rows.length) {
      container.innerHTML = `<p class="muted">No scrimmage plays in this filter yet.</p>`;
      return;
    }
    container.innerHTML = `<div class="bar-list">${rows
      .map((r) => {
        const runW = r.total ? r.run_pct : 0;
        const passW = r.total ? r.pass_pct : 0;
        const srText = r.success_rate !== undefined ? ` · ${r.success_rate}% SR` : "";
        return `
          <div class="bar-item">
            <div class="bar-item-top">
              <strong>${esc(r[labelKey])}</strong>
              <span class="muted mono">${r.total} plays · ${r.run_pct}% R / ${r.pass_pct}% P${srText}</span>
            </div>
            <div class="stacked-bar">
              ${runW > 0 ? `<div class="seg-run" style="width:${runW}%">${runW >= 16 ? `${r.run_pct}%` : ""}</div>` : ""}
              ${passW > 0 ? `<div class="seg-pass" style="width:${passW}%">${passW >= 16 ? `${r.pass_pct}%` : ""}</div>` : ""}
            </div>
          </div>`;
      })
      .join("")}</div>`;
  }

  function renderRunPassByDown(container, stats) {
    const overallRow = {
      label: "Overall",
      total: stats.run_pass_overall.total,
      run_pct: stats.run_pass_overall.run_pct,
      pass_pct: stats.run_pass_overall.pass_pct,
      success_rate: stats.summary.overall_success_rate,
    };
    renderStackedRows(container, [overallRow, ...stats.run_pass_by_down], "label");
  }

  function renderRunPassByDistance(container, stats) {
    renderStackedRows(container, stats.run_pass_by_distance, "bucket");
  }

  function heatColor(pct) {
    if (!pct) return "rgba(255,255,255,0.03)";
    const alpha = Math.min(0.45, 0.1 + (pct / 100) * 0.38);
    return `rgba(245, 158, 11, ${alpha.toFixed(2)})`;
  }

  function renderHashDirection(container, stats) {
    const rows = stats.run_direction_by_hash || [];
    const totalRuns = rows.reduce((acc, r) => acc + r.total_runs, 0);
    if (!totalRuns) {
      container.innerHTML = `<p class="muted">No run plays tagged in this filter yet.</p>`;
      return;
    }

    container.innerHTML = `
      <table class="hash-matrix">
        <thead>
          <tr>
            <th>Hash</th>
            <th>Left</th>
            <th>Middle</th>
            <th>Right</th>
            <th>Runs</th>
          </tr>
        </thead>
        <tbody>
          ${rows
            .map(
              (r) => `
              <tr>
                <td><strong>${esc(r.label)}</strong></td>
                <td><div class="heat-cell" style="background:${heatColor(r.left_pct)}">${r.left_pct}% <span class="muted">(${r.left_count})</span></div></td>
                <td><div class="heat-cell" style="background:${heatColor(r.middle_pct)}">${r.middle_pct}% <span class="muted">(${r.middle_count})</span></div></td>
                <td><div class="heat-cell" style="background:${heatColor(r.right_pct)}">${r.right_pct}% <span class="muted">(${r.right_count})</span></div></td>
                <td class="mono" style="text-align:center">${r.total_runs}</td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  }

  function renderDiscipline(container, stats) {
    const ex = stats.explosive;
    const dc = stats.discipline;
    container.innerHTML = `
      <div class="discipline-grid">
        <div class="stat-tile">
          <div class="kpi-label">Explosive Runs (10+ yds)</div>
          <div class="stat-tile-val" style="color:var(--emerald)">${ex.run_explosives} <span class="muted">(${ex.run_explosive_rate}%)</span></div>
          <div class="kpi-sub">Share of all run plays</div>
        </div>
        <div class="stat-tile">
          <div class="kpi-label">Explosive Passes (15+ yds)</div>
          <div class="stat-tile-val" style="color:var(--sky)">${ex.pass_explosives} <span class="muted">(${ex.pass_explosive_rate}%)</span></div>
          <div class="kpi-sub">Share of all pass plays</div>
        </div>
        <div class="stat-tile">
          <div class="kpi-label">Turnovers</div>
          <div class="stat-tile-val" style="color:${dc.turnovers ? "var(--red)" : "var(--text)"}">${dc.turnovers}</div>
          <div class="kpi-sub">${dc.interceptions} INT · ${dc.fumbles} Fumbles · ${dc.sacks} Sacks</div>
        </div>
        <div class="stat-tile">
          <div class="kpi-label">Penalties &amp; TDs</div>
          <div class="stat-tile-val">${dc.penalties} Pen <span class="muted">/ ${dc.touchdowns} TD</span></div>
          <div class="kpi-sub">${dc.penalty_yards} total penalty yds</div>
        </div>
      </div>`;
  }

  function sourceBadgeHtml(src) {
    const isPb = String(src || "").toLowerCase() === "playbook";
    return `<span class="src-badge ${isPb ? "src-playbook" : "src-generic"}">${isPb ? "Playbook" : "Generic"}</span>`;
  }

  function renderFormations(container, stats) {
    const rows = stats.formations || [];
    if (!rows.length) {
      container.innerHTML = `<p class="muted" style="padding:14px">No plays in this filter yet.</p>`;
      return;
    }
    container.innerHTML = `
      <table class="play-table">
        <thead>
          <tr>
            <th>Formation</th>
            <th>Plays</th>
            <th>Usage %</th>
            <th>Run / Pass</th>
            <th>Avg Yds</th>
            <th>Success Rate</th>
          </tr>
        </thead>
        <tbody>
          ${rows
            .map(
              (f) => `
              <tr>
                <td><strong>${esc(f.formation)}</strong> ${sourceBadgeHtml(f.formation_source)}</td>
                <td class="mono">${f.count}</td>
                <td>
                  <span class="inline-bar-track"><span class="inline-bar-fill" style="width:${f.frequency_pct}%"></span></span>
                  <span class="mono">${f.frequency_pct}%</span>
                </td>
                <td class="mono">${f.run_pct}% R / ${f.pass_pct}% P</td>
                <td class="mono ${f.avg_yards >= 4 ? "yds-pos" : f.avg_yards < 0 ? "yds-neg" : ""}">${f.avg_yards > 0 ? "+" : ""}${f.avg_yards}</td>
                <td class="mono"><strong>${f.success_rate}%</strong> <span class="muted">(${f.success_count}/${f.count})</span></td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  }

  function renderConcepts(container, stats) {
    const rows = stats.concepts || [];
    if (!rows.length) {
      container.innerHTML = `<p class="muted" style="padding:14px">No playbook concepts or defensive fronts tagged in this filter yet.</p>`;
      return;
    }
    container.innerHTML = `
      <table class="play-table">
        <thead>
          <tr>
            <th>Concept / Front</th>
            <th>Plays</th>
            <th>Usage %</th>
            <th>Run / Pass</th>
            <th>Avg Yds</th>
            <th>Success Rate</th>
          </tr>
        </thead>
        <tbody>
          ${rows
            .map(
              (c) => `
              <tr>
                <td><strong>${esc(c.concept)}</strong> ${sourceBadgeHtml(c.concept_source)}</td>
                <td class="mono">${c.count}</td>
                <td>
                  <span class="inline-bar-track"><span class="inline-bar-fill" style="width:${c.frequency_pct}%"></span></span>
                  <span class="mono">${c.frequency_pct}%</span>
                </td>
                <td class="mono">${c.run_pct}% R / ${c.pass_pct}% P</td>
                <td class="mono ${c.avg_yards >= 4 ? "yds-pos" : c.avg_yards < 0 ? "yds-neg" : ""}">${c.avg_yards > 0 ? "+" : ""}${c.avg_yards}</td>
                <td class="mono"><strong>${c.success_rate}%</strong> <span class="muted">(${c.success_count}/${c.count})</span></td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  }

  function renderFieldZones(container, stats) {
    const rows = (stats.field_zones || []).filter((z) => z.total > 0);
    if (!rows.length) {
      container.innerHTML = `<p class="muted">No plays tagged with Field Zone yet. Tap Backed Up / Own Half / Midfield / Red Zone / Goal Line in Review Film.</p>`;
      return;
    }
    container.innerHTML = `<div class="bar-list">${rows
      .map((z) => {
        const runW = z.scrimmage_total ? z.run_pct : 0;
        const passW = z.scrimmage_total ? z.pass_pct : 0;
        const tdTxt = z.tds > 0 ? ` · ${z.tds} TD` : "";
        return `
          <div class="bar-item">
            <div class="bar-item-top">
              <strong>${esc(z.zone)}</strong>
              <span class="muted mono">${z.total} plays · ${z.avg_yards > 0 ? "+" : ""}${z.avg_yards} yds · ${z.success_rate}% SR${tdTxt}</span>
            </div>
            <div class="stacked-bar">
              ${runW > 0 ? `<div class="seg-run" style="width:${runW}%">${runW >= 16 ? `${z.run_pct}%` : ""}</div>` : ""}
              ${passW > 0 ? `<div class="seg-pass" style="width:${passW}%">${passW >= 16 ? `${z.pass_pct}%` : ""}</div>` : ""}
            </div>
          </div>`;
      })
      .join("")}</div>`;
  }

  function renderPlayers(container, stats) {
    const rows = stats.players || [];
    if (!rows.length) {
      container.innerHTML = `<p class="muted" style="padding:14px">No players match the current jersey # / confirmed filter.</p>`;
      return;
    }
    container.innerHTML = `
      <table class="play-table">
        <thead>
          <tr>
            <th>Jersey #</th>
            <th>Player</th>
            <th>Plays</th>
            <th>Runs</th>
            <th>Passes</th>
            <th>Total Yds</th>
            <th>Avg Yds</th>
            <th>TDs</th>
            <th>Explosive</th>
            <th>Turnovers</th>
          </tr>
        </thead>
        <tbody>
          ${rows
            .map(
              (p) => `
              <tr>
                <td class="mono"><strong>#${esc(p.jersey_number)}</strong></td>
                <td>${p.player_name ? `<strong>${esc(p.player_name)}</strong>${p.position ? ` <span class="muted">(${esc(p.position)})</span>` : ""}` : `<span class="muted">—</span>`}</td>
                <td class="mono">${p.plays}</td>
                <td class="mono">${p.runs}</td>
                <td class="mono">${p.passes}</td>
                <td class="mono ${p.total_yards > 0 ? "yds-pos" : p.total_yards < 0 ? "yds-neg" : ""}">${p.total_yards > 0 ? "+" : ""}${p.total_yards}</td>
                <td class="mono">${p.avg_yards}</td>
                <td class="mono">${p.tds}</td>
                <td class="mono">${p.explosive_plays}</td>
                <td class="mono ${p.turnovers > 0 ? "yds-neg" : ""}">${p.turnovers}</td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  }

  return {
    renderKpis,
    renderRunPassByDown,
    renderRunPassByDistance,
    renderHashDirection,
    renderFieldZones,
    renderDiscipline,
    renderFormations,
    renderConcepts,
    renderPlayers,
  };
})();
