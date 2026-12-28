document.addEventListener("DOMContentLoaded", async () => {
  initLayout("history");

  const wrap = document.getElementById("history-wrap");
  const compareBtn = document.getElementById("compare-btn");
  const comparePanel = document.getElementById("compare-panel");
  const compareGrid = document.getElementById("compare-grid");
  document.getElementById("close-compare").addEventListener("click", () => {
    comparePanel.style.display = "none";
  });

  const selected = new Set();

  function updateCompareBtn() {
    compareBtn.textContent = `⚖️ Compare Selected (${selected.size}/2)`;
    compareBtn.disabled = selected.size !== 2;
  }

  async function load() {
    try {
      const data = await API.getHistory(50);
      const items = data.items || [];
      if (!items.length) {
        wrap.innerHTML = `<p style="color:var(--text-muted);">No evidence registered yet.</p>`;
        return;
      }

      wrap.innerHTML = `
        <table class="forensic-table">
          <thead>
            <tr>
              <th>Compare</th>
              <th>Evidence ID</th>
              <th>Filename</th>
              <th>Outcome</th>
              <th>Fused</th>
              <th>Visual</th>
              <th>Pose</th>
              <th>Audio</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>
            ${items
              .map((item) => {
                const badge =
                  item.outcome === "Potential Manipulation"
                    ? `<span class="badge badge-fake">⚠️ Potential Manipulation</span>`
                    : item.outcome === "No Strong Indication"
                    ? `<span class="badge badge-real">✅ No Strong Indication</span>`
                    : `<span class="badge badge-warn">${API.escapeHtml(item.outcome || "Pending")}</span>`;
                const pct = (v) => (v != null ? `${(v * 100).toFixed(1)}%` : "—");
                return `
                  <tr>
                    <td><input type="checkbox" class="cmp-chk" value="${API.escapeHtml(item.evidence_id)}" ${!item.outcome ? "disabled" : ""} /></td>
                    <td class="mono" style="color:var(--text-id);">${API.escapeHtml(item.evidence_id)}</td>
                    <td>
                      <div>${API.escapeHtml(item.file_name)}</div>
                      ${item.is_duplicate ? `<span class="badge badge-warn" style="font-size:0.68rem; margin-top:0.28rem;">Duplicate</span>` : ""}
                    </td>
                    <td>${badge}</td>
                    <td class="mono">${pct(item.overall_score)}</td>
                    <td class="mono">${pct(item.visual_score)}</td>
                    <td class="mono">${pct(item.pose_score)}</td>
                    <td class="mono">${pct(item.audio_score)}</td>
                    <td>
                      <div class="table-actions">
                        <a href="results.html?id=${encodeURIComponent(item.evidence_id)}" class="btn btn-secondary" style="padding:0.35rem 0.7rem; font-size:0.78rem;">View</a>
                        <button class="btn btn-danger del-btn" data-id="${API.escapeHtml(item.evidence_id)}" style="padding:0.35rem 0.65rem; font-size:0.78rem;">🗑️</button>
                      </div>
                    </td>
                  </tr>
                `;
              })
              .join("")}
          </tbody>
        </table>
      `;

      document.querySelectorAll(".cmp-chk").forEach((chk) => {
        chk.addEventListener("change", () => {
          if (chk.checked) {
            if (selected.size >= 2) {
              chk.checked = false;
              return;
            }
            selected.add(chk.value);
          } else {
            selected.delete(chk.value);
          }
          updateCompareBtn();
        });
      });

      document.querySelectorAll(".del-btn").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const targetId = btn.dataset.id;
          if (!confirm(`Delete record ${targetId}?`)) return;
          await API.deleteEvidence(targetId);
          if (typeof showToast === "function") showToast(`Deleted ${targetId}`);
          selected.delete(targetId);
          updateCompareBtn();
          load();
        });
      });
    } catch (err) {
      wrap.innerHTML = `<p style="color:var(--status-fake);">Failed to load history: ${API.escapeHtml(err.message)}</p>`;
    }
  }

  compareBtn.addEventListener("click", async () => {
    try {
      const [a, b] = Array.from(selected);
      const { left, right } = await API.compare(a, b);
      const card = (r) => {
        const m = r.modality_scores || {};
        const pct = (v) => (v != null ? `${(v * 100).toFixed(1)}%` : "N/A");
        return `
          <div class="kpi-card">
            <div class="mono badge badge-info" style="margin-bottom:0.5rem;">${API.escapeHtml(r.evidence_id)}</div>
            <h4 style="margin-bottom:0.25rem;">${API.escapeHtml(r.file_name)}</h4>
            <p style="font-size:0.86rem; color:var(--text-secondary);">Outcome: <strong>${API.escapeHtml(r.outcome)}</strong> (${pct(r.overall_fake_probability)})</p>
            <ul style="font-size:0.85rem; color:var(--text-secondary); padding-left:1.1rem; margin:0;">
              <li>Visual Forensics: <span class="mono">${pct(m.visual)}</span></li>
              <li>Spectral (2D FFT): <span class="mono">${pct(m.spectral)}</span></li>
              <li>Pose Dynamics: <span class="mono">${pct(m.pose)}</span></li>
              <li>Audio &amp; Lip-Sync: <span class="mono">${pct(m.audio)}</span></li>
            </ul>
          </div>
        `;
      };
      compareGrid.innerHTML = card(left) + card(right);
      comparePanel.style.display = "block";
    } catch (err) {
      alert(`Comparison failed: ${err.message}`);
    }
  });

  load();
});
