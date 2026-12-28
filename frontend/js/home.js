document.addEventListener("DOMContentLoaded", async () => {
  initLayout("home");
  API.getModels()
    .then((m) => {
      const auc = m?.evidence_manifest?.metrics?.efficientnet_b0_clean_o2?.roc_auc;
      const n = m?.evidence_manifest?.metrics?.efficientnet_b0_clean_o2?.samples;
      if (auc != null) {
        const el = document.getElementById("home-kpi-auc");
        const lb = document.getElementById("home-kpi-auc-label");
        if (el) el.textContent = Number(auc).toFixed(4);
        if (lb && n) lb.textContent = `O2 Clean ROC-AUC (n=${Number(n).toLocaleString()})`;
      }
    })
    .catch(() => {});
  const container = document.getElementById("recent-list");
  try {
    const data = await API.getHistory(5);
    const items = data.items || [];
    if (!items.length) {
      container.innerHTML = `<p style="color:var(--text-muted);font-size:0.9rem;">No evidence registered yet. <a href="analyze.html" style="color:var(--accent-cyan);text-decoration:underline;">Upload a video or image</a> to begin.</p>`;
      return;
    }

    container.innerHTML = `
      <table class="forensic-table">
        <thead>
          <tr>
            <th>Evidence ID</th>
            <th>Filename</th>
            <th>Type</th>
            <th>Outcome</th>
            <th>Score</th>
            <th>Action</th>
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
                  : item.outcome === "Inconclusive / Degraded Quality"
                  ? `<span class="badge badge-warn">⚠️ Inconclusive / Degraded Quality</span>`
                  : item.outcome
                  ? `<span class="badge badge-warn">⚠️ ${API.escapeHtml(item.outcome)}</span>`
                  : `<span class="badge badge-warn">⏳ Pending</span>`;
              const score = item.overall_score != null ? `${(item.overall_score * 100).toFixed(1)}%` : "—";
              return `
                <tr>
                  <td class="mono" style="color:var(--text-id);">${API.escapeHtml(item.evidence_id)}</td>
                  <td>${API.escapeHtml(item.file_name)}</td>
                  <td style="text-transform:uppercase;color:var(--text-secondary);">${API.escapeHtml(item.media_type)}</td>
                  <td>${badge}</td>
                  <td class="mono">${score}</td>
                  <td><a href="results.html?id=${encodeURIComponent(item.evidence_id)}" class="btn btn-secondary" style="padding:0.35rem 0.75rem;font-size:0.78rem;">Inspect</a></td>
                </tr>
              `;
            })
            .join("")}
        </tbody>
      </table>
    `;
  } catch (e) {
    container.innerHTML = `<p style="color:var(--text-muted);font-size:0.9rem;">Start the FastAPI backend on port 8000 to load registered evidence.</p>`;
  }
});
