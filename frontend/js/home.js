document.addEventListener("DOMContentLoaded", async () => {
  initLayout("home");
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
                  : `<span class="badge badge-warn">⏳ ${item.outcome || "Pending"}</span>`;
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
