/**
 * PoseTrust — Shared Navigation & Engine Status Pill
 */
function initLayout(activePage) {
  const nav = document.getElementById("navbar-mount");
  if (nav) {
    const links = [
      { id: "home", href: "index.html", label: "Home" },
      { id: "analyze", href: "analyze.html", label: "Analyze" },
      { id: "results", href: "results.html", label: "Results" },
      { id: "history", href: "history.html", label: "History" },
      { id: "benchmarks", href: "benchmarks.html", label: "Benchmarks" },
      { id: "about", href: "about.html", label: "About" },
    ];

    nav.innerHTML = `
      <header class="navbar">
        <div class="nav-inner">
          <a href="index.html" class="brand">
            <span class="brand-badge">🛡️</span>
            <span>PoseTrust</span>
          </a>
          <nav class="nav-links">
            ${links
              .map(
                (l) =>
                  `<a href="${l.href}" class="nav-link ${
                    activePage === l.id ? "active" : ""
                  }">${l.label}</a>`
              )
              .join("")}
          </nav>
          <div id="engine-status" class="status-pill">
            <span class="dot"></span>
            <span>Connecting...</span>
          </div>
        </div>
      </header>
    `;
  }

  const footer = document.getElementById("footer-mount");
  if (footer) {
    footer.innerHTML = `
      <footer class="footer">
        PoseTrust Forensic Intelligence Studio · KLCAP-2026-CYBER-05 · Batch B-105 · KL University CSE
      </footer>
    `;
  }

  // Check backend health
  API.health()
    .then((data) => {
      const el = document.getElementById("engine-status");
      if (!el) return;
      el.classList.remove("offline");
      el.innerHTML = data.model_loaded
        ? `<span class="dot"></span><span>Engine Online</span>`
        : `<span class="dot"></span><span>API Online (No .pth)</span>`;
    })
    .catch(() => {
      const el = document.getElementById("engine-status");
      if (!el) return;
      el.classList.add("offline");
      el.innerHTML = `<span class="dot"></span><span>Backend Offline</span>`;
    });
}
