/**
 * PoseTrust — Shared Navigation & Light/Dark Theme Toggle
 */
function getActiveTheme() {
  return document.documentElement.getAttribute("data-theme") === "light" ? "light" : "dark";
}

function getChartTheme() {
  const isLight = getActiveTheme() === "light";
  return {
    ticks: isLight ? "#475569" : "#94a3b8",
    grid: isLight ? "rgba(15, 23, 42, 0.08)" : "rgba(148, 163, 184, 0.12)",
    legend: isLight ? "#0f172a" : "#e2e8f0",
    pointLabels: isLight ? "#334155" : "#cbd5e1",
  };
}

function updateThemeButton(btn) {
  if (!btn) return;
  const isLight = getActiveTheme() === "light";
  btn.innerHTML = isLight ? `<span>🌙</span><span>Dark</span>` : `<span>☀️</span><span>Light</span>`;
  btn.setAttribute("aria-label", isLight ? "Switch to dark theme" : "Switch to light theme");
  btn.title = isLight ? "Switch to dark theme" : "Switch to light theme";
}

function applyTheme(theme) {
  const next = theme === "light" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  try {
    localStorage.setItem("posetrust-theme", next);
  } catch (_) {}
  updateThemeButton(document.getElementById("theme-toggle"));
  window.dispatchEvent(new CustomEvent("posetrust:themechange", { detail: { theme: next } }));
}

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
          <button id="theme-toggle" class="theme-toggle" type="button"></button>
        </div>
      </header>
    `;

    const toggleBtn = document.getElementById("theme-toggle");
    updateThemeButton(toggleBtn);
    toggleBtn.addEventListener("click", () => {
      applyTheme(getActiveTheme() === "light" ? "dark" : "light");
    });
  }

  const footer = document.getElementById("footer-mount");
  if (footer) {
    footer.innerHTML = `
      <footer class="footer">
        PoseTrust Forensic Intelligence Studio · KLCAP-2026-CYBER-05 · Batch B-105 · KL University CSE
      </footer>
    `;
  }
}
