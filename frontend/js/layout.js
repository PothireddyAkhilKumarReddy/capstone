/**
 * PoseTrust — Shared Navigation, Liquid Glass Interactions, Sliding Pills & Toast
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

function applyTheme(theme, event) {
  const next = theme === "light" ? "light" : "dark";
  const commit = () => {
    document.documentElement.setAttribute("data-theme", next);
    try {
      localStorage.setItem("posetrust-theme", next);
    } catch (_) {}
    updateThemeButton(document.getElementById("theme-toggle"));
    window.dispatchEvent(new CustomEvent("posetrust:themechange", { detail: { theme: next } }));
  };

  if (
    document.startViewTransition &&
    !window.matchMedia("(prefers-reduced-motion: reduce)").matches &&
    event &&
    typeof event.clientX === "number"
  ) {
    document.documentElement.style.setProperty("--vt-x", `${event.clientX}px`);
    document.documentElement.style.setProperty("--vt-y", `${event.clientY}px`);
    document.startViewTransition(commit);
  } else {
    commit();
  }
}

let _toastTimer = null;
function showToast(msg) {
  let el = document.getElementById("posetrust-toast");
  if (!el) {
    el = document.createElement("div");
    el.id = "posetrust-toast";
    el.className = "toast-pill";
    el.setAttribute("role", "status");
    document.body.appendChild(el);
  }
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(_toastTimer);
  _toastTimer = setTimeout(() => el.classList.remove("show"), 2000);
}

async function copyWithToast(text, label = "SHA-256 copied") {
  const clean = String(text || "").trim();
  if (!clean || clean === "N/A") return;
  try {
    await navigator.clipboard.writeText(clean);
    showToast(`✓ ${label}`);
  } catch (_) {
    const ta = document.createElement("textarea");
    ta.value = clean;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
      showToast(`✓ ${label}`);
    } catch (__) {
      showToast("Copy unavailable");
    }
    ta.remove();
  }
}

function attachSlidingPill(container, itemSelector, activeSelector) {
  if (!container) return null;
  let pill = container.querySelector(".sliding-pill");
  if (!pill) {
    pill = document.createElement("span");
    pill.className = "sliding-pill";
    pill.setAttribute("aria-hidden", "true");
    container.prepend(pill);
  }
  container.classList.add("has-pill");

  const moveTo = (target, instant = false) => {
    if (!target) {
      pill.style.opacity = "0";
      return;
    }
    const cRect = container.getBoundingClientRect();
    const tRect = target.getBoundingClientRect();
    if (!tRect.width || !tRect.height) return;
    if (instant) {
      const prev = pill.style.transition;
      pill.style.transition = "none";
      pill.style.width = `${tRect.width}px`;
      pill.style.height = `${tRect.height}px`;
      pill.style.transform = `translate3d(${tRect.left - cRect.left}px, ${tRect.top - cRect.top}px, 0)`;
      pill.style.opacity = "1";
      pill.getBoundingClientRect();
      pill.style.transition = prev;
    } else {
      pill.style.width = `${tRect.width}px`;
      pill.style.height = `${tRect.height}px`;
      pill.style.transform = `translate3d(${tRect.left - cRect.left}px, ${tRect.top - cRect.top}px, 0)`;
      pill.style.opacity = "1";
    }
  };

  requestAnimationFrame(() => moveTo(container.querySelector(activeSelector), true));
  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(() => moveTo(container.querySelector(activeSelector), true)).catch(() => {});
  }
  window.addEventListener("resize", () => moveTo(container.querySelector(activeSelector), true));
  return moveTo;
}

let _glassListenersAttached = false;
function initGlassInteractions() {
  if (_glassListenersAttached) return;
  _glassListenersAttached = true;

  // Delegated cursor-reactive specular sheen (disabled on coarse touch / reduced motion)
  const allowSheen =
    window.matchMedia("(pointer: fine)").matches &&
    !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (allowSheen) {
    let rafPending = false;
    let lastCard = null;
    let lastX = 0;
    let lastY = 0;
    document.addEventListener(
      "pointermove",
      (e) => {
        const card = e.target && e.target.closest ? e.target.closest(".card, .kpi-card") : null;
        if (!card) return;
        lastCard = card;
        lastX = e.clientX;
        lastY = e.clientY;
        if (rafPending) return;
        rafPending = true;
        requestAnimationFrame(() => {
          rafPending = false;
          if (!lastCard) return;
          const r = lastCard.getBoundingClientRect();
          lastCard.style.setProperty("--mx", `${lastX - r.left}px`);
          lastCard.style.setProperty("--my", `${lastY - r.top}px`);
        });
      },
      { passive: true }
    );
  }

  // Click any hash-box to copy digest with frosted toast pill
  document.addEventListener("click", (e) => {
    const hb = e.target && e.target.closest ? e.target.closest(".hash-box") : null;
    if (hb) {
      copyWithToast(hb.textContent, "SHA-256 hash copied");
    }
  });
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
    window.addEventListener("posetrust:themechange", () => updateThemeButton(toggleBtn));
    toggleBtn.addEventListener("click", (e) => {
      applyTheme(getActiveTheme() === "light" ? "dark" : "light", e);
    });

    const navLinks = nav.querySelector(".nav-links");
    const moveNavPill = attachSlidingPill(navLinks, ".nav-link", ".nav-link.active");
    if (moveNavPill) {
      navLinks.querySelectorAll(".nav-link").forEach((a) => {
        a.addEventListener("mouseenter", () => moveNavPill(a));
      });
      navLinks.addEventListener("mouseleave", () => moveNavPill(navLinks.querySelector(".nav-link.active")));
    }
  }

  const footer = document.getElementById("footer-mount");
  if (footer) {
    footer.innerHTML = `
      <footer class="footer">
        PoseTrust Forensic Intelligence Studio · KLCAP-2026-CYBER-05 · Batch B-105 · KL University CSE
      </footer>
    `;
  }

  initGlassInteractions();
}
