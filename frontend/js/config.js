/**
 * PoseTrust Frontend Configuration
 * Automatically uses same-origin when served locally or via ngrok.
 * When deployed separately on Vercel, set PROD_API_URL to your Render / HF Spaces backend URL.
 */
// Apply saved theme immediately to avoid flashing on page load (default: light)
(() => {
  try {
    const saved = localStorage.getItem("posetrust-theme");
    document.documentElement.setAttribute("data-theme", saved === "dark" ? "dark" : "light");
  } catch (_) {
    document.documentElement.setAttribute("data-theme", "light");
  }
})();

window.POSETRUST_CONFIG = (() => {
  const PROD_API_URL = ""; // e.g. "https://posetrust-api.onrender.com"
  const host = window.location.hostname;
  const isLocal = host === "localhost" || host === "127.0.0.1" || host.includes("ngrok");

  const apiBase = isLocal
    ? (window.location.port === "8000" || host.includes("ngrok") ? "" : "http://localhost:8000")
    : PROD_API_URL;

  return {
    API_BASE: apiBase,
    POLL_INTERVAL_MS: 900,
  };
})();
