/**
 * PoseTrust API Client
 */
const API = {
  escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  },

  base() {
    return (window.POSETRUST_CONFIG && window.POSETRUST_CONFIG.API_BASE) || "";
  },

  url(path) {
    return `${this.base()}${path}`;
  },

  async health() {
    const res = await fetch(this.url("/api/health"));
    if (!res.ok) throw new Error("Backend offline");
    return res.json();
  },

  async getModels() {
    const res = await fetch(this.url("/api/models"));
    if (!res.ok) throw new Error("Failed to load model details");
    return res.json();
  },

  async getSystemStatus() {
    const res = await fetch(this.url("/api/system/status"));
    if (!res.ok) throw new Error("Failed to load system status");
    return res.json();
  },

  async uploadEvidence(file) {
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch(this.url("/api/evidence/upload"), {
      method: "POST",
      body: fd,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || "Upload failed");
    }
    return res.json();
  },

  async startAnalysis(evidenceId, options) {
    const res = await fetch(this.url(`/api/analyze/${evidenceId}`), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(options),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || "Failed to start analysis");
    }
    return res.json();
  },

  async pollJob(jobId) {
    const res = await fetch(this.url(`/api/jobs/${jobId}`));
    if (!res.ok) throw new Error("Job polling error");
    return res.json();
  },

  async getResults(evidenceId) {
    const res = await fetch(this.url(`/api/results/${evidenceId}`));
    if (!res.ok) throw new Error("Results not found");
    return res.json();
  },

  async getHistory(limit = 50) {
    const res = await fetch(this.url(`/api/history?limit=${limit}`));
    if (!res.ok) throw new Error("Failed to load history");
    return res.json();
  },

  async compare(idA, idB) {
    const res = await fetch(this.url(`/api/history/compare/${idA}/${idB}`));
    if (!res.ok) throw new Error("Failed to compare records");
    return res.json();
  },

  async deleteEvidence(evidenceId) {
    const res = await fetch(this.url(`/api/history/${evidenceId}`), { method: "DELETE" });
    if (!res.ok) throw new Error("Delete failed");
    return res.json();
  },
};
