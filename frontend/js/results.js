document.addEventListener("DOMContentLoaded", async () => {
  initLayout("results");

  const params = new URLSearchParams(window.location.search);
  let evidenceId = params.get("id");

  if (!evidenceId) {
    try {
      const hist = await API.getHistory(1);
      if (hist.items && hist.items.length && hist.items[0].outcome) {
        evidenceId = hist.items[0].evidence_id;
      }
    } catch (_) {}
  }

  if (!evidenceId) {
    document.getElementById("empty-state").style.display = "block";
    return;
  }

  let data;
  try {
    data = await API.getResults(evidenceId);
  } catch (err) {
    document.getElementById("empty-state").style.display = "block";
    return;
  }

  document.getElementById("dashboard").style.display = "block";

  // Header & Downloads
  document.getElementById("res-id").textContent = data.evidence_id;
  document.getElementById("res-title").textContent = `${data.file_name || "Investigation"} — Forensic Report`;
  document.getElementById("res-dup").innerHTML = data.is_duplicate
    ? `<span class="badge badge-warn">🟡 Duplicate of ${data.duplicate_of}</span>`
    : `<span class="badge badge-real">🟢 Unique Submission</span>`;

  document.getElementById("btn-pdf").href = API.url(`/api/report/${data.evidence_id}/pdf`);
  document.getElementById("btn-json").href = API.url(`/api/report/${data.evidence_id}/json`);

  // Verdict Banner
  const banner = document.getElementById("verdict-banner");
  const outcome = data.outcome || "Insufficient Evidence";
  if (outcome === "Potential Manipulation") {
    banner.classList.add("fake");
    document.getElementById("verdict-text").textContent = "⚠️ POTENTIAL MANIPULATION";
  } else if (outcome === "No Strong Indication") {
    banner.classList.add("real");
    document.getElementById("verdict-text").textContent = "✅ NO STRONG INDICATION OF MANIPULATION";
  } else {
    banner.classList.add("warn");
    document.getElementById("verdict-text").textContent = "⚠️ INSUFFICIENT EVIDENCE";
  }
  document.getElementById("verdict-sub").textContent =
    `Confidence: ${(data.confidence * 100).toFixed(1)}% · Processed in ${data.analysis_time_seconds}s`;
  document.getElementById("verdict-score").textContent = `${(data.overall_fake_probability * 100).toFixed(1)}%`;

  // KPIs
  const mods = data.modality_scores || {};
  const fmt = (v) => (v == null ? "N/A" : `${(v * 100).toFixed(1)}%`);
  document.getElementById("kpi-visual").textContent = fmt(mods.visual);
  const visualCard = document.getElementById("kpi-visual").parentElement;
  if (mods.effnet_faceswap != null || mods.ai_diffusion != null) {
    visualCard.querySelector(".kpi-label").innerHTML =
      `Visual (EffNet: ${fmt(mods.effnet_faceswap)} · AI-Gen: ${fmt(mods.ai_diffusion)})`;
  }
  document.getElementById("kpi-spectral").textContent = fmt(mods.spectral);
  document.getElementById("kpi-pose").textContent = fmt(mods.pose);
  document.getElementById("kpi-audio").textContent = fmt(mods.audio);
  document.getElementById("kpi-faces").textContent = `${data.faces_detected} / ${data.frames_analyzed}`;

  // Timeline Chart
  const frameScores = data.frame_scores || [];
  const frameTimestamps = data.frame_timestamps || [];
  const denseTimeline = frameScores.length > 80;
  new Chart(document.getElementById("timeline-chart"), {
    type: "line",
    data: {
      labels: frameScores.map((_, i) =>
        frameTimestamps[i] != null && data.media_type === "video" ? `${frameTimestamps[i]}s` : `F${i + 1}`
      ),
      datasets: [
        {
          label: "Manipulation Probability (%)",
          data: frameScores.map((s) => +(s * 100).toFixed(1)),
          borderColor: "#6366f1",
          backgroundColor: "rgba(99, 102, 241, 0.15)",
          fill: true,
          tension: 0.25,
          pointBackgroundColor: frameScores.map((s) => (s >= 0.5 ? "#ef4444" : "#10b981")),
          pointRadius: denseTimeline ? 0 : 4,
          pointHoverRadius: 5,
        },
      ],
    },
    options: {
      scales: {
        y: { min: 0, max: 100, grid: { color: "rgba(148,163,184,0.1)" }, ticks: { color: "#94a3b8" } },
        x: { grid: { display: false }, ticks: { color: "#94a3b8" } },
      },
      plugins: { legend: { labels: { color: "#e2e8f0" } } },
    },
  });

  // Radar Chart
  new Chart(document.getElementById("radar-chart"), {
    type: "radar",
    data: {
      labels: ["Visual Forensics", "Spectral (2D FFT)", "Pose Dynamics", "Audio & Lip-Sync"],
      datasets: [
        {
          label: "Anomaly Score (%)",
          data: [
            (mods.visual || 0) * 100,
            (mods.spectral || 0) * 100,
            (mods.pose || 0) * 100,
            (mods.audio || 0) * 100,
          ],
          backgroundColor: "rgba(6, 182, 212, 0.2)",
          borderColor: "#06b6d4",
          pointBackgroundColor: "#6366f1",
        },
      ],
    },
    options: {
      scales: {
        r: {
          min: 0,
          max: 100,
          grid: { color: "rgba(148,163,184,0.15)" },
          angleLines: { color: "rgba(148,163,184,0.15)" },
          pointLabels: { color: "#cbd5e1", font: { size: 11 } },
          ticks: { display: false },
        },
      },
      plugins: { legend: { labels: { color: "#e2e8f0" } } },
    },
  });

  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(btn.dataset.tab).classList.add("active");
    });
  });

  // Tab 1: Visual & Grad-CAM
  const visualGrid = document.getElementById("visual-grid");
  const faces = data.face_artifacts || [];
  const heatmaps = data.heatmap_artifacts || [];
  if (!faces.length) {
    visualGrid.innerHTML = `<p style="color:var(--text-muted);">No faces detected in sampled frames.</p>`;
  } else {
    visualGrid.innerHTML = faces
      .map((f, idx) => {
        const hm = heatmaps[idx];
        return `
          <div class="artifact-card">
            <img src="${API.url(f.url)}" alt="Face ${f.frame_idx}" />
            <div class="artifact-meta">
              <span>Face · Frame ${f.frame_idx}</span>
              <span class="mono" style="color:${f.score >= 0.5 ? "var(--status-fake)" : "var(--status-real)"}">${(f.score * 100).toFixed(1)}%</span>
            </div>
          </div>
          ${
            hm
              ? `<div class="artifact-card">
                  <img src="${API.url(hm.url)}" alt="Grad-CAM ${hm.frame_idx}" />
                  <div class="artifact-meta">
                    <span>Grad-CAM · Frame ${hm.frame_idx}</span>
                    <span class="mono">XAI</span>
                  </div>
                </div>`
              : ""
          }
        `;
      })
      .join("");
  }

  // Tab 2: 2D FFT
  const fft = data.fft_analysis || {};
  const fftGrid = document.getElementById("fft-grid");
  if (fft.artifacts && fft.artifacts.length) {
    fftGrid.innerHTML = fft.artifacts
      .map(
        (a) => `
        <div class="artifact-card">
          <img src="${API.url(a.url)}" alt="FFT ${a.frame_idx}" />
          <div class="artifact-meta">
            <span>2D FFT · Frame ${a.frame_idx}</span>
            <span class="mono">${(a.spectral_anomaly_score * 100).toFixed(1)}%</span>
          </div>
        </div>`
      )
      .join("");
  } else {
    fftGrid.innerHTML = `<p style="color:var(--text-muted);">No FFT spectra generated.</p>`;
  }

  if (fft.summary && fft.summary.radial_profile) {
    new Chart(document.getElementById("fft-chart"), {
      type: "bar",
      data: {
        labels: fft.summary.radial_profile.map((_, i) => `R${i + 1}`),
        datasets: [
          {
            label: "Radial Spectral Energy",
            data: fft.summary.radial_profile,
            backgroundColor: "rgba(99, 102, 241, 0.65)",
            borderRadius: 4,
          },
        ],
      },
      options: {
        scales: {
          y: { grid: { color: "rgba(148,163,184,0.1)" }, ticks: { color: "#94a3b8" } },
          x: { grid: { display: false }, ticks: { color: "#94a3b8" } },
        },
        plugins: { legend: { labels: { color: "#e2e8f0" } } },
      },
    });
  }

  // Tab 3: Whole-Body Pose + Interactive Canvas Skeleton
  const pose = data.pose_analysis || {};
  const poseMetrics = document.getElementById("pose-metrics");
  if (!pose.available) {
    poseMetrics.innerHTML = `<p style="color:var(--text-secondary);">Whole-body pose landmarks were not detected above confidence threshold 0.4 (${pose.backend || "Unavailable"}).</p>`;
  } else {
    const cov = pose.coverage || {};
    const dyn = pose.dynamics || {};
    poseMetrics.innerHTML = `
      <div class="kpi-card" style="margin-bottom:0.85rem;">
        <div style="font-size:0.85rem; color:var(--text-secondary);">Pose Estimator</div>
        <div style="font-weight:700; font-size:1.05rem;">${pose.backend}</div>
        <div class="mono" style="font-size:0.82rem; color:var(--accent-cyan); margin-top:0.25rem;">
          Keypoint Coverage: ${cov.coverage_percent || 0}% (${cov.total_detected || 0}/${cov.total_expected || 0})
        </div>
      </div>
      <div class="grid-2" style="gap:0.75rem;">
        <div class="kpi-card">
          <div class="kpi-value">${dyn.jitter_index ?? 0}</div>
          <div class="kpi-label">Joint Jitter Index</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-value">${dyn.frozen_limb_score ?? 0}</div>
          <div class="kpi-label">Frozen Limb Score</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-value">${dyn.head_shoulder_sync ?? "—"}</div>
          <div class="kpi-label">Head-Shoulder Sync</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-value">${(dyn.flagged_joints || []).length}</div>
          <div class="kpi-label">Flagged Joints</div>
        </div>
      </div>
      ${
        dyn.flagged_joints && dyn.flagged_joints.length
          ? `<p style="margin-top:0.75rem; font-size:0.85rem; color:var(--status-warn);">Flagged joints: <span class="mono">${dyn.flagged_joints.join(", ")}</span></p>`
          : ""
      }
    `;

    // Animate skeleton on Canvas
    const skelFrames = (pose.skeleton_frames || []).filter((f) => f.detected);
    const edges = pose.edges || [];
    const canvas = document.getElementById("skeleton-canvas");
    const ctx = canvas.getContext("2d");
    let frameCursor = 0;
    let playing = false;
    let timer = null;

    function drawFrame(idx) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      if (!skelFrames.length) return;
      const f = skelFrames[idx % skelFrames.length];
      document.getElementById("pose-frame-label").textContent = `Frame ${f.frame_idx}`;
      const kps = f.keypoints;

      ctx.strokeStyle = "#06b6d4";
      ctx.lineWidth = 2.5;
      edges.forEach(([a, b]) => {
        if (kps[a] && kps[b] && kps[a][2] > 0.2 && kps[b][2] > 0.2) {
          ctx.beginPath();
          ctx.moveTo(kps[a][0] * canvas.width, kps[a][1] * canvas.height);
          ctx.lineTo(kps[b][0] * canvas.width, kps[b][1] * canvas.height);
          ctx.stroke();
        }
      });

      kps.forEach(([x, y, c]) => {
        if (c > 0.2) {
          ctx.fillStyle = c >= 0.4 ? "#6366f1" : "#f59e0b";
          ctx.beginPath();
          ctx.arc(x * canvas.width, y * canvas.height, 4.5, 0, Math.PI * 2);
          ctx.fill();
        }
      });
    }

    drawFrame(0);
    const playBtn = document.getElementById("pose-play");
    playBtn.addEventListener("click", () => {
      playing = !playing;
      playBtn.textContent = playing ? "⏸ Pause" : "▶ Play";
      if (playing) {
        timer = setInterval(() => {
          frameCursor = (frameCursor + 1) % Math.max(skelFrames.length, 1);
          drawFrame(frameCursor);
        }, 350);
      } else {
        clearInterval(timer);
      }
    });
  }

  // Tab 4: Audio & Lip-Sync
  const audio = data.audio_analysis || {};
  const audioContent = document.getElementById("audio-content");
  if (!audio.available) {
    audioContent.innerHTML = `<p style="color:var(--text-secondary);">Audio analysis unavailable: ${API.escapeHtml(audio.reason || "No speech/audio stream (image or silent/ambient video).")}</p>`;
  } else {
    const vFake = audio.voice_deepfake_score != null ? `${(audio.voice_deepfake_score * 100).toFixed(1)}%` : "N/A";
    const lipSync = audio.lip_sync_score != null ? `${(audio.lip_sync_score * 100).toFixed(1)}%` : "N/A";
    const audioRisk = audio.audio_anomaly_score != null ? `${(audio.audio_anomaly_score * 100).toFixed(1)}%` : "N/A";
    audioContent.innerHTML = `
      <div class="grid-5" style="margin-bottom:0.75rem;">
        <div class="kpi-card">
          <div class="kpi-value">${vFake}</div>
          <div class="kpi-label">Voice Clone (Wav2Vec2)</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-value">${lipSync}</div>
          <div class="kpi-label">Lip-Voice Sync</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-value">${audioRisk}</div>
          <div class="kpi-label">Audio Risk</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-value">${audio.best_lag_ms ?? 0}ms</div>
          <div class="kpi-label">Sync Lag Offset</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-value">${(audio.desync_segments || []).length}</div>
          <div class="kpi-label">Desync Windows</div>
        </div>
      </div>
      <p style="font-size:0.82rem; color:var(--text-muted); margin:0;">
        Lip-sync source: <span class="mono">${API.escapeHtml(audio.lip_sync_source || "mouth_roi")}</span> · Audio model: <span class="mono">${API.escapeHtml(audio.audio_model || "Acoustic")}</span> · Duration: ${audio.duration_seconds}s
      </p>
    `;
    new Chart(document.getElementById("audio-chart"), {
      type: "line",
      data: {
        labels: (audio.waveform || []).map((_, i) => i),
        datasets: [
          {
            label: "Speech Energy Envelope",
            data: audio.waveform || [],
            borderColor: "#10b981",
            backgroundColor: "rgba(16, 185, 129, 0.15)",
            fill: true,
            pointRadius: 0,
            tension: 0.25,
          },
        ],
      },
      options: {
        scales: {
          y: { grid: { color: "rgba(148,163,184,0.1)" }, ticks: { color: "#94a3b8" } },
          x: { display: false },
        },
        plugins: { legend: { labels: { color: "#e2e8f0" } } },
      },
    });
  }

  // Tab 5: Chain of Custody
  document.getElementById("custody-content").innerHTML = `
    <div class="grid-2" style="gap:1.25rem;">
      <div>
        <div class="kpi-label" style="margin-bottom:0.35rem;">Primary Evidence SHA-256</div>
        <div class="hash-box" style="margin-bottom:1rem;">${data.file_hash || "N/A"}</div>
        <div class="kpi-label" style="margin-bottom:0.35rem;">Report Integrity Digest (SHA-256)</div>
        <div class="hash-box">${data.report_hash || "N/A"}</div>
      </div>
      <div>
        <div class="kpi-label" style="margin-bottom:0.5rem;">Models &amp; Pipeline Metadata</div>
        <ul style="margin:0; padding-left:1.2rem; color:var(--text-secondary); font-size:0.88rem;">
          ${Object.entries(data.models_used || {})
            .map(([k, v]) => `<li><strong>${API.escapeHtml(k)}:</strong> ${API.escapeHtml(v)}</li>`)
            .join("")}
        </ul>
      </div>
    </div>
  `;
});
