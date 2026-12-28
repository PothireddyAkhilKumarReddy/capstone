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
    ? `<span class="badge badge-warn">🟡 Duplicate of ${API.escapeHtml(data.duplicate_of)}</span>`
    : `<span class="badge badge-real">🟢 Unique Submission</span>`;

  document.getElementById("btn-pdf").href = API.url(`/api/report/${data.evidence_id}/pdf`);
  document.getElementById("btn-json").href = API.url(`/api/report/${data.evidence_id}/json`);

  // Verdict Banner & Verdict-Reactive Aurora
  const banner = document.getElementById("verdict-banner");
  const outcome = data.outcome || "Insufficient Evidence";
  if (outcome === "Potential Manipulation") {
    banner.classList.add("fake");
    document.body.setAttribute("data-verdict", "fake");
    document.getElementById("verdict-text").textContent = "⚠️ POTENTIAL MANIPULATION";
  } else if (outcome === "No Strong Indication") {
    banner.classList.add("real");
    document.body.setAttribute("data-verdict", "real");
    document.getElementById("verdict-text").textContent = "✅ NO STRONG INDICATION OF MANIPULATION";
  } else if (outcome === "Inconclusive / Degraded Quality") {
    banner.classList.add("warn");
    document.body.setAttribute("data-verdict", "warn");
    document.getElementById("verdict-text").textContent = "⚠️ INCONCLUSIVE / DEGRADED QUALITY";
  } else {
    banner.classList.add("warn");
    document.body.setAttribute("data-verdict", "warn");
    document.getElementById("verdict-text").textContent = "⚠️ INSUFFICIENT EVIDENCE";
  }
  document.getElementById("verdict-sub").textContent =
    `Confidence: ${(data.confidence * 100).toFixed(1)}% · Processed in ${data.analysis_time_seconds}s`;
  document.getElementById("verdict-score").textContent = `${(data.overall_fake_probability * 100).toFixed(1)}%`;

  // Degraded / Safe-Mode & Uncertainty Warnings (NT-1 / NT-2 / NT-4)
  const degradedEl = document.getElementById("degraded-banner");
  const dReasons = data.degraded_reasons || [];
  const uFlags = data.uncertainty_flags || [];
  if (data.degraded_mode || dReasons.length || uFlags.length) {
    const parts = [];
    if (dReasons.length) {
      parts.push(`<strong>Degraded / Safe Mode Active:</strong> ${dReasons.map((r) => API.escapeHtml(r)).join(" · ")}`);
    }
    if (uFlags.length) {
      parts.push(`<strong>Uncertainty Flags:</strong> <span class="mono">${uFlags.map((u) => API.escapeHtml(u)).join(", ")}</span>`);
    }
    degradedEl.innerHTML = parts.join("<br />");
    degradedEl.style.display = "block";
  }

  // Frame Quality Strip (Slides 5 & 13)
  const qm = data.quality_metrics;
  const qStrip = document.getElementById("quality-strip");
  if (qm) {
    qStrip.innerHTML = `<strong>Quality Checks:</strong> Mean Sharpness <span class="mono">${qm.mean_sharpness ?? "—"}</span> · Face Coverage <span class="mono">${qm.face_coverage_pct ?? 0}%</span> · Low-Res <span class="mono">${qm.low_res_frames ?? 0}</span> · Blurry <span class="mono">${qm.blurry_frames ?? 0}</span> · Multi-Face <span class="mono">${qm.multi_face_frames ?? 0}</span> · No-Face <span class="mono">${qm.no_face_frames ?? 0}</span>`;
    qStrip.style.display = "block";
  }

  // KPIs
  const mods = data.modality_scores || {};
  const fmt = (v) => (v == null ? "N/A" : `${(v * 100).toFixed(1)}%`);
  document.getElementById("kpi-visual").textContent = fmt(mods.visual);
  const visualCard = document.getElementById("kpi-visual").parentElement;
  if (mods.effnet_faceswap != null || mods.ai_diffusion != null || mods.vit_fft_fusion != null) {
    const parts = [];
    if (mods.effnet_faceswap != null) parts.push(`EffNet: ${fmt(mods.effnet_faceswap)}`);
    if (mods.ai_diffusion != null) parts.push(`AI-Gen: ${fmt(mods.ai_diffusion)}`);
    if (mods.vit_fft_fusion != null) parts.push(`ViT+FFT: ${fmt(mods.vit_fft_fusion)}`);
    visualCard.querySelector(".kpi-label").textContent = `Visual (${parts.join(" · ")})`;
  }
  document.getElementById("kpi-spectral").textContent = fmt(mods.spectral);
  document.getElementById("kpi-pose").textContent = fmt(mods.pose);
  document.getElementById("kpi-audio").textContent = fmt(mods.audio);
  document.getElementById("kpi-faces").textContent = `${data.faces_detected} / ${data.frames_analyzed}`;

  // Theme-aware chart registry
  const activeCharts = [];
  const ct = getChartTheme();

  // Interactive Video Seek Player (for video evidence)
  const vidWrap = document.getElementById("timeline-video-wrap");
  const vidPlayer = document.getElementById("evidence-video-player");
  const seekHint = document.getElementById("timeline-seek-hint");
  const chipsEl = document.getElementById("interval-chips");
  const seekTo = (sec) => {
    if (!vidPlayer || data.media_type !== "video") return;
    const t = Math.max(0, Number(sec) || 0);
    vidPlayer.currentTime = t;
    vidPlayer.play().catch(() => {});
  };
  if (data.media_type === "video" && data.media_url && vidWrap && vidPlayer) {
    vidPlayer.src = API.url(data.media_url);
    vidWrap.style.display = "block";
    if (seekHint) seekHint.style.display = "inline";
    const intervals = data.suspicious_intervals || [];
    if (intervals.length && chipsEl) {
      chipsEl.innerHTML = intervals
        .slice(0, 6)
        .map(
          (iv) =>
            `<button type="button" class="interval-chip mono" data-sec="${Number(iv.start_sec) || 0}">⚠ ${Number(iv.start_sec).toFixed(1)}s–${Number(iv.end_sec).toFixed(1)}s (${(iv.peak_score * 100).toFixed(0)}%)</button>`
        )
        .join("");
      chipsEl.querySelectorAll(".interval-chip").forEach((ch) => {
        ch.addEventListener("click", () => seekTo(ch.dataset.sec));
      });
    }
  }

  // Timeline Chart
  const frameScores = data.frame_scores || [];
  const frameTimestamps = data.frame_timestamps || [];
  const denseTimeline = frameScores.length > 80;
  activeCharts.push(new Chart(document.getElementById("timeline-chart"), {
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
          tension: denseTimeline ? 0 : 0.25,
          borderWidth: denseTimeline ? 1.75 : 2,
          pointBackgroundColor: frameScores.map((s) => (s >= 0.5 ? "#ef4444" : "#10b981")),
          pointRadius: denseTimeline ? 0 : 4,
          pointHoverRadius: 5,
        },
      ],
    },
    options: {
      animation: denseTimeline ? false : { duration: 250 },
      onClick: (_, elements) => {
        if (elements && elements.length && data.media_type === "video") {
          const i = elements[0].index;
          if (frameTimestamps[i] != null) seekTo(frameTimestamps[i]);
        }
      },
      scales: {
        y: { min: 0, max: 100, grid: { color: ct.grid }, ticks: { color: ct.ticks } },
        x: { grid: { display: false }, ticks: { color: ct.ticks } },
      },
      plugins: { legend: { labels: { color: ct.legend } } },
    },
  }));

  // Radar Chart
  const radarLabel = (name, val) => (val == null ? `${name} (N/A)` : name);
  const radarChart = new Chart(document.getElementById("radar-chart"), {
    type: "radar",
    data: {
      labels: [
        radarLabel("Visual Forensics", mods.visual),
        radarLabel("Spectral (2D FFT)", mods.spectral),
        radarLabel("Pose Dynamics", mods.pose),
        radarLabel("Audio & Lip-Sync", mods.audio),
      ],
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
          grid: { color: ct.grid },
          angleLines: { color: ct.grid },
          pointLabels: { color: ct.pointLabels, font: { size: 11 } },
          ticks: { display: false },
        },
      },
      plugins: { legend: { labels: { color: ct.legend } } },
    },
  });
  activeCharts.push(radarChart);

  // Reusable Draggable Before / After Glass Slider
  function mountCompareSlider(targetEl, beforeUrl, afterUrl, beforeLabel, afterLabel, wide = false) {
    if (!targetEl || !beforeUrl || !afterUrl) return;
    targetEl.innerHTML = `
      <div class="compare-slider-wrap">
        <div class="compare-slider ${wide ? "wide" : ""}">
          <img src="${API.url(beforeUrl)}" alt="${API.escapeHtml(beforeLabel)}" draggable="false" />
          <img src="${API.url(afterUrl)}" class="compare-after" alt="${API.escapeHtml(afterLabel)}" draggable="false" />
          <div class="compare-divider"></div>
          <div class="compare-handle">⇄</div>
          <span class="compare-tag left">${API.escapeHtml(beforeLabel)}</span>
          <span class="compare-tag right">${API.escapeHtml(afterLabel)}</span>
        </div>
        <div class="compare-hint">← Drag handle to compare before &amp; after →</div>
      </div>
    `;
    const slider = targetEl.querySelector(".compare-slider");
    const afterImg = targetEl.querySelector(".compare-after");
    const divider = targetEl.querySelector(".compare-divider");
    const handle = targetEl.querySelector(".compare-handle");
    let dragging = false;
    const setPct = (clientX) => {
      const rect = slider.getBoundingClientRect();
      const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / Math.max(rect.width, 1)) * 100));
      afterImg.style.clipPath = `inset(0 0 0 ${pct}%)`;
      divider.style.left = `${pct}%`;
      handle.style.left = `${pct}%`;
    };
    slider.addEventListener("pointerdown", (e) => {
      dragging = true;
      slider.setPointerCapture(e.pointerId);
      setPct(e.clientX);
    });
    slider.addEventListener("pointermove", (e) => {
      if (dragging) setPct(e.clientX);
    });
    const stop = () => { dragging = false; };
    slider.addEventListener("pointerup", stop);
    slider.addEventListener("pointercancel", stop);
  }

  // Tabs with Sliding Frosted Active Pill
  const tabsBar = document.querySelector(".tabs");
  const moveTabPill = typeof attachSlidingPill === "function"
    ? attachSlidingPill(tabsBar, ".tab-btn", ".tab-btn.active")
    : null;
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(btn.dataset.tab).classList.add("active");
      if (moveTabPill) moveTabPill(btn);
    });
  });

  // Tab 1: Visual & 3-Panel Grad-CAM (Before/After Slider + All Flagged Crops)
  const visualGrid = document.getElementById("visual-grid");
  const faces = data.face_artifacts || [];
  const heatmaps = data.heatmap_artifacts || [];
  if (faces.length && heatmaps.length) {
    let bestIdx = 0;
    faces.forEach((f, i) => { if ((f.score || 0) > (faces[bestIdx].score || 0)) bestIdx = i; });
    if (heatmaps[bestIdx] && heatmaps[bestIdx].url) {
      mountCompareSlider(
        document.getElementById("gradcam-slider-mount"),
        faces[bestIdx].url,
        heatmaps[bestIdx].url,
        `Original · F${faces[bestIdx].frame_idx}`,
        `Grad-CAM Overlay · ${(faces[bestIdx].score * 100).toFixed(1)}%`
      );
    }
  }
  if (!faces.length) {
    visualGrid.innerHTML = `<p style="color:var(--text-muted);">No faces detected in sampled frames.</p>`;
  } else {
    visualGrid.classList.add("visual-grid-3");
    visualGrid.innerHTML = faces
      .map((f, idx) => {
        const hm = heatmaps[idx];
        return `
          <div class="artifact-card">
            <img src="${API.url(f.url)}" alt="Face ${f.frame_idx}" loading="lazy" decoding="async" />
            <div class="artifact-meta">
              <span>Original · F${f.frame_idx}</span>
              <span class="mono" style="color:${f.score >= 0.5 ? "var(--status-fake)" : "var(--status-real)"}">${(f.score * 100).toFixed(1)}%</span>
            </div>
          </div>
          ${
            hm && hm.raw_url
              ? `<div class="artifact-card">
                  <img src="${API.url(hm.raw_url)}" alt="Heatmap ${hm.frame_idx}" loading="lazy" decoding="async" />
                  <div class="artifact-meta">
                    <span>Raw Activation Map · F${hm.frame_idx}</span>
                    <span class="mono">Logit C1</span>
                  </div>
                </div>`
              : `<div class="artifact-card" style="display:grid;place-items:center;min-height:180px;color:var(--text-muted);font-size:0.82rem;">No raw map</div>`
          }
          ${
            hm
              ? `<div class="artifact-card">
                  <img src="${API.url(hm.url)}" alt="Grad-CAM ${hm.frame_idx}" loading="lazy" decoding="async" />
                  <div class="artifact-meta">
                    <span>Overlay · F${hm.frame_idx}</span>
                    <a href="${API.url(hm.url)}" download="gradcam_frame_${hm.frame_idx}.png" style="color:var(--accent-indigo);font-weight:600;">⬇ PNG</a>
                  </div>
                </div>`
              : `<div class="artifact-card" style="display:grid;place-items:center;min-height:180px;color:var(--text-muted);font-size:0.82rem;">No overlay</div>`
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
          <img src="${API.url(a.url)}" alt="FFT ${a.frame_idx}" loading="lazy" decoding="async" />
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
    activeCharts.push(new Chart(document.getElementById("fft-chart"), {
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
          y: { grid: { color: ct.grid }, ticks: { color: ct.ticks } },
          x: { grid: { display: false }, ticks: { color: ct.ticks } },
        },
        plugins: { legend: { labels: { color: ct.legend } } },
      },
    }));
  }

  // Tab 3: Whole-Body Pose + Interactive Canvas Skeleton
  const pose = data.pose_analysis || {};
  const poseMetrics = document.getElementById("pose-metrics");
  if (!pose.available) {
    poseMetrics.innerHTML = `<p style="color:var(--text-secondary);">Whole-body pose landmarks were not detected above confidence threshold 0.4 (${API.escapeHtml(pose.backend || "Unavailable")}).</p>`;
  } else {
    if (pose.orig_url && pose.overlay_url && pose.skeleton_url) {
      const pWrap = document.getElementById("pose-panels-wrap");
      const pGrid = document.getElementById("pose-panels-grid");
      pGrid.classList.add("pose-panels-grid");
      pGrid.innerHTML = `
        <div class="artifact-card">
          <img src="${API.url(pose.orig_url)}" alt="Original pose frame" loading="lazy" decoding="async" />
          <div class="artifact-meta"><span>Original Frame</span><span class="mono">F${pose.frame_idx || ""}</span></div>
        </div>
        <div class="artifact-card">
          <img src="${API.url(pose.overlay_url)}" alt="Skeleton overlay" loading="lazy" decoding="async" />
          <div class="artifact-meta"><span>Skeleton Overlay</span><span class="mono">133-KP</span></div>
        </div>
        <div class="artifact-card">
          <img src="${API.url(pose.skeleton_url)}" alt="Skeleton representation" loading="lazy" decoding="async" />
          <div class="artifact-meta"><span>Skeleton Only</span><span class="mono">≥0.4</span></div>
        </div>
      `;
      document.getElementById("btn-pose-png").href = API.url(pose.overlay_url);
      if (pose.json_url) {
        document.getElementById("btn-pose-json").href = API.url(pose.json_url);
      } else {
        document.getElementById("btn-pose-json").style.display = "none";
      }
      pWrap.style.display = "block";
      mountCompareSlider(
        document.getElementById("pose-slider-mount"),
        pose.orig_url,
        pose.overlay_url,
        `Original Frame · F${pose.frame_idx || ""}`,
        "133-KP Skeleton Overlay",
        true
      );
    }
    const cov = pose.coverage || {};
    const dyn = pose.dynamics || {};
    poseMetrics.innerHTML = `
      <div class="kpi-card" style="margin-bottom:0.85rem;">
        <div style="font-size:0.85rem; color:var(--text-secondary);">Pose Estimator</div>
        <div style="font-weight:700; font-size:1.05rem;">${API.escapeHtml(pose.backend || "Unavailable")}</div>
        <div class="mono" style="font-size:0.82rem; color:var(--accent-cyan); margin-top:0.25rem;">
          Keypoint Coverage: ${cov.coverage_percent || 0}% (${cov.total_detected || 0}/${cov.total_expected || 0})
        </div>
        ${dyn.scoring_mode ? `<div style="font-size:0.78rem; color:var(--text-secondary); margin-top:0.2rem;">Scoring: <span class="mono">${API.escapeHtml(dyn.scoring_mode)}</span></div>` : ""}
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
          ? `<p style="margin-top:0.75rem; font-size:0.85rem; color:var(--status-warn);">Flagged joints: <span class="mono">${dyn.flagged_joints.map((j) => API.escapeHtml(j)).join(", ")}</span></p>`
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
  const audioCanvas = document.getElementById("audio-chart");
  if (!audio.available) {
    if (audioCanvas) audioCanvas.style.display = "none";
    audioContent.innerHTML = `<p style="color:var(--text-secondary); margin:0;">Audio analysis unavailable: ${API.escapeHtml(audio.reason || "No speech/audio stream (image or silent/ambient video).")}</p>`;
  } else {
    if (audioCanvas) audioCanvas.style.display = "block";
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
      ${
        audio.spectrogram_url
          ? `<div style="margin-top:0.85rem;">
               <div class="kpi-label" style="margin-bottom:0.25rem;">Mel-Spectrogram Heatmap (64-band, 0–8 kHz)</div>
               <img src="${API.url(audio.spectrogram_url)}" alt="Audio Mel-Spectrogram" class="spectrogram-img" loading="lazy" decoding="async" />
             </div>`
          : ""
      }
    `;
    activeCharts.push(new Chart(document.getElementById("audio-chart"), {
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
          y: { grid: { color: ct.grid }, ticks: { color: ct.ticks } },
          x: { display: false },
        },
        plugins: { legend: { labels: { color: ct.legend } } },
      },
    }));
  }

  window.addEventListener("posetrust:themechange", () => {
    const t = getChartTheme();
    activeCharts.forEach((ch) => {
      if (ch.options.scales.y) {
        ch.options.scales.y.grid.color = t.grid;
        ch.options.scales.y.ticks.color = t.ticks;
      }
      if (ch.options.scales.x && ch.options.scales.x.ticks) {
        ch.options.scales.x.ticks.color = t.ticks;
      }
      if (ch.options.scales.r) {
        ch.options.scales.r.grid.color = t.grid;
        ch.options.scales.r.angleLines.color = t.grid;
        ch.options.scales.r.pointLabels.color = t.pointLabels;
      }
      ch.options.plugins.legend.labels.color = t.legend;
      ch.resize();
      ch.update("none");
    });
  });

  // Tab 5: Chain of Custody + EXIF / C2PA Supporting Metadata
  const meta = data.metadata_info || {};
  const metaRows = [];
  if (meta.format) metaRows.push(`<li><strong>Format:</strong> <span class="mono">${API.escapeHtml(meta.format)}</span></li>`);
  if (meta.camera_make || meta.camera_model) metaRows.push(`<li><strong>Camera:</strong> ${API.escapeHtml([meta.camera_make, meta.camera_model].filter(Boolean).join(" "))}</li>`);
  if (meta.software) metaRows.push(`<li><strong>Software Tag:</strong> ${API.escapeHtml(meta.software)}</li>`);
  if (meta.datetime_original) metaRows.push(`<li><strong>Captured:</strong> <span class="mono">${API.escapeHtml(meta.datetime_original)}</span></li>`);
  metaRows.push(`<li><strong>EXIF Present:</strong> ${meta.has_exif ? "Yes" : "No (stripped or absent)"}</li>`);
  metaRows.push(`<li><strong>C2PA / JUMBF Marker:</strong> ${meta.has_c2pa_marker ? `<span class="badge badge-warn">Detected</span>` : "None found"}</li>`);
  if (meta.ai_marker_hits && meta.ai_marker_hits.length) {
    metaRows.push(`<li><strong>AI-Keyword Hints:</strong> <span class="mono">${meta.ai_marker_hits.map((h) => API.escapeHtml(h)).join(", ")}</span></li>`);
  }

  document.getElementById("custody-content").innerHTML = `
    <div class="grid-2" style="gap:1.25rem;">
      <div>
        <div class="kpi-label" style="margin-bottom:0.35rem;">Primary Evidence SHA-256 <span class="hash-hint">(click to copy)</span></div>
        <div class="hash-box" style="margin-bottom:1rem;" title="Click to copy SHA-256">${API.escapeHtml(data.file_hash || "N/A")}</div>
        <div class="kpi-label" style="margin-bottom:0.35rem;">Report Integrity Digest (SHA-256) <span class="hash-hint">(click to copy)</span></div>
        <div class="hash-box" style="margin-bottom:1rem;" title="Click to copy SHA-256">${API.escapeHtml(data.report_hash || "N/A")}</div>
        <div class="kpi-label" style="margin-bottom:0.4rem;">Supporting EXIF &amp; Provenance Metadata</div>
        <ul style="margin:0; padding-left:1.2rem; color:var(--text-secondary); font-size:0.86rem;">
          ${metaRows.join("")}
        </ul>
        <p style="font-size:0.78rem; color:var(--text-muted); margin:0.5rem 0 0;">
          ${API.escapeHtml(meta.note || "Supporting metadata only; social platforms routinely strip EXIF headers.")}
        </p>
      </div>
      <div>
        <div class="kpi-label" style="margin-bottom:0.5rem;">Models &amp; Pipeline Metadata</div>
        <ul style="margin:0; padding-left:1.2rem; color:var(--text-secondary); font-size:0.88rem;">
          ${Object.entries(data.models_used || {})
            .map(([k, v]) => `<li><strong>${API.escapeHtml(k)}:</strong> ${API.escapeHtml(typeof v === "object" && v !== null ? JSON.stringify(v) : v)}</li>`)
            .join("")}
        </ul>
      </div>
    </div>
  `;
});
