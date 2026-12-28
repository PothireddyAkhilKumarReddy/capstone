document.addEventListener("DOMContentLoaded", () => {
  initLayout("analyze");

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const evidenceCard = document.getElementById("evidence-card");
  const runBtn = document.getElementById("run-btn");
  const progressCard = document.getElementById("progress-card");
  const errorBox = document.getElementById("error-box");

  const optMode = document.getElementById("opt-mode");
  const optFps = document.getElementById("opt-fps");
  const fpsLabel = document.getElementById("fps-label");
  const fpsControl = document.getElementById("fps-control");
  const optFrames = document.getElementById("opt-frames");
  const framesLabel = document.getElementById("frames-label");
  const fixedControl = document.getElementById("fixed-control");
  const samplingHint = document.getElementById("sampling-hint");

  const hints = {
    all: "Inspects 100% of frames sequentially at any video length or FPS so brief manipulations are never missed.",
    auto: "Fast adaptive preview (~2 FPS short clips, ~1 FPS longer videos).",
    fps: "Samples frames uniformly at your selected frames-per-second rate across the whole video.",
    fixed: "Samples an exact number of evenly spaced frames regardless of video length.",
  };

  optMode.addEventListener("change", () => {
    const mode = optMode.value;
    samplingHint.textContent = hints[mode] || "";
    fpsControl.style.display = mode === "fps" ? "block" : "none";
    fixedControl.style.display = mode === "fixed" ? "block" : "none";
  });

  optFps.addEventListener("input", () => {
    fpsLabel.textContent = `${optFps.value} FPS`;
  });

  optFrames.addEventListener("input", () => {
    framesLabel.textContent = optFrames.value;
  });

  let currentEvidence = null;

  function showError(msg) {
    errorBox.textContent = msg;
    errorBox.style.display = "block";
  }
  function clearError() {
    errorBox.style.display = "none";
  }

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFile(e.dataTransfer.files[0]);
    }
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      handleFile(fileInput.files[0]);
    }
  });

  async function handleFile(file) {
    clearError();
    runBtn.disabled = true;
    runBtn.textContent = "⏳ Registering Evidence & Computing SHA-256...";

    try {
      const rec = await API.uploadEvidence(file);
      currentEvidence = rec;

      document.getElementById("ev-id").textContent = rec.evidence_id;
      document.getElementById("ev-name").textContent = rec.file_name;
      document.getElementById("ev-meta").textContent = `${rec.media_type.toUpperCase()} · ${rec.file_size_mb} MB`;
      document.getElementById("ev-hash").textContent = rec.sha256_hash;

      const dupEl = document.getElementById("ev-dup-badge");
      if (rec.is_duplicate) {
        dupEl.innerHTML = `<a href="results.html?id=${encodeURIComponent(rec.duplicate_of)}" class="badge badge-warn">🟡 Duplicate of ${API.escapeHtml(rec.duplicate_of)}</a>`;
      } else {
        dupEl.innerHTML = `<span class="badge badge-real">🟢 New Evidence</span>`;
      }

      const preview = document.getElementById("media-preview");
      const mediaUrl = API.escapeHtml(API.url(rec.media_url));
      if (rec.media_type === "video") {
        preview.innerHTML = `<video src="${mediaUrl}" controls style="width:100%; max-height:280px; display:block;"></video>`;
      } else {
        preview.innerHTML = `<img src="${mediaUrl}" alt="Preview" style="width:100%; max-height:280px; object-fit:contain; display:block;" />`;
      }

      evidenceCard.style.display = "block";
      runBtn.disabled = false;
      runBtn.textContent = "🚀 Run Forensic Analysis";
    } catch (err) {
      showError(err.message);
      runBtn.textContent = "🚀 Run Forensic Analysis";
    }
  }

  const stageOrder = [
    "frame_extraction",
    "visual_analysis",
    "pose_estimation",
    "audio_sync",
    "multimodal_fusion",
  ];

  function updateStages(currentStage, pct) {
    document.getElementById("progress-fill").style.width = `${pct}%`;
    document.getElementById("pct-label").textContent = `${pct}%`;

    const curIdx = stageOrder.indexOf(currentStage);
    document.querySelectorAll("#stage-list .stage-item").forEach((el) => {
      const st = el.getAttribute("data-stage");
      const idx = stageOrder.indexOf(st);
      el.classList.remove("active", "done");
      if (pct >= 100 || (curIdx !== -1 && idx < curIdx)) {
        el.classList.add("done");
      } else if (idx === curIdx) {
        el.classList.add("active");
      }
    });
  }

  runBtn.addEventListener("click", async () => {
    if (!currentEvidence) return;
    clearError();
    runBtn.disabled = true;
    progressCard.style.display = "block";
    updateStages("frame_extraction", 3);

    try {
      const options = {
        sampling_mode: optMode.value,
        target_fps: parseFloat(optFps.value),
        max_frames: parseInt(optFrames.value, 10),
        enable_ai_gen: document.getElementById("opt-aigen") ? document.getElementById("opt-aigen").checked : true,
        enable_gradcam: document.getElementById("opt-gradcam").checked,
        enable_fft: document.getElementById("opt-fft").checked,
        enable_pose: document.getElementById("opt-pose").checked,
        enable_audio: document.getElementById("opt-audio").checked,
        enable_vit: document.getElementById("opt-vit").checked,
      };

      const { job_id } = await API.startAnalysis(currentEvidence.evidence_id, options);
      let stopped = false;

      // Sequential polling avoids piling up overlapping HTTP requests while CPU inference runs
      async function pollNext() {
        if (stopped) return;
        try {
          const job = await API.pollJob(job_id);
          document.getElementById("progress-msg").textContent = job.message || "";
          updateStages(job.stage, job.progress || 0);

          if (job.status === "completed") {
            stopped = true;
            setTimeout(() => {
              window.location.href = `results.html?id=${encodeURIComponent(currentEvidence.evidence_id)}`;
            }, 300);
            return;
          }
          if (job.status === "failed") {
            stopped = true;
            showError(job.error || "Analysis failed.");
            runBtn.disabled = false;
            return;
          }
        } catch (err) {
          stopped = true;
          showError(err.message);
          runBtn.disabled = false;
          return;
        }
        setTimeout(pollNext, window.POSETRUST_CONFIG.POLL_INTERVAL_MS);
      }
      setTimeout(pollNext, window.POSETRUST_CONFIG.POLL_INTERVAL_MS);
    } catch (err) {
      showError(err.message);
      runBtn.disabled = false;
    }
  });
});
