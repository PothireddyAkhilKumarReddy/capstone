"""
PoseTrust — Audio Deepfake & Lip-Voice Synchronization Analyzer
Combines:
  1. Pretrained Wav2Vec2 Audio Deepfake Classifier (detects cloned / TTS / synthesized speech)
  2. Lip-Voice Synchronization via lag-swept cross-correlation between
     16 kHz speech RMS energy and RTMW lip-aperture (MAR) / mouth-motion dynamics.
"""

import os
import subprocess
import tempfile
from typing import Any, Dict, List, Optional
import numpy as np

_audio_pipe = None
_AUDIO_MODEL_ID = "mo-thecreator/Deepfake-audio-detection"


def _get_audio_pipeline():
    global _audio_pipe
    if _audio_pipe is not None:
        return _audio_pipe
    from transformers import pipeline

    _audio_pipe = pipeline("audio-classification", model=_AUDIO_MODEL_ID, device=-1)
    return _audio_pipe


def _predict_voice_deepfake(y: np.ndarray, sr: int = 16000) -> Optional[float]:
    """
    Score probability [0..1] that speech audio is AI-cloned/synthesized using Wav2Vec2.
    Evaluates up to 3 evenly-spaced 6-second chunks for long audio stability.
    """
    try:
        clf = _get_audio_pipeline()
        chunk_len = sr * 6
        if len(y) <= chunk_len:
            chunks = [y]
        else:
            starts = np.linspace(0, len(y) - chunk_len, 3, dtype=int)
            chunks = [y[s : s + chunk_len] for s in starts]

        fake_scores = []
        for ch in chunks:
            preds = clf({"array": ch.astype(np.float32), "sampling_rate": sr})
            sc = None
            for p in preds:
                lbl = str(p.get("label", "")).lower()
                if "fake" in lbl or "spoof" in lbl or "ai" in lbl:
                    sc = float(p["score"])
                    break
            if sc is None:
                for p in preds:
                    lbl = str(p.get("label", "")).lower()
                    if "real" in lbl or "bona" in lbl or "human" in lbl:
                        sc = 1.0 - float(p["score"])
                        break
            if sc is not None:
                fake_scores.append(sc)

        return round(float(np.max(fake_scores)), 4) if fake_scores else None
    except Exception as e:
        print(f"[PoseTrust] Wav2Vec2 audio deepfake check skipped: {e}")
        return None


def _extract_wav(video_path: str, out_wav: str) -> bool:
    """Extract mono 16kHz wav using ffmpeg or imageio_ffmpeg."""
    ffmpeg_bins = ["ffmpeg"]
    try:
        import imageio_ffmpeg
        ffmpeg_bins.insert(0, imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass

    for bin_path in ffmpeg_bins:
        try:
            cmd = [
                bin_path, "-y", "-i", video_path,
                "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", out_wav,
            ]
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=25)
            if proc.returncode == 0 and os.path.exists(out_wav) and os.path.getsize(out_wav) > 1024:
                return True
        except Exception:
            continue
    return False


def analyze_audio_and_sync(
    video_path: str,
    mouth_motion_scores: Optional[List[float]] = None,
    lip_mar_series: Optional[List[Optional[float]]] = None,
    fps: float = 30.0,
    spectrogram_out_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Analyze video audio track (Wav2Vec2 voice-clone detection + acoustic stats)
    and compute lag-swept lip-voice synchronization consistency.
    """
    tmp_fd, tmp_wav = tempfile.mkstemp(suffix=".wav")
    os.close(tmp_fd)
    try:
        extracted = _extract_wav(video_path, tmp_wav)
        if not extracted:
            return {
                "available": False,
                "reason": "No audio stream detected or ffmpeg unavailable",
                "audio_anomaly_score": None,
                "voice_deepfake_score": None,
                "lip_sync_score": None,
                "waveform": [],
                "desync_segments": [],
            }

        import librosa

        y, sr = librosa.load(tmp_wav, sr=16000, mono=True)
        if len(y) < 1600:
            return {
                "available": False,
                "reason": "Audio track too short for speech analysis",
                "audio_anomaly_score": None,
                "voice_deepfake_score": None,
                "lip_sync_score": None,
                "waveform": [],
                "desync_segments": [],
            }

        duration = len(y) / sr
        chunks = np.array_split(np.abs(y), min(100, len(y)))
        waveform = [round(float(np.mean(c)), 4) for c in chunks]

        # Require modulated speech energy before running Wav2Vec2 / lip-sync so quiet hums aren't flagged as fake speech
        rms = librosa.feature.rms(y=y)[0]
        flatness = librosa.feature.spectral_flatness(y=y)[0]
        flatness_mean = float(np.mean(flatness))
        rms_peak = float(np.max(rms)) if len(rms) else 0.0
        rms_dynamic = float(np.percentile(rms, 90) - np.percentile(rms, 10)) if len(rms) else 0.0
        has_speech_energy = rms_peak > 0.015 and rms_dynamic > 0.005

        if not has_speech_energy:
            return {
                "available": False,
                "reason": "No active speech detected (silent or low-energy ambient track)",
                "duration_seconds": round(duration, 2),
                "sample_rate": sr,
                "audio_anomaly_score": None,
                "voice_deepfake_score": None,
                "lip_sync_score": None,
                "waveform": waveform,
                "has_spectrogram": False,
                "desync_segments": [],
            }

        # Generate visual Mel-Spectrogram heatmap PNG only for active speech tracks
        spectrogram_saved = False
        if spectrogram_out_path:
            try:
                import cv2
                mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64, fmax=min(8000, sr // 2))
                mel_db = librosa.power_to_db(mel, ref=np.max)
                mel_norm = cv2.normalize(mel_db, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                mel_flip = np.flipud(mel_norm)
                mel_color = cv2.applyColorMap(mel_flip, cv2.COLORMAP_INFERNO)
                mel_resized = cv2.resize(mel_color, (640, 200), interpolation=cv2.INTER_LINEAR)
                Path_out = os.path.dirname(spectrogram_out_path)
                if Path_out:
                    os.makedirs(Path_out, exist_ok=True)
                spectrogram_saved = bool(cv2.imwrite(spectrogram_out_path, mel_resized))
            except Exception:
                spectrogram_saved = False

        voice_fake_score = _predict_voice_deepfake(y, sr)

        # Prefer RTMW geometric lip-aperture delta (MAR velocity) when available; fallback to mouth pixel motion
        sync_signal: Optional[np.ndarray] = None
        sync_source = "mouth_roi_flow"
        if lip_mar_series and sum(1 for v in lip_mar_series if v is not None) >= 5:
            valid_idx = np.array([i for i, v in enumerate(lip_mar_series) if v is not None], dtype=np.float32)
            valid_vals = np.array([float(lip_mar_series[int(i)]) for i in valid_idx], dtype=np.float32)
            # Linearly interpolate across non-detected or pose-sampled frames instead of step-holding 0.0
            mar_arr = np.interp(
                np.arange(len(lip_mar_series), dtype=np.float32),
                valid_idx,
                valid_vals,
            ).astype(np.float32)
            mar_vel = np.abs(np.diff(mar_arr, prepend=mar_arr[0]))
            sync_signal = 0.5 * (mar_arr - np.min(mar_arr)) + 0.5 * mar_vel
            sync_source = "RTMW_20pt_lip_landmarks"
        elif mouth_motion_scores and len(mouth_motion_scores) >= 4:
            sync_signal = np.array(mouth_motion_scores, dtype=np.float32)

        lip_sync_score = None
        best_lag_frames = 0
        desync_segments = []

        if sync_signal is not None and len(sync_signal) >= 4:
            n = len(sync_signal)
            rms_resampled = np.interp(
                np.linspace(0, len(rms) - 1, n),
                np.arange(len(rms)),
                rms,
            )

            lip_sync_score = 0.85
            best_corr = -1.0
            # Search +/-250ms based on actual FPS (never less than 3 frames) so 5 FPS MAR
            # sampling phase jitter and minor codec A/V shifts are not falsely penalized.
            max_lag = max(3, min(8, int(round(max(fps, 12.0) * 0.25)), n // 3))
            if np.std(rms_resampled) > 1e-5 and np.std(sync_signal) > 1e-5:
                for lag in range(-max_lag, max_lag + 1):
                    if lag == 0:
                        a, b = rms_resampled, sync_signal
                    elif lag > 0:
                        a, b = rms_resampled[lag:], sync_signal[:-lag]
                    else:
                        a, b = rms_resampled[:lag], sync_signal[-lag:]
                    if len(a) >= 3 and np.std(a) > 1e-5 and np.std(b) > 1e-5:
                        c = float(np.corrcoef(a, b)[0, 1])
                        if c > best_corr:
                            best_corr = c
                            best_lag_frames = lag
                if best_corr < -0.99:
                    best_corr = float(np.corrcoef(rms_resampled, sync_signal)[0, 1])
                lag_ms_abs = (abs(best_lag_frames) / max(fps, 1.0)) * 1000.0
                # Only penalize true dubbing offsets (>150ms), not sub-150ms codec/stride jitter
                lag_penalty = min(max(lag_ms_abs - 150.0, 0.0) / 1000.0 * 0.8, 0.25)
                lip_sync_score = float(np.clip(((best_corr + 1.0) / 2.0) - lag_penalty, 0.05, 0.98))

            rms_norm = rms_resampled / (np.max(rms_resampled) + 1e-6)
            m_norm = sync_signal / (np.max(sync_signal) + 1e-6)
            for idx in range(n):
                if rms_norm[idx] > 0.25 and abs(float(rms_norm[idx] - m_norm[idx])) > 0.55:
                    t_sec = round((idx / max(n - 1, 1)) * duration, 2)
                    desync_segments.append({"frame_idx": idx + 1, "time_sec": t_sec})

        # Combine Wav2Vec2 synthetic-voice probability + lip-sync mismatch
        desync_risk = (1.0 - lip_sync_score) if lip_sync_score is not None else None
        if voice_fake_score is not None and desync_risk is not None:
            audio_anomaly = float(np.clip(0.65 * voice_fake_score + 0.35 * desync_risk, 0.02, 0.99))
        elif voice_fake_score is not None:
            audio_anomaly = float(np.clip(voice_fake_score, 0.02, 0.99))
        elif desync_risk is not None:
            audio_anomaly = float(np.clip(0.75 * desync_risk + 0.25 * min(flatness_mean * 3.0, 1.0), 0.05, 0.95))
        else:
            audio_anomaly = None

        return {
            "available": audio_anomaly is not None,
            "duration_seconds": round(duration, 2),
            "sample_rate": sr,
            "audio_model": _AUDIO_MODEL_ID if voice_fake_score is not None else "Acoustic + Lip-Sync",
            "voice_deepfake_score": voice_fake_score,
            "audio_anomaly_score": round(audio_anomaly, 4) if audio_anomaly is not None else None,
            "lip_sync_score": round(lip_sync_score, 4) if lip_sync_score is not None else None,
            "lip_sync_source": sync_source,
            "best_lag_ms": round((best_lag_frames / max(fps, 1.0)) * 1000.0, 1),
            "spectral_flatness": round(flatness_mean, 4),
            "waveform": waveform,
            "has_spectrogram": spectrogram_saved,
            "desync_segments": desync_segments[:15],
        }

    except Exception as e:
        return {
            "available": False,
            "reason": str(e),
            "audio_anomaly_score": None,
            "voice_deepfake_score": None,
            "lip_sync_score": None,
            "waveform": [],
            "desync_segments": [],
        }
    finally:
        if os.path.exists(tmp_wav):
            try:
                os.remove(tmp_wav)
            except Exception:
                pass
