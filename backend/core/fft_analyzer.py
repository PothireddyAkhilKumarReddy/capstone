"""
PoseTrust — 2D FFT Spectral Analysis Module
Implements the report's frequency-domain pipeline (Section 5.4, Table 5.7):
  - 128x128 grayscale conversion
  - Mean subtraction + 2D Hann windowing
  - 2D Fast Fourier Transform + Log-magnitude spectrum S(u, v) = log(1 + |F(u, v)|)
  - 312-dim spectral descriptor vector:
      32 radial frequency distribution
      12 angular frequency distribution
       4 frequency-band energy
       8 global spectral statistics
     256 pooled spectral representation (16x16 grid)
  - Generates a visualizable 2D spectrum PNG for the forensic dashboard.
"""

from typing import Dict, Tuple
import cv2
import numpy as np


def compute_fft_features(face_rgb: np.ndarray) -> Tuple[np.ndarray, Dict[str, float], np.ndarray]:
    """
    Compute 312-dim FFT spectral descriptors and a visual spectrum image.

    Args:
        face_rgb: RGB face crop (any size, resized to 128x128)

    Returns:
        features_312: 1D float32 array of length 312
        summary: dict of interpretable spectral metrics & anomaly score
        spectrum_vis_rgb: 2D log-magnitude spectrum rendered with colormap (RGB uint8)
    """
    # 1. Resize to 128x128 and convert to grayscale float
    resized = cv2.resize(face_rgb, (128, 128), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # 2. Mean subtraction + 2D Hann windowing
    gray = gray - np.mean(gray)
    hann_1d = np.hanning(128).astype(np.float32)
    hann_2d = np.outer(hann_1d, hann_1d)
    windowed = gray * hann_2d

    # 3. 2D FFT + fftshift + log-magnitude spectrum
    f_transform = np.fft.fft2(windowed)
    f_shift = np.fft.fftshift(f_transform)
    magnitude = np.abs(f_shift)
    log_spec = np.log1p(magnitude).astype(np.float32)

    h, w = log_spec.shape  # 128 x 128
    cy, cx = h // 2, w // 2
    y_idx, x_idx = np.ogrid[:h, :w]
    dy = y_idx - cy
    dx = x_idx - cx
    radius = np.sqrt(dx * dx + dy * dy)
    max_r = np.sqrt(cx * cx + cy * cy) + 1e-6
    angle = np.arctan2(dy, dx) + np.pi  # [0, 2*pi]

    # A. Radial frequency distribution (32 bins)
    radial_bins = np.linspace(0, max_r, 33)
    radial_hist = np.zeros(32, dtype=np.float32)
    for i in range(32):
        mask = (radius >= radial_bins[i]) & (radius < radial_bins[i + 1])
        radial_hist[i] = float(np.mean(log_spec[mask])) if np.any(mask) else 0.0

    # B. Angular frequency distribution (12 bins)
    angular_bins = np.linspace(0, 2 * np.pi + 1e-6, 13)
    angular_hist = np.zeros(12, dtype=np.float32)
    for i in range(12):
        mask = (angle >= angular_bins[i]) & (angle < angular_bins[i + 1])
        angular_hist[i] = float(np.mean(log_spec[mask])) if np.any(mask) else 0.0

    # C. Frequency-band energy (4 bands: DC/low, mid-low, mid-high, high)
    norm_r = radius / max_r
    total_energy = float(np.sum(log_spec)) + 1e-6
    band_edges = [0.0, 0.15, 0.35, 0.65, 1.01]
    band_energies = np.zeros(4, dtype=np.float32)
    for i in range(4):
        mask = (norm_r >= band_edges[i]) & (norm_r < band_edges[i + 1])
        band_energies[i] = float(np.sum(log_spec[mask]) / total_energy)

    # D. Global spectral statistics (8 stats)
    flat = log_spec.flatten()
    mean_v = float(np.mean(flat))
    std_v = float(np.std(flat)) + 1e-6
    max_v = float(np.max(flat))
    min_v = float(np.min(flat))
    median_v = float(np.median(flat))
    p90_v = float(np.percentile(flat, 90))
    skew_v = float(np.mean(((flat - mean_v) / std_v) ** 3))
    kurt_v = float(np.mean(((flat - mean_v) / std_v) ** 4))
    global_stats = np.array(
        [mean_v, std_v, max_v, min_v, median_v, p90_v, skew_v, kurt_v],
        dtype=np.float32,
    )

    # E. Pooled spectral representation (16x16 = 256 dims)
    pooled = cv2.resize(log_spec, (16, 16), interpolation=cv2.INTER_AREA).flatten().astype(np.float32)

    features_312 = np.concatenate([radial_hist, angular_hist, band_energies, global_stats, pooled])

    # Heuristic spectral anomaly score (high-frequency drop-off / azimuthal irregularity)
    high_freq_ratio = float(band_energies[2] + band_energies[3])
    angular_var = float(np.std(angular_hist) / (np.mean(angular_hist) + 1e-6))
    # Typical real faces have balanced high-freq decay; GAN/swaps often exhibit abnormal HF/angular spikes
    spectral_score = float(np.clip(0.5 * (1.0 - high_freq_ratio) + 0.35 * angular_var, 0.05, 0.95))

    # Visual 2D Spectrum (colored for UI)
    spec_norm = cv2.normalize(log_spec, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    spec_bgr = cv2.applyColorMap(spec_norm, cv2.COLORMAP_INFERNO)
    spec_rgb = cv2.cvtColor(spec_bgr, cv2.COLOR_BGR2RGB)
    spec_rgb = cv2.resize(spec_rgb, (224, 224), interpolation=cv2.INTER_NEAREST)

    summary = {
        "feature_dim": int(features_312.shape[0]),
        "low_band_energy": round(float(band_energies[0]), 4),
        "mid_low_band_energy": round(float(band_energies[1]), 4),
        "mid_high_band_energy": round(float(band_energies[2]), 4),
        "high_band_energy": round(float(band_energies[3]), 4),
        "angular_irregularity": round(angular_var, 4),
        "spectral_anomaly_score": round(spectral_score, 4),
        "radial_profile": [round(float(x), 3) for x in radial_hist[::2]],  # 16 points for chart
    }

    return features_312, summary, spec_rgb
