from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import museval
except Exception:  # pragma: no cover - optional dependency
    museval = None


EPS = 1e-8


def to_numpy(array: np.ndarray | "torch.Tensor") -> np.ndarray:
    if hasattr(array, "detach"):
        return array.detach().cpu().numpy()
    return np.asarray(array)


def sisdr(reference: np.ndarray | "torch.Tensor", estimate: np.ndarray | "torch.Tensor") -> float:
    ref = to_numpy(reference).reshape(-1)
    est = to_numpy(estimate).reshape(-1)
    min_len = min(ref.shape[0], est.shape[0])
    ref = ref[:min_len]
    est = est[:min_len]

    ref_energy = np.dot(ref, ref) + EPS
    projection = np.dot(est, ref) * ref / ref_energy
    noise = est - projection
    ratio = (np.sum(projection**2) + EPS) / (np.sum(noise**2) + EPS)
    return float(10 * np.log10(ratio))


def museval_track_sdr(references: np.ndarray, estimates: np.ndarray) -> np.ndarray | None:
    if museval is None:
        return None
    ref = to_numpy(references)
    est = to_numpy(estimates)
    # shapes should be (num_targets, num_samples, num_channels)
    min_len = min(ref.shape[1], est.shape[1])
    ref = ref[:, :min_len, :]
    est = est[:, :min_len, :]
    try:
        # evaluate returns sdr, isr, sir, sar; each is shape (num_targets, num_frames)
        scores = museval.evaluate(ref, est)
        return np.nanmean(scores[0], axis=1)
    except Exception:
        return np.full((ref.shape[0],), np.nan)


@dataclass(slots=True)
class EngineeringMetrics:
    duration_seconds: float
    runtime_seconds: float
    realtime_factor: float
    peak_memory_mb: float | None
