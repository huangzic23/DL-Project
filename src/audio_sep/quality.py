from __future__ import annotations

from dataclasses import dataclass

import torch

from .config import HeuristicConfig


@dataclass(slots=True)
class StemDiagnostics:
    stem: str
    rms: float
    peak: float
    energy_ratio: float
    likely_empty: bool
    low_energy: bool
    clipping_risk: bool
    duration_mismatch: bool


def compute_rms(waveform: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean(waveform**2) + 1e-10).item())


def analyze_stems(
    mixture: torch.Tensor,
    stems: dict[str, torch.Tensor],
    cfg: HeuristicConfig,
    expected_length: int,
    samplerate: int,
) -> list[StemDiagnostics]:
    mixture_energy = float(torch.mean(mixture**2).item()) + 1e-10
    diagnostics: list[StemDiagnostics] = []
    tolerance_frames = max(1, int(cfg.abnormal_duration_tolerance_sec * samplerate))
    for name, source in stems.items():
        rms = compute_rms(source)
        peak = float(source.abs().max().item())
        energy_ratio = float(torch.mean(source**2).item() / mixture_energy)
        duration_mismatch = abs(source.shape[-1] - expected_length) > tolerance_frames
        diagnostics.append(
            StemDiagnostics(
                stem=name,
                rms=rms,
                peak=peak,
                energy_ratio=energy_ratio,
                likely_empty=rms < cfg.empty_stem_rms,
                low_energy=energy_ratio < cfg.low_energy_ratio,
                clipping_risk=peak >= cfg.clipping_peak,
                duration_mismatch=duration_mismatch,
            )
        )
    return diagnostics
