from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .config import VisualizationConfig
from .io_utils import ensure_dir


def _to_numpy(waveform):
    if hasattr(waveform, "detach"):
        return waveform.detach().cpu().numpy()
    return np.asarray(waveform)


def save_waveform_figure(
    mixture,
    stems: dict[str, object],
    samplerate: int,
    outdir: str | Path,
    cfg: VisualizationConfig,
) -> Path:
    outdir = ensure_dir(outdir)
    fig_path = outdir / "waveforms.png"
    mix = _to_numpy(mixture)
    seconds = min(cfg.figure_seconds, max(1, int(mix.shape[-1] / samplerate)))
    frames = seconds * samplerate
    time_axis = np.arange(frames) / samplerate

    rows = len(stems) + 1
    fig, axes = plt.subplots(rows, 1, figsize=(12, 2.2 * rows), sharex=True, dpi=cfg.dpi)
    axes[0].plot(time_axis, mix[0, :frames], linewidth=0.6)
    axes[0].set_title("Mixture")

    for idx, (name, source) in enumerate(stems.items(), start=1):
        src = _to_numpy(source)
        axes[idx].plot(time_axis, src[0, :frames], linewidth=0.6)
        axes[idx].set_title(name)

    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)
    return fig_path


def save_spectrogram_figure(
    stems: dict[str, object],
    samplerate: int,
    outdir: str | Path,
    cfg: VisualizationConfig,
) -> Path:
    outdir = ensure_dir(outdir)
    fig_path = outdir / "spectrograms.png"
    rows = len(stems)
    fig, axes = plt.subplots(rows, 1, figsize=(12, 2.6 * rows), sharex=True, dpi=cfg.dpi)
    if rows == 1:
        axes = [axes]

    for ax, (name, source) in zip(axes, stems.items()):
        src = _to_numpy(source)[0]
        ax.specgram(src, Fs=samplerate, NFFT=cfg.n_fft, noverlap=cfg.n_fft - cfg.hop_length)
        ax.set_title(name)
        ax.set_ylabel("Hz")

    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)
    return fig_path

