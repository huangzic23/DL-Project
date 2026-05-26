from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import soundfile as sf
import torch

from .io_utils import convert_with_ffmpeg, ffmpeg_available

try:
    import torchaudio
except Exception:  # pragma: no cover - environment dependent
    torchaudio = None


SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


@dataclass(slots=True)
class LoadedAudio:
    waveform: torch.Tensor
    samplerate: int
    original_path: Path
    standardized_path: Path | None
    duration_seconds: float


def discover_audio_files(input_path: str | Path) -> list[Path]:
    path = Path(input_path)
    if path.is_file():
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported audio extension: {path.suffix}")
        return [path]
    audio_files = [p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
    return sorted(audio_files)


def _load_with_torchaudio(path: Path) -> tuple[torch.Tensor, int]:
    if torchaudio is None:
        raise RuntimeError("torchaudio is not available")
    waveform, samplerate = torchaudio.load(str(path))
    return waveform, samplerate


def _load_with_soundfile(path: Path) -> tuple[torch.Tensor, int]:
    data, samplerate = sf.read(str(path), always_2d=True)
    waveform = torch.from_numpy(data.T).float()
    return waveform, samplerate


def load_audio(path: str | Path, target_samplerate: int = 44100) -> LoadedAudio:
    src = Path(path)
    standardized_path: Path | None = None

    try:
        if torchaudio is not None:
            waveform, samplerate = _load_with_torchaudio(src)
        else:
            waveform, samplerate = _load_with_soundfile(src)
    except Exception:
        if not ffmpeg_available():
            raise RuntimeError(
                f"Failed to load {src}. Install torchaudio with codec support or ffmpeg for auto-conversion."
            )
        standardized_path = convert_with_ffmpeg(src, samplerate=target_samplerate)
        waveform, samplerate = _load_with_soundfile(standardized_path)

    if samplerate != target_samplerate and torchaudio is None:
        if standardized_path is None and ffmpeg_available():
            standardized_path = convert_with_ffmpeg(src, samplerate=target_samplerate)
            waveform, samplerate = _load_with_soundfile(standardized_path)
        elif samplerate != target_samplerate:
            raise RuntimeError(
                "Resampling requires torchaudio or ffmpeg when input samplerate differs from the target samplerate."
            )

    waveform = standardize_waveform(waveform, samplerate, target_samplerate)
    duration = waveform.shape[-1] / target_samplerate
    return LoadedAudio(
        waveform=waveform,
        samplerate=target_samplerate,
        original_path=src,
        standardized_path=standardized_path,
        duration_seconds=duration,
    )


def standardize_waveform(
    waveform: torch.Tensor,
    samplerate: int,
    target_samplerate: int,
) -> torch.Tensor:
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.shape[0] == 1:
        waveform = waveform.repeat(2, 1)
    elif waveform.shape[0] > 2:
        waveform = waveform[:2]

    waveform = waveform.float()
    if waveform.abs().max() > 1.5:
        waveform = waveform / 32768.0

    if samplerate != target_samplerate:
        if torchaudio is None:
            raise RuntimeError("Resampling requires torchaudio when input samplerate differs from target.")
        waveform = torchaudio.functional.resample(waveform, samplerate, target_samplerate)

    return waveform.contiguous()
