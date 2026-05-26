from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf
import torch

from .audio import LoadedAudio, discover_audio_files, load_audio
from .config import AppConfig
from .io_utils import ensure_dir, write_json
from .metrics import EngineeringMetrics
from .quality import StemDiagnostics, analyze_stems
from .visualization import save_spectrogram_figure, save_waveform_figure

try:
    import demucs.api
except Exception:  # pragma: no cover - optional dependency
    demucs = None
else:  # pragma: no cover - optional dependency
    demucs = demucs.api


@dataclass(slots=True)
class TrackResult:
    track_name: str
    track_dir: str
    metadata_path: str
    diagnostics_path: str
    waveform_figure: str
    spectrogram_figure: str


class DemucsSeparator:
    def __init__(self, config: AppConfig, model: str, device: str, segment: float, overlap: float, shifts: int):
        self.config = config
        self.model = model
        self.device = _resolve_device(device)
        self.segment = segment
        self.overlap = overlap
        self.shifts = shifts
        if demucs is None:
            raise RuntimeError(
                "Demucs is not installed. Install it with "
                "`pip install -U git+https://github.com/facebookresearch/demucs#egg=demucs`."
            )
        self.separator = demucs.Separator(
            model=model,
            device=self.device,
            segment=segment,
            overlap=overlap,
            shifts=shifts,
            progress=False,
        )

    def separate_inputs(self, input_path: str | Path, outdir: str | Path) -> list[TrackResult]:
        audio_paths = discover_audio_files(input_path)
        if not audio_paths:
            raise FileNotFoundError(f"No audio files found under {input_path}")
        output_root = ensure_dir(outdir)

        results: list[TrackResult] = []
        for audio_path in audio_paths:
            loaded = load_audio(audio_path, self.config.separation.samplerate)
            result = self._separate_one(loaded, output_root)
            results.append(result)
        return results

    def _separate_one(self, audio: LoadedAudio, output_root: Path) -> TrackResult:
        track_name = audio.original_path.stem
        track_dir = ensure_dir(output_root / track_name)

        start = time.perf_counter()
        if torch.cuda.is_available() and self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        _, separated = self.separator.separate_tensor(audio.waveform, sr=audio.samplerate)
        runtime = time.perf_counter() - start

        stems = {name: source.cpu() for name, source in separated.items()}
        diagnostics = analyze_stems(
            mixture=audio.waveform.cpu(),
            stems=stems,
            cfg=self.config.heuristics,
            expected_length=audio.waveform.shape[-1],
            samplerate=audio.samplerate,
        )

        for stem_name, source in stems.items():
            _save_stem(track_dir / f"{stem_name}.wav", source, audio.samplerate)

        _save_stem(track_dir / "mixture.wav", audio.waveform.cpu(), audio.samplerate)

        figure_dir = ensure_dir(track_dir / "figures")
        waveform_figure = save_waveform_figure(
            audio.waveform.cpu(),
            stems,
            audio.samplerate,
            figure_dir,
            self.config.visualization,
        )
        spectrogram_figure = save_spectrogram_figure(
            stems,
            audio.samplerate,
            figure_dir,
            self.config.visualization,
        )

        peak_memory_mb = None
        if torch.cuda.is_available() and self.device.startswith("cuda"):
            peak_memory_mb = torch.cuda.max_memory_allocated() / (1024**2)
            torch.cuda.reset_peak_memory_stats()

        engineering = EngineeringMetrics(
            duration_seconds=audio.duration_seconds,
            runtime_seconds=runtime,
            realtime_factor=runtime / max(audio.duration_seconds, 1e-8),
            peak_memory_mb=peak_memory_mb,
        )
        metadata = {
            "track_name": track_name,
            "input_path": str(audio.original_path),
            "standardized_path": str(audio.standardized_path) if audio.standardized_path else None,
            "model": self.model,
            "device": self.device,
            "samplerate": audio.samplerate,
            "segment": self.segment,
            "overlap": self.overlap,
            "shifts": self.shifts,
            "engineering": {
                "duration_seconds": engineering.duration_seconds,
                "runtime_seconds": engineering.runtime_seconds,
                "realtime_factor": engineering.realtime_factor,
                "peak_memory_mb": engineering.peak_memory_mb,
            },
        }
        metadata_path = track_dir / "metadata.json"
        diagnostics_path = track_dir / "diagnostics.json"
        write_json(metadata_path, metadata)
        write_json(diagnostics_path, [_diagnostic_to_dict(item) for item in diagnostics])

        return TrackResult(
            track_name=track_name,
            track_dir=str(track_dir),
            metadata_path=str(metadata_path),
            diagnostics_path=str(diagnostics_path),
            waveform_figure=str(waveform_figure),
            spectrogram_figure=str(spectrogram_figure),
        )


def _diagnostic_to_dict(item: StemDiagnostics) -> dict[str, object]:
    return {
        "stem": item.stem,
        "rms": item.rms,
        "peak": item.peak,
        "energy_ratio": item.energy_ratio,
        "likely_empty": item.likely_empty,
        "low_energy": item.low_energy,
        "clipping_risk": item.clipping_risk,
        "duration_mismatch": item.duration_mismatch,
    }


def _save_stem(path: Path, waveform: torch.Tensor, samplerate: int) -> None:
    array = waveform.detach().cpu().numpy().T
    sf.write(str(path), array, samplerate)


def _resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested
