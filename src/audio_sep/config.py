from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class SeparationConfig:
    model: str
    device: str
    segment: float
    overlap: float
    shifts: int
    samplerate: int
    clip_mode: str
    stem_names: list[str]
    baseline_stem_names: list[str]


@dataclass(slots=True)
class HeuristicConfig:
    empty_stem_rms: float
    low_energy_ratio: float
    clipping_peak: float
    abnormal_duration_tolerance_sec: float


@dataclass(slots=True)
class VisualizationConfig:
    dpi: int
    figure_seconds: int
    n_fft: int
    hop_length: int


@dataclass(slots=True)
class EvaluationConfig:
    metrics: list[str]
    default_stems: list[str]


@dataclass(slots=True)
class AppConfig:
    project_name: str
    separation: SeparationConfig
    heuristics: HeuristicConfig
    visualization: VisualizationConfig
    evaluation: EvaluationConfig


def load_config(config_path: str | Path) -> AppConfig:
    config_path = Path(config_path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle)

    return AppConfig(
        project_name=raw["project"]["name"],
        separation=SeparationConfig(**raw["separation"]),
        heuristics=HeuristicConfig(**raw["heuristics"]),
        visualization=VisualizationConfig(**raw["visualization"]),
        evaluation=EvaluationConfig(**raw["evaluation"]),
    )

