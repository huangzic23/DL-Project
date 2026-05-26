from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import soundfile as sf

from .config import AppConfig
from .io_utils import ensure_dir
from .metrics import museval_track_sdr, sisdr


def evaluate_directory(
    pred_root: str | Path,
    gt_root: str | Path,
    outdir: str | Path,
    stems: list[str],
    config: AppConfig,
) -> tuple[Path, Path]:
    pred_root = Path(pred_root)
    gt_root = Path(gt_root)
    outdir = ensure_dir(outdir)

    track_rows: list[dict[str, object]] = []
    import numpy as np
    for gt_track in sorted(p for p in gt_root.iterdir() if p.is_dir()):
        pred_track = pred_root / gt_track.name
        if not pred_track.exists():
            continue

        track_gts = []
        track_preds = []
        track_valid_stems = []

        for stem in stems:
            gt_file = gt_track / f"{stem}.wav"
            pred_file = pred_track / f"{stem}.wav"
            if not gt_file.exists() or not pred_file.exists():
                continue
            gt_audio, gt_sr = sf.read(str(gt_file), always_2d=True)
            pred_audio, pred_sr = sf.read(str(pred_file), always_2d=True)
            if gt_sr != pred_sr:
                raise ValueError(
                    f"Sample rate mismatch for track={gt_track.name}, stem={stem}: gt={gt_sr}, pred={pred_sr}"
                )
            track_gts.append(gt_audio)
            track_preds.append(pred_audio)
            track_valid_stems.append(stem)

        if not track_valid_stems:
            continue

        gt_stack = np.stack(track_gts, axis=0)
        pred_stack = np.stack(track_preds, axis=0)
        sdrs = museval_track_sdr(gt_stack, pred_stack)

        for i, stem in enumerate(track_valid_stems):
            row = {
                "track": gt_track.name,
                "stem": stem,
                "sisdr": sisdr(track_gts[i].T, track_preds[i].T),
                "museval_sdr": float(sdrs[i]) if sdrs is not None and not np.isnan(sdrs[i]) else None,
            }
            track_rows.append(row)

    if not track_rows:
        raise RuntimeError(
            "No overlapping predicted/ground-truth stems were found for evaluation.")

    df = pd.DataFrame(track_rows)
    mean_df = (
        df.groupby("stem", dropna=False)
        .agg(
            sisdr_mean=("sisdr", "mean"),
            sisdr_std=("sisdr", "std"),
            museval_sdr_mean=("museval_sdr", "mean"),
            museval_sdr_std=("museval_sdr", "std"),
            count=("track", "count"),
        )
        .reset_index()
    )
    csv_path = outdir / "metrics_per_track.csv"
    json_path = outdir / "summary.json"
    df.to_csv(csv_path, index=False)

    summary = {
        "config_metrics": config.evaluation.metrics,
        "stems": stems,
        "tracks_evaluated": int(df["track"].nunique()),
        "per_stem_summary": mean_df.to_dict(orient="records"),
    }
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    return csv_path, json_path
