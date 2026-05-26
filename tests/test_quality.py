from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import torch

from audio_sep.config import HeuristicConfig
from audio_sep.quality import analyze_stems


def test_analyze_stems_flags_empty_source():
    cfg = HeuristicConfig(
        empty_stem_rms=0.01,
        low_energy_ratio=0.05,
        clipping_peak=0.999,
        abnormal_duration_tolerance_sec=0.05,
    )
    mixture = torch.ones(2, 4410) * 0.1
    stems = {
        "vocals": torch.zeros(2, 4410),
        "bass": torch.ones(2, 4410) * 0.08,
    }
    diagnostics = analyze_stems(mixture, stems, cfg, expected_length=4410, samplerate=44100)
    by_name = {item.stem: item for item in diagnostics}
    assert by_name["vocals"].likely_empty is True
    assert by_name["bass"].likely_empty is False
