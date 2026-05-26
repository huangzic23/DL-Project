from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np

from audio_sep.metrics import sisdr


def test_sisdr_prefers_clean_estimate():
    ref = np.array([0.1, 0.2, -0.3, 0.4], dtype=np.float32)
    clean = ref.copy()
    noisy = ref + np.array([0.05, -0.1, 0.07, -0.08], dtype=np.float32)
    assert sisdr(ref, clean) > sisdr(ref, noisy)

