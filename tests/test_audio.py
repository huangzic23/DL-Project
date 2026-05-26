from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import torch

from audio_sep.audio import standardize_waveform


def test_standardize_waveform_makes_stereo():
    mono = torch.randn(1, 32000)
    stereo = standardize_waveform(mono, samplerate=44100, target_samplerate=44100)
    assert stereo.shape[0] == 2
    assert stereo.shape[1] == mono.shape[1]
