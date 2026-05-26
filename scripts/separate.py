import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from _entry import dispatch
from audio_sep.cli import main


if __name__ == "__main__":
    dispatch("separate")
    main()
