from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def write_json(path: str | Path, payload: Any) -> None:
    serialized = asdict(payload) if is_dataclass(payload) else payload
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(serialized, handle, indent=2, ensure_ascii=False)


def ffmpeg_available() -> bool:
    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except FileNotFoundError:
        return False
    return True


def convert_with_ffmpeg(source: str | Path, samplerate: int = 44100) -> Path:
    temp_dir = Path(tempfile.mkdtemp(prefix="audio_sep_"))
    output = temp_dir / (Path(source).stem + "_standardized.wav")
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(source),
        "-ac",
        "2",
        "-ar",
        str(samplerate),
        str(output),
    ]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return output

