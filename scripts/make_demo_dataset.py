from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import argparse

import numpy as np
import soundfile as sf


def synth_track(duration: float, samplerate: int) -> dict[str, np.ndarray]:
    t = np.linspace(0, duration, int(duration * samplerate), endpoint=False, dtype=np.float32)

    vocals = 0.18 * np.sin(2 * np.pi * 220 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 2 * t))
    drums = 0.25 * np.sin(2 * np.pi * 70 * t) * (np.sin(2 * np.pi * 6 * t) > 0).astype(np.float32)
    bass = 0.16 * np.sin(2 * np.pi * 110 * t)
    guitar = 0.12 * np.sin(2 * np.pi * 330 * t) + 0.08 * np.sin(2 * np.pi * 440 * t)
    piano = 0.10 * np.sin(2 * np.pi * 262 * t) + 0.08 * np.sin(2 * np.pi * 523 * t)
    other = 0.05 * np.sin(2 * np.pi * 880 * t)

    stems = {
        "vocals": vocals,
        "drums": drums,
        "bass": bass,
        "guitar": guitar,
        "piano": piano,
        "other": other,
    }
    stereo = {}
    for name, mono in stems.items():
        stereo[name] = np.stack([mono, mono * 0.97], axis=1)
    return stereo


def write_dataset(outdir: Path, tracks: int, duration: float, samplerate: int) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    for idx in range(tracks):
        track_dir = outdir / f"DemoTrack_{idx + 1:02d}"
        track_dir.mkdir(parents=True, exist_ok=True)
        stems = synth_track(duration + idx * 0.5, samplerate)
        mixture = np.sum(np.stack(list(stems.values()), axis=0), axis=0)
        peak = max(1.0, float(np.max(np.abs(mixture))))
        mixture = mixture / peak
        sf.write(str(track_dir / "mixture.wav"), mixture, samplerate)
        for stem_name, stem_audio in stems.items():
            sf.write(str(track_dir / f"{stem_name}.wav"), stem_audio / peak, samplerate)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a tiny synthetic dataset for smoke tests")
    parser.add_argument("--outdir", default="outputs/demo_ground_truth", help="Where to write the demo dataset")
    parser.add_argument("--tracks", type=int, default=2, help="Number of demo tracks")
    parser.add_argument("--duration", type=float, default=8.0, help="Track duration in seconds")
    parser.add_argument("--samplerate", type=int, default=44100, help="Sample rate")
    args = parser.parse_args()

    write_dataset(Path(args.outdir), args.tracks, args.duration, args.samplerate)
    print(f"Demo dataset written to {Path(args.outdir).resolve()}")


if __name__ == "__main__":
    main()

