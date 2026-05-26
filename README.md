# Demucs-Based 6-Stem Music Source Separation

A course-project-friendly pipeline for music source separation using pretrained Demucs models, with:

- 6-stem separation via `htdemucs_6s`
- 4-stem baseline support via `htdemucs_ft`
- audio validation and auto-standardization
- heuristic stem quality checks
- waveform and spectrogram visualizations
- evaluation with SI-SDR and optional museval SDR

## Project Layout

```text
src/
  audio_sep/         Core package
configs/             Runtime defaults
scripts/             Thin launcher scripts
tests/               Lightweight tests
```

## Installation

Python 3.10-3.12 is recommended. Demucs and parts of the audio stack are less stable on Python 3.13, so use Python 3.11 or 3.12 if possible.

Install dependencies with `pip`:

```bash
pip install -r requirements.txt
```



## Quick Start

Separate one song:

```bash
python scripts/separate.py --input path/to/song.mp3 --outdir outputs/separation
```

Separate a folder with the 4-stem baseline:

```bash
python scripts/separate.py --input path/to/audio_dir --model htdemucs_ft --outdir outputs/baseline
```

Evaluate predictions:

```bash
python scripts/evaluate.py --pred-root outputs/separation --gt-root path/to/ground_truth --outdir outputs/eval
```

Generate a tiny synthetic dataset for smoke tests:

```bash
python scripts/make_demo_dataset.py --outdir outputs/demo_ground_truth --tracks 2 --duration 8
```

This creates a small ground-truth-style directory with synthetic stems and mixtures, which is useful for:

- checking that the folder layout is correct
- testing the evaluation script without downloading a real dataset
- validating that output files can be read and matched by stem name

## Expected Ground-Truth Layout

Each track should live in its own directory:

```text
ground_truth/
  Track_A/
    mixture.wav
    vocals.wav
    drums.wav
    bass.wav
    guitar.wav
    piano.wav
    other.wav
  Track_B/
    ...
```

Predictions are written in the same per-track structure.

## Main Commands

### `separate`

- `--input`: audio file or folder
- `--model`: default `htdemucs_6s`
- `--device`: `auto`, `cuda`, or `cpu`
- `--segment`: default `7.8`
- `--overlap`: default `0.25`
- `--shifts`: default `1`
- `--outdir`: output root

### `evaluate`

- `--pred-root`: prediction root
- `--gt-root`: ground-truth root
- `--outdir`: evaluation output root
- `--stems`: optional subset of stems

### `make_demo_dataset`

- `--outdir`: output directory for the synthetic dataset
- `--tracks`: number of demo tracks to generate
- `--duration`: base duration per track in seconds
- `--samplerate`: output sample rate


