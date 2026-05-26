from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Demucs-based music source separation project CLI")
    parser.add_argument("--config", default="configs/defaults.yaml", help="Path to YAML config")

    subparsers = parser.add_subparsers(dest="command", required=True)

    sep = subparsers.add_parser("separate", help="Run source separation on one file or a folder")
    sep.add_argument("--input", required=True, help="Audio file or folder")
    sep.add_argument("--outdir", required=True, help="Output directory")
    sep.add_argument("--model", default=None, help="Demucs model name")
    sep.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"], help="Execution device")
    sep.add_argument("--segment", type=float, default=None, help="Segment length in seconds")
    sep.add_argument("--overlap", type=float, default=None, help="Chunk overlap ratio")
    sep.add_argument("--shifts", type=int, default=None, help="Shift count")

    ev = subparsers.add_parser("evaluate", help="Evaluate predicted stems against ground truth")
    ev.add_argument("--pred-root", required=True, help="Prediction root")
    ev.add_argument("--gt-root", required=True, help="Ground-truth root")
    ev.add_argument("--outdir", required=True, help="Evaluation output directory")
    ev.add_argument("--stems", nargs="*", default=None, help="Optional stem subset")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    from .config import load_config

    config = load_config(args.config)

    if args.command == "separate":
        from .separator import DemucsSeparator

        separator = DemucsSeparator(
            config=config,
            model=args.model or config.separation.model,
            device=args.device or config.separation.device,
            segment=config.separation.segment if args.segment is None else args.segment,
            overlap=config.separation.overlap if args.overlap is None else args.overlap,
            shifts=config.separation.shifts if args.shifts is None else args.shifts,
        )
        results = separator.separate_inputs(args.input, args.outdir)
        print(f"Processed {len(results)} track(s). Outputs saved under {args.outdir}")
        return

    if args.command == "evaluate":
        from .evaluator import evaluate_directory

        stems = args.stems or config.evaluation.default_stems
        csv_path, json_path = evaluate_directory(args.pred_root, args.gt_root, args.outdir, stems, config)
        print(f"Saved evaluation CSV to {csv_path}")
        print(f"Saved evaluation summary to {json_path}")
        return

    parser.error(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
