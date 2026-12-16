"""Run R6_base inference from the project root."""

from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict buyer prices with R6_base")
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "test.csv",
        help="Input CSV (default: data/test.csv)",
    )
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=PROJECT_ROOT,
        help="Directory with R6_base.pt and model artifacts (default: project root)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "answer_R6_base.csv",
        help="Output CSV (default: answer_R6_base.csv)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device, for example cuda or cpu (default: automatic)",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    pipeline = Pipeline(args.artifacts, device=args.device)
    pipeline.predict_csv(args.input, args.output)
    print(f"Saved predictions to {args.output}")


if __name__ == "__main__":
    main()
