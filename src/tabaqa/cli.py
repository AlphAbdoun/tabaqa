"""tabaqa fetch | train | train-sequence | predict | serve"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tabaqa.data import fetch
from tabaqa.experiment import RunConfig, run, save


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tabaqa", description="Lithology prediction from well logs.")
    commands = parser.add_subparsers(dest="command", required=True)

    get = commands.add_parser("fetch", help="download FORCE 2020 and verify checksums")
    get.add_argument("--data", type=Path, default=Path("data"))

    train = commands.add_parser("train", help="cross-validate by well, then score on both test sets")
    train.add_argument("--data", type=Path, default=Path("data"))
    train.add_argument("--no-groups", action="store_true", help="ignore the stratigraphic group column")
    train.add_argument("--no-depth", action="store_true", help="ignore measured and vertical depth")
    train.add_argument("--no-cv", action="store_true", help="skip cross-validation")
    train.add_argument("--folds", type=int, default=5)
    train.add_argument("--stride", type=int, default=2)
    train.add_argument("--max-iter", type=int, default=300)
    train.add_argument("--runs", type=Path, default=Path("runs"))
    train.add_argument("--save-model", type=Path)
    seq = commands.add_parser("train-sequence", help="train the depth-aware model and calibrate its confidence")
    seq.add_argument("--data", type=Path, default=Path("data"))
    seq.add_argument("--steps", type=int, default=4000)
    seq.add_argument(
        "--held-wells", type=int, default=10, help="training wells kept for early stopping and calibration"
    )
    seq.add_argument("--save-model", type=Path, default=Path("models/sequence"))
    seq.add_argument("--runs", type=Path, default=Path("runs"))
    pred = commands.add_parser("predict", help="predict the lithology of a LAS file")
    pred.add_argument("las", type=Path)
    pred.add_argument("--models", type=Path, default=Path("models"))
    pred.add_argument("--model", choices=["ensemble", "sequence", "boosting"], default="ensemble")
    pred.add_argument("--out", type=Path, help="CSV or LAS file to write; prints intervals when left out")

    serve = commands.add_parser("serve", help="run the HTTP service")
    serve.add_argument("--models", type=Path, default=Path("models"))
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--cors", default="", help="comma-separated origins allowed to call the service")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "fetch":
        print(f"ok {fetch(args.data)}")
        return 0
    if args.command == "predict":
        from tabaqa.las import read_las, write_las
        from tabaqa.predictor import Predictor, intervals

        log = read_las(args.las.read_bytes())
        predictor = Predictor.load(args.models)
        predictions = predictor.predict(log, args.model)
        for note in log.notes:
            print(f"note: {note}")
        if args.out is None:
            for row in intervals(predictions):
                print(f"{row['top']:>9.2f} {row['base']:>9.2f}  {row['lithology']:<16} {row['confidence']:.2f}")
        elif args.out.suffix.lower() == ".las":
            args.out.write_text(write_las(log, predictions))
        else:
            predictions.to_csv(args.out, index=False)
        if (comparison := predictor.compare(log, predictions)) is not None:
            print(json.dumps({"compared_with_file_labels": comparison}))
        return 0
    if args.command == "serve":
        import uvicorn

        from tabaqa.api import create_app
        from tabaqa.predictor import Predictor

        origins = [o for o in args.cors.split(",") if o]
        uvicorn.run(create_app(Predictor.load(args.models), cors=origins), host=args.host, port=args.port)
        return 0
    if args.command == "train-sequence":
        from tabaqa.experiment import run_sequence

        record = run_sequence(args.data, args.save_model, steps=args.steps, held_wells=args.held_wells)
        path = save(record, args.runs, name="sequence")
        print(json.dumps({"saved": str(path), **{k: record[k]["penalty_score"] for k in ("leaderboard", "hidden")}}))
        return 0
    config = RunConfig(
        use_groups=not args.no_groups, use_depth=not args.no_depth,
        folds=args.folds, stride=args.stride, max_iter=args.max_iter,
    )  # fmt: skip
    record = run(config, args.data, args.save_model, cv=not args.no_cv)
    path = save(record, args.runs)
    summary = {
        k: {m: v[m] for m in ("penalty_score", "accuracy", "macro_f1")}
        for k, v in record.items()
        if isinstance(v, dict) and "accuracy" in v
    }
    print(json.dumps({"saved": str(path), **summary}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
