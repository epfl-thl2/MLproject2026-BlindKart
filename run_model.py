"""
run_model.py - run ONE trained model on the test set or (later) on live footage.

For comparing many models, use evaluate_models.py instead.

Examples:
    python run_model.py --mode test --model models/bs32_do0.1_lr0.001_s0/model.pt
"""

import argparse
import json
from pathlib import Path

from common import (classification_metrics, format_confusion_matrix, get_device,
                    load_model, load_test_data, predict_any, to_classes)


def parse_args():
    p = argparse.ArgumentParser(description="Run one trained model.")
    p.add_argument(
        "--mode",
        choices=["test", "irl-test", "irl"],
        default="test",
        help=(
            "'test' = evaluate on the test set (data/X_test.npy, made by prepare_test.py), "
            "'irl-test' = run on IRL camera footage for testing, "
            "'irl' = just run on IRL camera footage."
        ),
    )
    p.add_argument("--model", default="model_weights.pt", help="checkpoint (.pt) to load")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--threshold", type=float, default=0.2)
    return p.parse_args()


def run_test(model, config, args, device):
    test = load_test_data(args.data_dir)
    if test is None:
        raise SystemExit(f"{args.data_dir}/X_test.npy not found: run prepare_test.py first.")
    x_test, y_test, set_ids, _ = test

    # continuous, in (-1, 1). A GRU uses the previous images of the same sub-folder as history.
    preds = predict_any(model, config, x_test, set_ids, device)
    metrics = classification_metrics(to_classes(y_test, args.threshold),
                                     to_classes(preds, args.threshold))

    for k in ("n", "accuracy", "balanced_accuracy", "macro_f1",
              "opposite_direction_rate", "majority_baseline_accuracy"):
        v = metrics[k]
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")
    print(format_confusion_matrix(metrics["confusion_matrix"]))

    out_path = Path(f"metrics_{Path(args.model).parent.name or 'single_run'}.json")
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved metrics to {out_path}")


if __name__ == "__main__":
    args = parse_args()
    device = get_device()
    model, config = load_model(args.model, device)      # also calls model.eval()

    if args.mode == "test":
        run_test(model, config, args, device)
    elif args.mode == "irl-test":
        print("irl testing not implemented yet!\n")
    elif args.mode == "irl":
        print("irl running not implemented yet!\n")
