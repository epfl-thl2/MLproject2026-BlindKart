#!/usr/bin/env python
"""
evaluate_models.py - evaluate every trained model on the train, val and test sets.

Continuous vs discrete labels:
    - training data: steering in [-1, 1]. We report the continuous error (MAE,
      RMSE) AND the discrete metrics after thresholding labels and predictions.
    - test data: labels are already -1 / 0 / 1. Predictions are thresholded:
      pred < -t -> left, pred > t -> right, otherwise straight (t = --threshold).

Discrete metrics: accuracy, balanced accuracy (mean recall over classes),
macro F1, per-class precision/recall/F1, confusion matrix, and the rate of
"opposite direction" errors (left predicted for right or the opposite).
Accuracy alone is misleading: "always straight" already gets ~56%, see
majority_baseline_accuracy.

GRU models: each frame is predicted from the seq_len frames ending at it
(same track / same test sub-folder), like in training. On the test set the
"history" is the previous labelled images of the same sub-folder, which are
further apart in time than the training frames (see --gru-test-history).

--phone-val: test sub-sets used to CHOOSE the model. The other sub-sets stay
an untouched test set. If you pick the best model on the same images you
report, the score you report is optimistic.

Output (in --out-dir, default results/):
    summary.csv                        one line per model
    <model>.json                       all metrics of the model
    predictions/<model>_test.csv       one line per test image (for error analysis)

Examples:
    python evaluate_models.py
    python evaluate_models.py --phone-val set_a          # choose on set_a, test on the others
    python evaluate_models.py --models models/bs32_do0.1_lr0.001_s0 --threshold 0.3
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from common import (classification_metrics, format_confusion_matrix,
                    get_device, load_model, load_test_data, load_train_data, predict_any,
                    regression_metrics, split_train_val, to_classes, smooth_labels)


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate all trained models.")
    p.add_argument("--models", nargs="*", default=None,
                   help="model folders or .pt files (default: every <models-dir>/*/model.pt)")
    p.add_argument("--models-dir", default="models")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--threshold", type=float, default=0.2,
                   help="|prediction| <= threshold -> straight")
    p.add_argument("--phone-val", nargs="*", default=[],
                   help="test sub-set names used for model selection (kept out of 'test')")
    p.add_argument("--no-train", action="store_true", help="skip the train/val sets (faster)")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--gru-test-history", choices=["consecutive", "none"], default="consecutive",
                   help="GRU on the test set: use the previous images of the same sub-folder "
                        "as history (consecutive), or the current image repeated (none)")
    return p.parse_args()


def find_models(args):
    if args.models:
        paths = [Path(m) / "model.pt" if Path(m).is_dir() else Path(m) for m in args.models]
    else:
        paths = sorted(Path(args.models_dir).glob("*/model.pt"))
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"Model file(s) not found: {missing}")
    if not paths:
        raise SystemExit(f"No model found in {args.models_dir}/*/model.pt")
    return paths


def describe(name, y, threshold):
    cls = to_classes(y, threshold)
    shares = np.bincount(cls, minlength=3) / max(len(cls), 1)
    print(f"  {name:<14} {len(cls):>7} frames   left {shares[0]:.2f}  "
          f"straight {shares[1]:.2f}  right {shares[2]:.2f}")


def main():
    args = parse_args()
    t = args.threshold
    out_dir = Path(args.out_dir)
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    device = get_device()
    model_paths = find_models(args)

    # ---- data (loaded once) -------------------------------------------------
    train = None
    if not args.no_train and (Path(args.data_dir) / "X.npy").exists():
        x_tr, y_tr, track_ids = load_train_data(args.data_dir)
        train = (x_tr, y_tr.numpy(), track_ids)

    test = load_test_data(args.data_dir)
    if test is not None:
        x_te, y_te, set_ids, names = test
        unknown = set(args.phone_val) - set(set_ids.tolist())
        if unknown:
            raise SystemExit(f"--phone-val: unknown sub-set(s) {sorted(unknown)}, "
                             f"available: {sorted(set(set_ids.tolist()))}")
        is_pval = np.isin(set_ids, args.phone_val)
    if train is None and test is None:
        raise SystemExit("No data found: run prepare.py and/or prepare_test.py first.")

    print(f"Class shares (threshold {t}):")
    if train is not None:
        describe("train data", train[1], t)
    if test is not None:
        if is_pval.any():
            describe("phone-val", y_te[is_pval], t)
        describe("test", y_te[~is_pval], t)
        for s in dict.fromkeys(set_ids.tolist()):
            describe(f"  {s}", y_te[set_ids == s], t)

    # ---- evaluate each model -----------------------------------------------
    rows, splits = [], {}
    for path in model_paths:
        name = path.parent.name if path.name == "model.pt" else path.stem
        model, cfg = load_model(path, device)
        res = {"model": name, "path": str(path), "config": cfg, "threshold": t, "sets": {}}

        if train is not None:
            x_tr, y_tr, track_ids = train
            vf = cfg.get("val_frac", 0.1)
            if vf not in splits:
                splits[vf] = split_train_val(track_ids, len(y_tr), vf)
            tr_idx, va_idx = splits[vf]
            p_all = predict_any(model, cfg, x_tr, track_ids, device, args.batch_size)  # once, then sliced
            y_ref = smooth_labels(y_tr, track_ids, cfg.get("smooth_window", 1))
            for set_name, idx in (("train", tr_idx), ("val", va_idx)):
                yt, yp = y_ref[idx], p_all[idx]
                res["sets"][set_name] = {**regression_metrics(yt, yp),
                                         **classification_metrics(to_classes(yt, t), to_classes(yp, t))}

        if test is not None:
            test_groups = set_ids if args.gru_test_history == "consecutive" else np.arange(len(set_ids))
            p_te = predict_any(model, cfg, x_te, test_groups, device, args.batch_size)
            true_c, pred_c = to_classes(y_te, t), to_classes(p_te, t)
            if is_pval.any():
                res["sets"]["phone_val"] = classification_metrics(true_c[is_pval], pred_c[is_pval])
            if (~is_pval).any():
                res["sets"]["test"] = classification_metrics(true_c[~is_pval], pred_c[~is_pval])
            for s in dict.fromkeys(set_ids.tolist()):
                m = set_ids == s
                res["sets"][f"test/{s}"] = classification_metrics(true_c[m], pred_c[m])

            with open(out_dir / "predictions" / f"{name}_test.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["test_set", "image", "label", "pred_continuous", "pred_class", "correct"])
                for i in range(len(p_te)):
                    w.writerow([set_ids[i], names[i], int(y_te[i, 0]), f"{p_te[i, 0]:.4f}",
                                int(pred_c[i]) - 1, int(true_c[i] == pred_c[i])])

        (out_dir / f"{name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

        row = {"model": name, "arch": cfg.get("arch", "pilotnet"), "batch_size": cfg.get("batch_size"), "dropout": cfg.get("dropout"),
               "lr": cfg.get("lr"), "da": "".join(str(v) for v in cfg.get("da", [0] * 5))}
        for set_name in ("train", "val", "phone_val", "test"):
            m = res["sets"].get(set_name)
            if m is None:
                continue
            if "mae" in m:
                row[f"{set_name}_mae"] = round(m["mae"], 4)
            row[f"{set_name}_acc"] = round(m["accuracy"], 4)
            row[f"{set_name}_bal_acc"] = round(m["balanced_accuracy"], 4)
            row[f"{set_name}_f1"] = round(m["macro_f1"], 4)
            row[f"{set_name}_opposite"] = round(m["opposite_direction_rate"], 4)
        rows.append(row)
        print(f"evaluated {name}")

    # ---- summary ------------------------------------------------------------
    # Sort on the set meant for model selection: phone-val if given, else val.
    key = next((k for k in ("phone_val_f1", "val_f1", "test_f1") if k in rows[0]), None)
    if key:
        rows.sort(key=lambda r: r.get(key, -1), reverse=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    cols = [c for c in ("val_mae", "val_f1", "phone_val_f1", "test_acc", "test_bal_acc",
                        "test_f1", "test_opposite") if c in fields]
    print(f"\nSorted by {key} (full table: {out_dir / 'summary.csv'})")
    print(f"{'model':<52}" + "".join(f"{c:>14}" for c in cols))
    for r in rows:
        print(f"{r['model']:<52}" + "".join(f"{r.get(c, float('nan')):>14.4f}" for c in cols))

    best = rows[0]["model"]
    best_res = json.loads((out_dir / f"{best}.json").read_text(encoding="utf-8"))
    for set_name in ("val", "phone_val", "test"):
        if set_name in best_res["sets"]:
            print(f"\nConfusion matrix of {best} on {set_name}:")
            print(format_confusion_matrix(best_res["sets"][set_name]["confusion_matrix"]))


if __name__ == "__main__":
    main()
