"""
run_model.py - run the trained model on test data sets or on live footage.


Input (never modified):


Output (in --output-dir, default ./data):
    



Examples:
    python run_model.py --mode test     # run on a test set
"""



# parsing info: do I want to test on test data, or test irl or run irl

import argparse
import numpy as np
import torch
from train_model import OUT_SHAPE, Sample, create_model



def parse_args():
    p = argparse.ArgumentParser(description="run the trained model saved in model_weights.pt")
    p.add_argument(
        "--mode",
        choices=["test", "irl-test", "irl"],
        default="test",
        help=(
            "Run mode: "
            "'test' = evaluate on test set (the test data sets must be in ./data), "
            "'irl-test' = run on IRL camera footage for testing, "
            "'irl' = just run on IRL camera footage."
        ),
    )
    
    return p.parse_args() 



# ---------------------------------------------------------------------------
# MAIN: based on the parsing flag, run the model
# ---------------------------------------------------------------------------


def translate_to_discrete(model_preds, threshold = 0.2):
    """Translate continuous model outputs in [-1, 1] to discrete values in {-1, 0, 1}.

    Args:
        model_preds: Continuous predictions of shape (N, OUT_SHAPE).
        threshold: Magnitude cutoff above which values map to -1 or 1;
            values with absolute value less than or equal to threshold map to 0.

    Returns:
        Discrete tensor of shape (N, OUT_SHAPE) with values in {-1, 0, 1}.
    """
    discrete = torch.zeros_like(model_preds)
    discrete = torch.where(model_preds > threshold, torch.ones_like(discrete), discrete)
    discrete = torch.where(model_preds < -threshold, -torch.ones_like(discrete), discrete)
    return discrete

def x_dim_check(x_set):
    """Validate and normalize a 4D image batch to channels-first (N, C, H, W).

    Args:
        x_set: Input image array expected in (N, C, H, W) or (N, H, W, C) format.

    Returns:
        Array of shape (N, Sample.IMG_D, Sample.IMG_H, Sample.IMG_W).

    Raises:
        ValueError: If x_set is not 4D or its channel/spatial dimensions do not match Sample.
    """
    # Convert (N, H, W, C) -> (N, C, H, W) if needed
    expected_chw = (Sample.IMG_D, Sample.IMG_H, Sample.IMG_W)
    expected_hwc = (Sample.IMG_H, Sample.IMG_W, Sample.IMG_D)

    if x_set.ndim != 4:
        raise ValueError(
            f"Expected 4D x_set batch, got {x_set.ndim} D with shape {x_set.shape}"
        )

    if x_set.shape[1:] == expected_chw:
        pass  # Already in (N, C, H, W)
    elif x_set.shape[1:] == expected_hwc:
        x_set = np.transpose(x_set, (0, 3, 1, 2))
    else:
        raise ValueError(
            f"Incompatible x_set shape {x_set.shape}: per-sample shape {x_set.shape[1:]} "
            f"matches neither (C, H, W)={expected_chw} nor (H, W, C)={expected_hwc}"
        )

    return x_set

def discrete_metrics(y_true, y_pred, threshold = 0.2):
    """Compute discrete evaluation metrics after thresholding into {-1, 0, 1}."""
    y_disc = translate_to_discrete(y_true, threshold=threshold)
    pred_disc = translate_to_discrete(y_pred, threshold=threshold)

    matches = (pred_disc == y_disc).float()
    return {
        "accuracy": matches.mean().item(),
        "zero_one_loss": 1.0 - matches.mean().item(),
        "discrete_l1_loss": torch.abs(pred_disc - y_disc).mean().item(),
    }


def run_test(model, args, device):
    print("running under test flag\n")

    # Load testing data
    x_test = np.load("data/X_test.npy")
    y_test = np.load("data/y_test.npy")

    x_test = x_dim_check(x_test)

    x_tensor = torch.tensor(x_test, dtype=torch.float32).to(device)
    y_tensor = torch.tensor(y_test, dtype=torch.float32).to(device)

    with torch.no_grad():
        x_test = x_test.to(device)
        y_test = y_test.to(device)

        cont_preds = model(x_test)
        #discr_preds = translate_to_discrete(cont_preds)
        metrics = discrete_metrics(y_tensor, cont_preds) 
    
    # Print metrics to console
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")

    # Save metrics for this single run
    aug_tag = getattr(args, "name", None) or "single_run"
    out_path = Path(f"metrics_{aug_tag}.json")
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved metrics to {out_path}")

 
if __name__ == "__main__":
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # loading the trained model
    model = create_model().to(device)
    state_dict = torch.load("model_weights.pt", map_location=device)
    model.load_state_dict(state_dict)
    model.eval()    # inference, we dont want to randomly dropout on a forward pass


    if args.mode == "test":
        run_test(model, args, device)
    elif args.mode == "irl-test":
        print("irl testing not implemented yet!\n")
    elif args.mode == "irl":
        print("irl running not implemented yet!\n")

    





