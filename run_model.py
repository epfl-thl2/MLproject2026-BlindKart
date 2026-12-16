#!/usr/bin/env python
"""
run_model.py - run ONE trained model on the test set or (later) on live footage.

For comparing many models, use evaluate_models.py instead.

Examples:
    python run_model.py --mode test --model models/bs32_do0.1_lr0.001_s0/model.pt
    python run_model.py --mode copilot --model models/bs32_do0.1_lr0.001_s0/model.pt
    python run_model.py --mode irl --model models/bs32_do0.1_lr0.001_s0/model.pt --cam 0
"""



import argparse
import json
from pathlib import Path
import time
import mss

from common import (classification_metrics, format_confusion_matrix, get_device,
                    load_model, load_test_data, predict_any, to_classes)
import cv2
import numpy as np
import torch
from PIL import Image

import queue
import threading
import pyttsx3

LABELS = {0: "left", 1: "straight", 2: "right"}
MIN_INTERVAL = 0.5      # Minimum cooldown (in seconds) between printed changes


def parse_args():
    p = argparse.ArgumentParser(description="Run one trained model.")
    p.add_argument(
        "--mode",
        choices=["test", "copilot", "irl"],
        default="test",
        help=(
            "'test' = evaluate on the test set (data/X_test.npy, made by prepare_test.py), "
            "'irl' = run on IRL camera footage and print steering directions, "
            "'copilot' = capture top-left game window and print steering directions."
        ),
    )
    p.add_argument("--model", default="model_weights.pt", help="checkpoint (.pt) to load")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--threshold", type=float, default=0.2)  # threshold for classified values
    p.add_argument("--cam", type=int, default=0, help="Camera index (0 = default, 1 = external/phone)")
    return p.parse_args()


class VoiceSpeaker:
    """Asynchronous text-to-speech (TTS) announcer for real-time steering callouts.

    Runs a background daemon thread using ``pyttsx3`` so audio synthesis never
    blocks the main screen-capture or camera inference loop. Only the most
    recent pending phrase is retained in the queue to prevent stale callout lag.

    Attributes:
        _queue (queue.Queue[str | None]): Single-item latest-wins message queue;
            ``None`` signals the worker thread to terminate.
        _rate (int): Speech synthesis speed in words per minute.
        _thread (threading.Thread): Background daemon thread executing ``_worker``.
    """
    def __init__(self, rate: int = 180):
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._rate = rate
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self):
        """Continuously consume phrases from ``_queue`` and speak them aloud.

        Re-initializes the ``pyttsx3`` engine per utterance to avoid Windows COM
        event-loop lockups across repeated calls. Exits cleanly when ``None`` is
        received.
        """
        while True:
            phrase = self._queue.get()
            if phrase is None:
                break
            engine = None
            try:
                print(phrase)
                engine = pyttsx3.init()
                engine.setProperty("rate", self._rate)
                engine.say(phrase)
                engine.runAndWait()
                engine.stop()
            except Exception:
                time.sleep(0.05)
            finally:
                if engine is not None:
                    del engine 

    def say(self, phrase: str):
        """Queue a new direction callout, discarding any older unspoken phrases.

        Args:
            phrase (str): Text to speak aloud (e.g., ``"left"``, ``"straight"``,
                or ``"right"``).
        """
        # Keep only the latest queued phrase so callouts stay current
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put(phrase)

    def close(self):
        self._queue.put(None)


def preprocess_frame(frame_bgr, size=(128, 128)):
    """Convert an OpenCV BGR frame to a uint8 tensor (1, 3, H, W) matching training."""
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(frame_rgb).resize(size, resample=Image.Resampling.BOX)
    arr = np.asarray(img, dtype=np.uint8)
    return torch.from_numpy(arr).unsqueeze(0).permute(0, 3, 1, 2)


def run_test(model, config, args, device):
    """
    methode use to test the model using the test_set (y_test.npy and X_test.npy)
    Args:
        model (torch.nn.Module): Loaded steering model in ``eval()`` mode.
        config (dict): Checkpoint configuration dictionary (used to check
            ``seq_len`` for GRU models).
        args (argparse.Namespace): Parsed CLI arguments providing ``data_dir``,
            ``threshold``, and ``model``.
        device (torch.device): Target compute device (``cuda``, ``mps``, or ``cpu``).
    """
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
    


def run_copilot(model, config, args, device):
    """
    method that launch the copilot. It takes directly the upper left part of the screen 
    to do the prediction (your emulator windows must be at this place). 
    Prediction is told and written. 
    Args:
        model (torch.nn.Module): Loaded steering model in ``eval()`` mode.
        config (dict): Checkpoint configuration dictionary used to retrieve the
            expected input resolution (``image_size_wh`` or ``img_w``/``img_h``).
        args (argparse.Namespace): Parsed CLI arguments providing ``threshold``.
        device (torch.device): Target compute device (``cuda``, ``mps``, or ``cpu``).
    """
    speaker = VoiceSpeaker(rate=180)

    img_w = config.get("img_w", 128) if isinstance(config, dict) else 128
    img_h = config.get("img_h", 128) if isinstance(config, dict) else 128
    target_size = (
        tuple(config["image_size_wh"])
        if isinstance(config, dict) and "image_size_wh" in config
        else (img_w, img_h)
    )

    # Fixed top-left capture region matching play.py / record.py (skips window title bar)
    monitor = {"top": 30, "left": 0, "width": 640, "height": 480}

    set_ids = np.array([0])
    last_direction = "straight"
    last_print_time = 0.0

    print("Copilot started (put your emulator at top-left window). Press Ctrl+C to quit.")

    with mss.mss() as sct:
        try:
            while True:
                sct_img = sct.grab(monitor)
                img_rgb = np.array(Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX"))
                img = Image.fromarray(img_rgb).resize(target_size, resample=Image.Resampling.BOX)
                arr = np.asarray(img, dtype=np.uint8)
                vec_tensor = torch.from_numpy(arr).unsqueeze(0).permute(0, 3, 1, 2)


                preds = predict_any(model, config, vec_tensor, set_ids, device)
                pred = float(np.asarray(preds).reshape(-1)[0])
                cls_id = int(to_classes(np.array([pred]), args.threshold)[0])
                direction = LABELS[cls_id]
            
                #Print only when direction changes AND cooldown has elapsed
                now = time.time()
                if direction != last_direction and (now - last_print_time) >= MIN_INTERVAL:
                    #print(f"{direction:<8} ({smooth_pred:+.2f})")
                    speaker.say(direction)
                    last_direction = direction
                    last_print_time = now
            
                time.sleep(0.05)  # ~20 FPS background loop


        except KeyboardInterrupt:
            pass


def run_irl(model, config, args, device):
    """
    method that launch the copilot using a camera.
    The model predict on the image from the camera. 
        Prediction is told and written.
    Args:
        model (torch.nn.Module): Loaded steering model in ``eval()`` mode.
        config (dict): Checkpoint configuration dictionary used to retrieve the
            expected input resolution (``image_size_wh`` or ``img_w``/``img_h``).
        args (argparse.Namespace): Parsed CLI arguments providing ``cam`` and
            ``threshold``.
        device (torch.device): Target compute device (``cuda``, ``mps``, or ``cpu``).
    """
    speaker = VoiceSpeaker(rate=180)

    cap = cv2.VideoCapture(args.cam)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera index {args.cam}")

    # Retrieve expected (width, height) from checkpoint config if available, else default to (128, 128)
    img_w = config.get("img_w", 128) if isinstance(config, dict) else 128
    img_h = config.get("img_h", 128) if isinstance(config, dict) else 128
    target_size = (
        tuple(config["image_size_wh"])
        if isinstance(config, dict) and "image_size_wh" in config
        else (img_w, img_h)
    )

    set_ids = np.array([0])
    last_direction = "straight"
    last_print_time = 0.0

   
    

    print("Camera started. Press [Q] in preview window or Ctrl+C to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            cv2.imshow("Camera test: should see the screen", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            vec_tensor = preprocess_frame(frame, size=target_size)


            preds = predict_any(model, config, vec_tensor, set_ids, device)
            pred = float(np.asarray(preds).reshape(-1)[0])
            LABELS = {0: "left", 1: "straight", 2: "right"}
            cls_id = int(to_classes(np.array([pred]), args.threshold)[0])
            direction = LABELS[cls_id]
            # Print only when direction changes AND cooldown has elapsed
            now = time.time()
            if direction != last_direction and (now - last_print_time) >= MIN_INTERVAL:
                #print(f"{direction:<8} ({smooth_pred:+.2f})")
                speaker.say(direction)
                last_direction = direction
                last_print_time = now
            time.sleep(0.05) 
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    args = parse_args()
    device = get_device()
    model, config = load_model(args.model, device)      # also calls model.eval()

    if args.mode == "test":
        run_test(model, config, args, device)
    elif args.mode == "copilot":
        run_copilot(model, config, args, device)
    elif args.mode == "irl":
        run_irl(model, config, args, device)