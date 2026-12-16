#!/usr/bin/env python
"""
play.py - let a trained model drive Mario Kart 64 (Windows, virtual Xbox pad via vgamepad).

Works with every architecture:
    - pilotnet, mobilenet_v3_small: one prediction per screenshot.
    - mobilenet_gru: the prediction uses the last seq_len screenshots, taken
      --seq-interval seconds apart (the spacing of the recorded training frames),
      even if the control loop runs faster (--fps).

Hold the left bumper (LB) of the real controller to drive manually.

Examples:
    python play.py --model models/<run>/model.pt
    python play.py --model models/<gru_run>/model.pt --seq-interval 0.25
"""

import argparse
from collections import deque
import threading
import time
import mss
import numpy as np
import torch
import vgamepad as vg
from inputs import get_gamepad
from PIL import Image
from termcolor import cprint

from common import Sample, get_device, is_sequence_model, load_model, predict, to_model_input


def resize_image(obs):
    """Resize to the model size (128x128) with the SAME method as prepare.py (PIL BOX)."""
    img = Image.fromarray(obs).convert("RGB")
    img = img.resize((Sample.IMG_W, Sample.IMG_H), resample=Image.Resampling.BOX)
    return np.asarray(img, dtype=np.uint8)


class FrameHistory(object):
    """Recent frame features of a GRU model, with the time they were taken.

    The GRU was trained on windows of seq_len RECORDED frames, about
    `interval` seconds apart. The control loop runs faster (e.g. 15 Hz), so the
    window is rebuilt at every step by picking, for each of the times
    now, now - interval, now - 2*interval, ..., the stored frame closest to it.
    At the start (not enough history), the oldest frame is repeated: the same
    rule as in training (see common.sequence_windows).


    Attributes:
        seq_len (int): Number of frames required in each temporal window.
        interval (float): Target time spacing (in seconds) between consecutive
            frames in the reconstructed window.
        items (deque[tuple[float, torch.Tensor]]): Sliding queue storing
            ``(timestamp, feature_tensor)`` pairs in chronological order.
    """

    def __init__(self, seq_len, interval):
        """Initialize an empty temporal feature buffer.

        Args:
            seq_len (int): Number of consecutive steps expected by the GRU.
            interval (float): Time spacing (in seconds) between frames during
                training data collection (e.g., ``0.25`` s).
        """
        self.seq_len = seq_len
        self.interval = interval
        self.items = deque()          # (time, feature tensor)

    def add(self, t, feature):
        """Append a newly encoded frame feature and evict expired entries.

        Keeps slightly more than ``(seq_len - 1) * interval`` seconds of history
        (plus a 1.0-second safety margin) and discards older entries.

        Args:
            t (float): Capture timestamp in seconds (e.g., from ``time.time()``).
            feature (torch.Tensor): 1D feature embedding tensor of shape ``(F,)``
                extracted by the CNN backbone.
        """
        self.items.append((t, feature))
        horizon = (self.seq_len - 1) * self.interval + 1.0      # keep a little more than needed
        while t - self.items[0][0] > horizon:
            self.items.popleft()

    def window(self, now):  
        """
        (T, F) tensor: the features of the frames closest to now - k * interval, oldest first.
        Args:
            now (float): Current reference timestamp in seconds.

        Returns:
            torch.Tensor: Stacked feature sequence of shape ``(seq_len, F)``
                ordered from oldest to newest.
        
        """
        times = np.array([t for t, _ in self.items])
        picks = []
        for k in range(self.seq_len - 1, -1, -1):
            target = now - k * self.interval
            picks.append(int(np.argmin(np.abs(times - target))))   # before the oldest -> oldest
        return torch.stack([self.items[j][1] for j in picks])


class XboxController(object):
    """Background listener for a physical Xbox gamepad used for manual override.

    Spawns a daemon thread that continuously polls hardware gamepad events via
    ``inputs.get_gamepad()`` so the main control loop is never blocked by I/O.

    Attributes:
        MAX_JOY_VAL (float): Normalization constant (``32768.0``) for 16-bit
            signed analog stick axes.
        LeftJoystickY (float): Vertical left-stick axis normalized to ``[-1.0, 1.0]``.
        LeftJoystickX (float): Horizontal left-stick axis normalized to ``[-1.0, 1.0]``.
        A (int): State of the South / A button (``0`` or ``1``).
        B (int): State of the East / B button (``0`` or ``1``).
        LeftBumper (int): State of the Left Bumper / LB button (``0`` or ``1``);
            when ``1``, manual override is active.
        RightBumper (int): State of the Right Bumper / RB button (``0`` or ``1``).
    """
    MAX_JOY_VAL = 32768.0

    def __init__(self):
        """Initialize controller states to neutral and start the polling thread."""
        self.LeftJoystickY = 0.0
        self.LeftJoystickX = 0.0
        self.A = 0
        self.B = 0
        self.LeftBumper = 0
        self.RightBumper = 0

        self._monitor_thread = threading.Thread(target=self._monitor_controller, daemon=True)
        self._monitor_thread.start()

    def read(self):
        """Return the current physical controller state in TensorKart action format.

        Returns:
            list[float | int]: 5-element action vector
                ``[LeftJoystickX, LeftJoystickY, A, B, RightBumper]``.
        """
        return [
            self.LeftJoystickX,
            self.LeftJoystickY,
            self.A,
            self.B,
            self.RightBumper,
        ]

    def _monitor_controller(self):
        """Continuously poll hardware gamepad events in a background daemon thread.

        Silently catches device disconnection or read errors and retries every
        0.5 seconds.
        """
        while True:
            try:
                events = get_gamepad()
                for event in events:
                    if event.code == "ABS_Y":
                        self.LeftJoystickY = event.state / XboxController.MAX_JOY_VAL
                    elif event.code == "ABS_X":
                        self.LeftJoystickX = event.state / XboxController.MAX_JOY_VAL
                    elif event.code == "BTN_SOUTH":
                        self.A = event.state
                    elif event.code == "BTN_EAST":
                        self.B = event.state
                    elif event.code == "BTN_TL":
                        self.LeftBumper = event.state
                    elif event.code == "BTN_TR":
                        self.RightBumper = event.state
            except Exception:
                time.sleep(0.5)


def parse_args():
    p = argparse.ArgumentParser(description="Play Mario Kart 64 on Windows with PyTorch + vgamepad.")
    p.add_argument("--model", default="model_weights.pt", help="Path to checkpoint (.pt)")
    p.add_argument("--fps", type=float, default=15.0, help="Control loop frequency in Hz")
    p.add_argument("--top", type=int, default=30, help="Top offset in pixels (skip window title bar)")
    p.add_argument("--left", type=int, default=0, help="Left offset in pixels")
    p.add_argument("--width", type=int, default=640, help="Capture width")
    p.add_argument("--height", type=int, default=480, help="Capture height")
    p.add_argument("--seq-interval", type=float, default=0.25,
                   help="GRU only: seconds between two frames of the window = the spacing of the "
                        "recorded training frames (record.py: 200 ms + save time)")
    return p.parse_args()


class WindowsActor(object):
    """Real-time driving agent bridging screen capture, PyTorch inference, and vgamepad.

    Captures the Mupen64Plus window via ``mss``, runs single-frame or sequence
    model inference, and injects resulting controls into a virtual Xbox 360
    gamepad (ViGEmBus), while supporting instant manual takeover via Left Bumper.

    Attributes:
        device (torch.device): Compute device used for model inference (GPU/MPS/CPU).
        model (torch.nn.Module): Loaded steering network in evaluation mode.
        config (dict): Model configuration metadata loaded from the checkpoint.
        is_seq (bool): ``True`` if ``model`` is a sequence architecture (e.g., GRU).
        history (FrameHistory): Temporal feature buffer (initialized only when
            ``is_seq`` is ``True``).
        sct (mss.mss): Fast screen-capture context.
        monitor (dict[str, int]): Screen bounding box ``{"top", "left", "width", "height"}``.
        gamepad (vg.VX360Gamepad): Virtual Xbox 360 controller outputting to the emulator.
        real_controller (XboxController): Background listener for physical override.
    """
    def __init__(self, args):
        self.device = get_device()
        self.model, self.config = load_model(args.model, self.device)

        # GRU: remember the features of the recent frames
        self.is_seq = is_sequence_model(self.model)
        if self.is_seq:
            seq_len = self.config.get("seq_len", 8)
            self.history = FrameHistory(seq_len, args.seq_interval)
            print(f"Sequence model: {seq_len} frames, {args.seq_interval} s apart")

        self.sct = mss.mss()
        self.monitor = {
            "top": args.top,
            "left": args.left,
            "width": args.width,
            "height": args.height,
        }

        # Virtual Xbox 360 controller via ViGEmBus
        self.gamepad = vg.VX360Gamepad()
        self.real_controller = XboxController()

    def grab_screen(self):

        """Capture the configured emulator region from the screen.

                Returns:
                    np.ndarray: RGB screenshot array of shape ``(height, width, 3)``
                with dtype ``uint8``.
        """

        
        sct_img = self.sct.grab(self.monitor)
        img = Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX")
        return np.array(img)

    def send_to_gamepad(self, joystick):
        """Send stick axes and button states to the virtual Xbox 360 controller.

        Args:
            joystick (list[float | int]): 5-element control vector
                ``[joy_x, joy_y, btn_a, btn_b, btn_rb]`` where ``joy_x`` and
                ``joy_y`` are clipped to ``[-1.0, 1.0]`` and buttons are
                rounded to ``0`` (released) or ``1`` (pressed).
        """
        joy_x = float(np.clip(joystick[0], -1.0, 1.0))
        joy_y = float(np.clip(joystick[1], -1.0, 1.0))

        self.gamepad.left_joystick_float(x_value_float=joy_x, y_value_float=joy_y)

        if int(round(joystick[2])) == 1:
            self.gamepad.press_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_A)
        else:
            self.gamepad.release_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_A)

        if int(round(joystick[3])) == 1:
            self.gamepad.press_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_B)
        else:
            self.gamepad.release_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_B)

        if int(round(joystick[4])) == 1:
            self.gamepad.press_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_SHOULDER)
        else:
            self.gamepad.release_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_SHOULDER)

        self.gamepad.update()

    @torch.no_grad()
    def step(self):
        """Execute one full perception-inference-actuation tick.

        Checks whether manual override (Left Bumper) is held:
        - If ``is_seq`` is ``True``, captures and encodes the current frame even
          during manual driving so the GRU feature buffer remains warm for a
          seamless handover.
        - In AI mode, predicts steering (and optional button outputs); for
          steering-only models (1 output), automatically holds ``A = 1.0``
          (accelerate) with ``Y = 0.0``, ``B = 0.0``, and ``RB = 0.0``.
        - In manual mode, forwards the physical controller inputs (with Y-axis
          inverted) to the virtual gamepad.
        """
        manual_override = self.real_controller.LeftBumper == 1
        now = time.time()

        # A GRU keeps watching during manual driving, so its history is ready when it takes over.
        if self.is_seq or not manual_override:
            obs = self.grab_screen()
            vec = resize_image(obs)                                                  # (128, 128, 3) uint8
            vec_tensor = torch.from_numpy(vec).permute(2, 0, 1).unsqueeze(0)         # (1, 3, 128, 128) uint8

        if self.is_seq:
            self.model.eval()
            feature = self.model.encode_frames(to_model_input(vec_tensor, self.device))[0]   # (128,)
            self.history.add(now, feature)

        if not manual_override:
            if self.is_seq:
                window = self.history.window(now).unsqueeze(0)                       # (1, T, 128)
                raw_pred = self.model.predict_from_features(window)[0].cpu().numpy()
            else:
                raw_pred = predict(self.model, vec_tensor, self.device)[0]

            if len(raw_pred) == 1:
                joystick = [float(raw_pred[0]), 0.0, 1.0, 0.0, 0.0]
            else:
                joystick = [float(v) for v in raw_pred]
        else:
            joystick = self.real_controller.read()
            joystick[1] *= -1

        self.send_to_gamepad(joystick)

        display = [
            round(joystick[0], 2),
            round(joystick[1], 2),
            int(round(joystick[2])),
            int(round(joystick[3])),
            int(round(joystick[4])),
        ]
        if manual_override:
            cprint(f"Manual: {display}", "yellow")
        else:
            cprint(f"AI: {display}", "green")


if __name__ == "__main__":
    args = parse_args()
    actor = WindowsActor(args)
    dt = 1.0 / args.fps

    # Garder la manette virtuelle au neutre pendant que tu navigues dans les menus
    actor.gamepad.reset()
    actor.gamepad.update()

    print("1. Virtual gamepad is neutral (not activ).")
    print("2. launch the emulator")
    input("3. Push ENTER to launch when ready to give the AI the control ")

    try:
        while True:
            t0 = time.time()
            actor.step()
            elapsed = time.time() - t0
            if elapsed < dt:
                time.sleep(dt - elapsed)
    except KeyboardInterrupt:
        actor.gamepad.reset()
        actor.gamepad.update()
        print("\nStopped and reset virtual gamepad.")