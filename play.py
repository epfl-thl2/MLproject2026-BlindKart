#!/usr/bin/env python

import argparse
import threading
import time
import mss
import numpy as np
import torch
import vgamepad as vg
from inputs import get_gamepad
from PIL import Image
from termcolor import cprint

from common import get_device, load_model, predict


def resize_image(obs):
    """Resize to (width=128, height=128) to match the trained model."""
    img = Image.fromarray(obs).convert("RGB")
    img = img.resize((128, 128), resample=Image.Resampling.BOX)
    return np.asarray(img, dtype=np.uint8)


class XboxController(object):
    MAX_JOY_VAL = 32768.0

    def __init__(self):
        self.LeftJoystickY = 0.0
        self.LeftJoystickX = 0.0
        self.A = 0
        self.B = 0
        self.LeftBumper = 0
        self.RightBumper = 0

        self._monitor_thread = threading.Thread(target=self._monitor_controller, daemon=True)
        self._monitor_thread.start()

    def read(self):
        return [
            self.LeftJoystickX,
            self.LeftJoystickY,
            self.A,
            self.B,
            self.RightBumper,
        ]

    def _monitor_controller(self):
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
    return p.parse_args()


class WindowsActor(object):
    def __init__(self, args):
        self.device = get_device()
        self.model, _ = load_model(args.model, self.device)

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
        sct_img = self.sct.grab(self.monitor)
        img = Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX")
        return np.array(img)

    def send_to_gamepad(self, joystick):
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

    def step(self):
        manual_override = self.real_controller.LeftBumper == 1

        if not manual_override:
            obs = self.grab_screen()
            vec = resize_image(obs)                                # (66, 200, 3) uint8
            vec_tensor = torch.from_numpy(vec).unsqueeze(0).permute(0, 3, 1, 2)       # (1, 66, 200, 3) torch.uint8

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