"""Stream gaze predictions. Pointer motion is opt-in and needs a calibrated model."""

import argparse
from collections import deque
from pathlib import Path

import numpy as np

from getDataFromCSV import standardization
from replay import DIRECTIONS
from heldout import filter_mode


class SlidingPredictor:
    def __init__(self, model, stride=50):
        if stride < 1:
            raise ValueError("Stride must be positive")
        self.model = model
        self.stride = stride
        self.buffer = deque(maxlen=450)
        self.count = 0

    def update(self, channels):
        self.buffer.append(np.asarray(channels[:2], dtype=float).copy())
        self.count += 1
        if self.count < 450 or (self.count - 450) % self.stride:
            return None
        x = standardization(np.asarray(self.buffer).T[None])
        return np.asarray(self.model(x, training=False))[0]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", required=True)
    cli.add_argument("--model", type=Path, default=Path("best_model.h5"))
    cli.add_argument("--move-pointer", action="store_true")
    cli.add_argument("--threshold", type=float, default=0.9)
    cli.add_argument("--filter", choices=["legacy", "stateful"])
    args = cli.parse_args()
    if not 0 <= args.threshold <= 1:
        cli.error("Threshold must be between 0 and 1")
    args.filter = filter_mode(args.model, args.filter)
    from cyton import OpenBCICyton
    from filter.filterlib import FltRealTime
    from tensorflow import keras

    if args.move_pointer:
        import pyautogui
    predictor = SlidingPredictor(keras.models.load_model(args.model, compile=False))
    live_filter = FltRealTime(flt_type="4A")

    def receive(sample):
        # Historical capture reset both filters at every sample, equivalent to
        # a positive constant scale. Per-window standardization removes it.
        channels = sample.channels_data
        if args.filter == "stateful":
            channels = live_filter.filterIIR(channels)
        probs = predictor.update(channels)
        if probs is None:
            return
        label = int(np.argmax(probs))
        print(DIRECTIONS[label], f"{probs[label]:.3f}")
        if args.move_pointer and label and probs[label] >= args.threshold:
            dx, dy = [(0, 0), (30, 0), (-30, 0), (0, -30), (0, 30)][label]
            pyautogui.moveRel(dx, dy)

    board = OpenBCICyton(port=args.port, baud=115200)
    try:
        board.start_stream(receive)
    finally:
        board.disconnect()


if __name__ == "__main__":
    main()
