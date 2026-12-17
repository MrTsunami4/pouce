import time

import numpy as np

from pouce.config import Config
from pouce.modes.paint import PaintMode
from tests.helpers import FakeLandmark


def make_mode() -> PaintMode:
    mode = PaintMode(Config())
    mode.landmarks = [FakeLandmark(0.5, 0.5) for _ in range(21)]
    mode.distance = 1.0
    return mode


def test_clear_requires_hold():
    mode = make_mode()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    mode.finger_count = 5

    mode.process(frame)
    assert mode.clear_start is not None
    mode.canvas[:] = 255

    mode.process(frame)
    assert mode.canvas.sum() > 0

    mode.clear_start = time.time() - (Config().clear_hold_seconds + 0.1)
    mode.process(frame)
    assert mode.canvas.sum() == 0
    assert mode.clear_start is None


def test_clear_timer_resets_when_fingers_lowered():
    mode = make_mode()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    mode.finger_count = 5
    mode.process(frame)
    assert mode.clear_start is not None

    mode.finger_count = 4
    mode.process(frame)
    assert mode.clear_start is None


def test_clear_timer_resets_when_hand_lost():
    mode = make_mode()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    mode.finger_count = 5
    mode.process(frame)
    assert mode.clear_start is not None

    mode.landmarks = None
    mode.process(frame)
    assert mode.clear_start is None


def test_pinching_draws_on_canvas():
    mode = make_mode()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    mode.distance = 0.0
    mode.finger_count = 1

    mode.process(frame)
    mode.landmarks = [FakeLandmark(0.6, 0.6) for _ in range(21)]
    mode.process(frame)

    assert mode.canvas.sum() > 0
