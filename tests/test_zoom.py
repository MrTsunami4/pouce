import math

import numpy as np
import pytest

from pouce.config import Config
from pouce.modes.zoom import ZoomMode
from tests.helpers import FakeLandmark


def make_hand_at(x: float, y: float) -> list[FakeLandmark]:
    return [FakeLandmark(x, y) for _ in range(21)]


def test_zero_base_distance_does_not_crash():
    mode = ZoomMode(Config())
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    mode.hands = [make_hand_at(0.5, 0.5), make_hand_at(0.5, 0.5)]
    mode.process(frame)
    mode.process(frame)
    assert math.isfinite(mode.zoom_level)


def test_zoom_tracks_relative_hand_distance():
    mode = ZoomMode(Config())
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    mode.hands = [make_hand_at(0.4, 0.5), make_hand_at(0.6, 0.5)]
    mode.process(frame)
    assert mode.is_zooming

    mode.hands = [make_hand_at(0.3, 0.5), make_hand_at(0.7, 0.5)]
    mode.process(frame)
    assert mode.zoom_level == pytest.approx(2.0)


def test_zoom_level_clamped():
    mode = ZoomMode(Config())
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    mode.hands = [make_hand_at(0.4, 0.5), make_hand_at(0.6, 0.5)]
    mode.process(frame)

    mode.hands = [make_hand_at(0.0, 0.5), make_hand_at(1.0, 0.5)]
    mode.process(frame)
    assert mode.zoom_level == Config().zoom_max


def test_zoom_out_renders_letterbox():
    mode = ZoomMode(Config())
    mode.zoom_level = 0.5
    frame = np.full((100, 100, 3), 255, dtype=np.uint8)
    mode.draw(frame)
    assert frame[60, 30].sum() > 0
    assert frame[0, 0].sum() == 0


def test_zoom_in_keeps_image_content():
    mode = ZoomMode(Config())
    mode.zoom_level = 2.0
    frame = np.full((100, 100, 3), 255, dtype=np.uint8)
    mode.draw(frame)
    assert frame[45, 20].sum() > 0


def test_single_hand_resets_zooming():
    mode = ZoomMode(Config())
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    mode.hands = [make_hand_at(0.4, 0.5), make_hand_at(0.6, 0.5)]
    mode.process(frame)
    assert mode.is_zooming

    mode.hands = [make_hand_at(0.4, 0.5)]
    mode.process(frame)
    assert not mode.is_zooming
