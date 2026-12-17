import pytest

from pouce.config import Config
from pouce.gestures import (
    _calculate_angle,
    _calculate_distance,
    calculate_pinch_distance,
    count_fingers,
    get_finger_states,
)
from tests.helpers import FakeLandmark, make_fist, make_open_hand, rotate_hand


def test_calculate_angle_straight_line():
    angle = _calculate_angle(FakeLandmark(0, 0), FakeLandmark(1, 0), FakeLandmark(2, 0))
    assert angle == pytest.approx(180.0)


def test_calculate_angle_right_angle():
    angle = _calculate_angle(FakeLandmark(0, 1), FakeLandmark(0, 0), FakeLandmark(1, 0))
    assert angle == pytest.approx(90.0)


def test_calculate_angle_degenerate():
    point = FakeLandmark(1, 1)
    assert _calculate_angle(point, point, FakeLandmark(2, 2)) == 0.0


def test_calculate_distance():
    assert _calculate_distance(FakeLandmark(0, 0), FakeLandmark(3, 4)) == 5.0


def test_pinch_distance():
    hand = [FakeLandmark(0, 0) for _ in range(21)]
    hand[4] = FakeLandmark(0.1, 0.1)
    hand[8] = FakeLandmark(0.4, 0.5)
    assert calculate_pinch_distance(hand) == pytest.approx(0.5)


def test_open_hand_all_fingers_extended():
    config = Config()
    assert get_finger_states(make_open_hand(), config) == [True] * 5
    assert count_fingers(make_open_hand(), config) == 5


def test_fist_no_fingers_extended():
    config = Config()
    assert get_finger_states(make_fist(), config) == [False] * 5
    assert count_fingers(make_fist(), config) == 0


def test_finger_states_rotation_invariant():
    config = Config()
    for angle in (73.0, 90.0, 180.0, 270.0):
        rotated = rotate_hand(make_open_hand(), angle)
        assert get_finger_states(rotated, config) == [True] * 5
