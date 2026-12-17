from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

from pouce.config import Config

if TYPE_CHECKING:
    from mediapipe.tasks.python.vision import HandLandmarkerResult

THUMB_TIP = 4
THUMB_IP = 3
INDEX_TIP = 8
FINGER_TIPS = (THUMB_TIP, INDEX_TIP, 12, 16, 20)
FINGER_PIPS = (THUMB_IP, 6, 10, 14, 18)
FINGER_MCPS = (2, 5, 9, 13, 17)


class Landmark(Protocol):
    x: float
    y: float
    z: float


def get_first_hand(result: HandLandmarkerResult) -> Sequence[Landmark] | None:
    """Return the first detected hand's landmarks, or None if no hands detected."""
    return result.hand_landmarks[0] if result.hand_landmarks else None


def get_all_handedness(result: HandLandmarkerResult) -> list[str]:
    """Return a list of handedness categories for all detected hands."""
    if not result.handedness:
        return []
    return [hand[0].category_name for hand in result.handedness]


def calculate_pinch_distance(hand: Sequence[Landmark]) -> float:
    """Calculate the distance between thumb tip and index tip."""
    thumb_tip = hand[THUMB_TIP]
    index_tip = hand[INDEX_TIP]
    return math.hypot(thumb_tip.x - index_tip.x, thumb_tip.y - index_tip.y)


def _calculate_angle(point_a: Landmark, point_b: Landmark, point_c: Landmark) -> float:
    """Calculate the angle at point_b formed by points a-b-c in degrees."""
    ab_x, ab_y = point_a.x - point_b.x, point_a.y - point_b.y
    cb_x, cb_y = point_c.x - point_b.x, point_c.y - point_b.y

    denominator = math.hypot(ab_x, ab_y) * math.hypot(cb_x, cb_y)
    if denominator == 0:
        return 0.0

    cos_value = max(-1.0, min(1.0, (ab_x * cb_x + ab_y * cb_y) / denominator))
    return math.degrees(math.acos(cos_value))


def _calculate_distance(point_a: Landmark, point_b: Landmark) -> float:
    """Calculate Euclidean distance between two points."""
    return math.hypot(point_a.x - point_b.x, point_a.y - point_b.y)


def get_finger_states(hand: Sequence[Landmark], config: Config) -> list[bool]:
    """Determine which fingers are extended. Returns list of 5 booleans."""
    thumb_tip = hand[FINGER_TIPS[0]]
    thumb_ip = hand[FINGER_PIPS[0]]
    thumb_mcp = hand[FINGER_MCPS[0]]
    wrist = hand[0]
    index_mcp = hand[FINGER_MCPS[1]]
    pinky_mcp = hand[FINGER_MCPS[-1]]

    palm_cx = (wrist.x + index_mcp.x + pinky_mcp.x) / 3.0
    palm_cy = (wrist.y + index_mcp.y + pinky_mcp.y) / 3.0
    palm_width = max(_calculate_distance(index_mcp, pinky_mcp), 1e-6)

    distance_margin = max(
        palm_width * config.distance_margin_scale, config.distance_margin_min
    )
    side_margin = max(palm_width * config.side_margin_scale, config.side_margin_min)

    thumb_tip_palm_distance = math.hypot(thumb_tip.x - palm_cx, thumb_tip.y - palm_cy)
    thumb_extended = (
        _calculate_angle(thumb_mcp, thumb_ip, thumb_tip) > config.thumb_angle_threshold
        and _calculate_distance(thumb_tip, wrist)
        > _calculate_distance(thumb_ip, wrist) + distance_margin
        and thumb_tip_palm_distance > side_margin
    )

    states = [bool(thumb_extended)]

    for mcp_idx, pip_idx, tip_idx in zip(
        FINGER_MCPS[1:], FINGER_PIPS[1:], FINGER_TIPS[1:], strict=True
    ):
        mcp, pip, tip = hand[mcp_idx], hand[pip_idx], hand[tip_idx]
        finger_extended = (
            _calculate_angle(mcp, pip, tip) > config.finger_angle_threshold
            and _calculate_distance(tip, wrist)
            > _calculate_distance(pip, wrist) + distance_margin
        )
        states.append(bool(finger_extended))

    return states


def count_fingers(hand: Sequence[Landmark], config: Config) -> int:
    """Return the number of extended fingers."""
    return sum(get_finger_states(hand, config))
