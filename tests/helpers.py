import math


class FakeLandmark:
    def __init__(self, x: float, y: float, z: float = 0.0) -> None:
        self.x = x
        self.y = y
        self.z = z


def make_hand(points: dict[int, tuple[float, float]]) -> list[FakeLandmark]:
    hand = [FakeLandmark(0.5, 0.5) for _ in range(21)]
    for idx, (x, y) in points.items():
        hand[idx] = FakeLandmark(x, y)
    return hand


OPEN_HAND_POINTS = {
    0: (0.50, 0.90),
    1: (0.44, 0.84),
    2: (0.38, 0.78),
    3: (0.30, 0.70),
    4: (0.22, 0.62),
    5: (0.42, 0.60),
    6: (0.42, 0.45),
    7: (0.42, 0.35),
    8: (0.42, 0.25),
    9: (0.50, 0.58),
    10: (0.50, 0.42),
    11: (0.50, 0.32),
    12: (0.50, 0.22),
    13: (0.58, 0.60),
    14: (0.58, 0.45),
    15: (0.58, 0.35),
    16: (0.58, 0.25),
    17: (0.66, 0.64),
    18: (0.66, 0.50),
    19: (0.66, 0.41),
    20: (0.66, 0.32),
}

FIST_POINTS = {
    0: (0.50, 0.90),
    1: (0.44, 0.84),
    2: (0.38, 0.78),
    3: (0.42, 0.74),
    4: (0.48, 0.72),
    5: (0.42, 0.60),
    6: (0.42, 0.45),
    7: (0.42, 0.50),
    8: (0.42, 0.55),
    9: (0.50, 0.58),
    10: (0.50, 0.42),
    11: (0.50, 0.47),
    12: (0.50, 0.52),
    13: (0.58, 0.60),
    14: (0.58, 0.45),
    15: (0.58, 0.50),
    16: (0.58, 0.55),
    17: (0.66, 0.64),
    18: (0.66, 0.50),
    19: (0.66, 0.55),
    20: (0.66, 0.60),
}


def make_open_hand() -> list[FakeLandmark]:
    return make_hand(OPEN_HAND_POINTS)


def make_fist() -> list[FakeLandmark]:
    return make_hand(FIST_POINTS)


def rotate_hand(hand: list[FakeLandmark], degrees: float) -> list[FakeLandmark]:
    cx = (hand[0].x + hand[5].x + hand[17].x) / 3.0
    cy = (hand[0].y + hand[5].y + hand[17].y) / 3.0
    theta = math.radians(degrees)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    rotated = []
    for lm in hand:
        dx, dy = lm.x - cx, lm.y - cy
        rotated.append(
            FakeLandmark(
                cx + dx * cos_t - dy * sin_t,
                cy + dx * sin_t + dy * cos_t,
                lm.z,
            )
        )
    return rotated
