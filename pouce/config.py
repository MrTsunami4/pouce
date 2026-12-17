from dataclasses import dataclass
from pathlib import Path

MODEL_DOWNLOAD_URL = (
    "https://developers.google.com/mediapipe/solutions/vision/hand_landmarker#models"
)


@dataclass(frozen=True)
class Config:
    model_path: str = "hand_landmarker.task"
    camera_index: int = 0
    pinch_threshold: float = 0.05
    radius_scale: float = 300.0
    brush_color: tuple[int, int, int] = (0, 0, 255)
    brush_thickness: int = 10
    thumb_angle_threshold: float = 140.0
    finger_angle_threshold: float = 160.0
    distance_margin_scale: float = 0.05
    distance_margin_min: float = 0.01
    side_margin_scale: float = 0.15
    side_margin_min: float = 0.015
    clear_hold_seconds: float = 0.5
    rps_countdown_seconds: float = 3.0
    rps_result_seconds: float = 3.0
    mouse_sensitivity: float = 2.0
    zoom_min: float = 0.5
    zoom_max: float = 5.0


def ensure_model_exists(config: Config) -> None:
    path = Path(config.model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Hand landmarker model not found: {path.resolve()}\n"
            f"Download it from {MODEL_DOWNLOAD_URL} and save it to that path."
        )
