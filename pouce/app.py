from __future__ import annotations

import argparse
import sys
import time

import cv2
import mediapipe as mp

from pouce.config import Config, ensure_model_exists
from pouce.modes import MODES, BaseMode

CAMERA_BACKEND = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY


class HandApp:
    def __init__(self, mode: BaseMode) -> None:
        self.mode = mode

    def run(self) -> None:
        config = self.mode.config
        ensure_model_exists(config)

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=config.model_path),
            running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
            result_callback=self.mode.on_result,
            num_hands=self.mode.num_hands,
        )

        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
            cap = cv2.VideoCapture(config.camera_index, CAMERA_BACKEND)
            try:
                if not cap.isOpened():
                    raise RuntimeError(
                        f"Could not open webcam (camera index {config.camera_index})."
                    )

                print(self.mode.intro_message)
                start_time = time.monotonic()

                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    frame = cv2.flip(frame, 1)
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(
                        image_format=mp.ImageFormat.SRGB, data=frame_rgb
                    )

                    timestamp_ms = int((time.monotonic() - start_time) * 1000)
                    landmarker.detect_async(mp_image, timestamp_ms)

                    self.mode.process(frame)
                    self.mode.draw(frame)

                    cv2.imshow(self.mode.window_name, frame)
                    if cv2.waitKey(1) == ord("q"):
                        break
            finally:
                cap.release()
                cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hand gesture controller")
    parser.add_argument(
        "--mode",
        choices=list(MODES.keys()),
        default="ball",
        help=f"Choose visualization mode ({', '.join(MODES)})",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=Config.camera_index,
        help="Webcam index (default: 0)",
    )
    parser.add_argument(
        "--model-path",
        default=Config.model_path,
        help="Path to the MediaPipe hand landmarker model",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = Config(camera_index=args.camera_index, model_path=args.model_path)
    mode_class = MODES[args.mode]
    app = HandApp(mode_class(config))
    app.run()
