from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

from pouce.config import Config

if TYPE_CHECKING:
    from mediapipe.tasks.python.vision import HandLandmarkerResult


class BaseMode(ABC):
    label: str = ""
    description: str = ""
    web_enabled: bool = True
    web_warning: str = ""

    def __init__(self, config: Config) -> None:
        self.config = config

    @property
    @abstractmethod
    def num_hands(self) -> int:
        """Number of hands to detect."""

    @property
    @abstractmethod
    def window_name(self) -> str:
        """Window title."""

    @property
    @abstractmethod
    def intro_message(self) -> str:
        """Message printed on startup."""

    @abstractmethod
    def on_result(
        self, result: HandLandmarkerResult, output_image: Any, timestamp_ms: int
    ) -> None:
        """Callback for MediaPipe results."""

    @abstractmethod
    def process(self, frame: np.ndarray) -> None:
        """Process logic per frame."""

    @abstractmethod
    def draw(self, frame: np.ndarray) -> None:
        """Draw overlays on the frame."""
