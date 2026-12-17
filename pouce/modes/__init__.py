from pouce.modes.ball import BallMode
from pouce.modes.base import BaseMode
from pouce.modes.mouse import MouseMode
from pouce.modes.number import NumberMode
from pouce.modes.paint import PaintMode
from pouce.modes.rps import RockPaperScissorsMode
from pouce.modes.zoom import ZoomMode

MODES: dict[str, type[BaseMode]] = {
    "ball": BallMode,
    "number": NumberMode,
    "paint": PaintMode,
    "rps": RockPaperScissorsMode,
    "mouse": MouseMode,
    "zoom": ZoomMode,
}

__all__ = [
    "MODES",
    "BallMode",
    "BaseMode",
    "MouseMode",
    "NumberMode",
    "PaintMode",
    "RockPaperScissorsMode",
    "ZoomMode",
]
