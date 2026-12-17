import random

import numpy as np
import pytest

from pouce.config import Config
from pouce.modes.rps import RockPaperScissorsMode


def make_mode(states: list[bool]) -> RockPaperScissorsMode:
    mode = RockPaperScissorsMode(Config())
    mode.finger_states = states
    return mode


def test_rock_from_fist():
    mode = make_mode([False] * 5)
    mode._play_round()
    assert mode.player_move == RockPaperScissorsMode.ROCK


def test_rock_from_one_finger():
    mode = make_mode([True, False, False, False, False])
    mode._play_round()
    assert mode.player_move == RockPaperScissorsMode.ROCK


def test_scissors_from_index_and_middle():
    mode = make_mode([False, True, True, False, False])
    mode._play_round()
    assert mode.player_move == RockPaperScissorsMode.SCISSORS


def test_paper_from_five_fingers():
    mode = make_mode([True] * 5)
    mode._play_round()
    assert mode.player_move == RockPaperScissorsMode.PAPER


def test_invalid_four_fingers():
    mode = make_mode([True, True, True, True, False])
    mode._play_round()
    assert mode.player_move == RockPaperScissorsMode.UNKNOWN
    assert mode.result_text == "Invalid Move!"


def test_invalid_two_fingers_not_index_and_middle():
    mode = make_mode([False, True, False, True, False])
    mode._play_round()
    assert mode.player_move == RockPaperScissorsMode.UNKNOWN
    assert mode.result_text == "Invalid Move!"


def test_no_hand_at_reveal_is_invalid():
    mode = make_mode([])
    mode._play_round()
    assert mode.player_move == RockPaperScissorsMode.UNKNOWN
    assert mode.result_text == "No hand detected!"


def test_scoring(monkeypatch):
    monkeypatch.setattr(random, "choice", lambda seq: RockPaperScissorsMode.ROCK)

    mode = make_mode([True] * 5)
    mode._play_round()
    assert mode.result_text == "You Win!"
    assert mode.scores == {"Player": 1, "CPU": 0}

    mode = make_mode([False] * 5)
    mode._play_round()
    assert mode.result_text == "Draw!"
    assert mode.scores == {"Player": 0, "CPU": 0}

    mode = make_mode([False, True, True, False, False])
    mode._play_round()
    assert mode.result_text == "CPU Wins!"
    assert mode.scores == {"Player": 0, "CPU": 1}


def test_cpu_move_always_set():
    mode = make_mode([])
    mode._play_round()
    assert mode.cpu_move in (
        RockPaperScissorsMode.ROCK,
        RockPaperScissorsMode.PAPER,
        RockPaperScissorsMode.SCISSORS,
    )


@pytest.mark.parametrize("state", ["WAITING", "COUNTDOWN", "SHOW_RESULT"])
def test_process_state_machine_runs(state):
    mode = make_mode([False] * 5)
    mode.state = state
    mode.timer_start = 0.0
    mode.process(np.zeros((10, 10, 3), dtype=np.uint8))
