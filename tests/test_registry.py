from pouce.modes import MODES


def test_registry_contains_all_modes():
    assert set(MODES) == {"ball", "number", "paint", "rps", "mouse", "zoom"}
