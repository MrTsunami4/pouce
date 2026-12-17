from pouce.modes import MODES


def test_registry_contains_all_modes():
    assert set(MODES) == {"ball", "number", "paint", "rps", "mouse", "zoom"}


def test_all_modes_have_labels_and_descriptions():
    for name, mode_class in MODES.items():
        assert mode_class.label, name
        assert mode_class.description, name


def test_mouse_mode_disabled_on_web():
    assert MODES["mouse"].web_enabled is False


def test_web_modes_have_unique_labels():
    labels = [cls.label for cls in MODES.values() if cls.web_enabled]
    assert len(labels) == len(set(labels))
