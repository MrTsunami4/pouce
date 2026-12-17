import pytest

from pouce.config import Config, ensure_model_exists


def test_ensure_model_exists_missing(tmp_path):
    config = Config(model_path=str(tmp_path / "missing.task"))
    with pytest.raises(FileNotFoundError, match="model not found"):
        ensure_model_exists(config)


def test_ensure_model_exists_present(tmp_path):
    model = tmp_path / "model.task"
    model.write_bytes(b"fake model data")
    ensure_model_exists(Config(model_path=str(model)))
