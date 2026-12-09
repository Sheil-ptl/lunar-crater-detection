"""Tests for config loading and the CRATERS_DATA_DIR lookup."""

from pathlib import Path

import pytest

from craters.config import DATA_DIR_ENV_VAR, get_data_dir, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_config_reads_yaml(tmp_path):
    config_path = tmp_path / "test.yaml"
    config_path.write_text("seed: 7\ntracking: none\n", encoding="utf-8")

    config = load_config(config_path)

    assert config == {"seed": 7, "tracking": "none"}


def test_load_config_rejects_empty_file(tmp_path):
    config_path = tmp_path / "empty.yaml"
    config_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError):
        load_config(config_path)


def test_base_config_has_expected_keys():
    # Guards the real config file, not just the loader.
    config = load_config(REPO_ROOT / "configs" / "base.yaml")

    assert config["tracking"] in {"none", "wandb"}
    assert isinstance(config["seed"], int)


# monkeypatch sets/removes the env var only for one test, so tests don't depend
# on (or change) the machine's real CRATERS_DATA_DIR.
def test_get_data_dir_returns_path(tmp_path, monkeypatch):
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(tmp_path))

    assert get_data_dir() == tmp_path


def test_get_data_dir_fails_when_unset(monkeypatch):
    monkeypatch.delenv(DATA_DIR_ENV_VAR, raising=False)

    with pytest.raises(RuntimeError, match=DATA_DIR_ENV_VAR):
        get_data_dir()


def test_get_data_dir_fails_when_folder_missing(tmp_path, monkeypatch):
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(tmp_path / "does_not_exist"))

    with pytest.raises(FileNotFoundError):
        get_data_dir()
