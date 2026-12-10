"""Tests for the resume helpers (the training itself isn't unit-tested)."""

import os

import pytest

from craters.models.yolo.train import resume_yolo, wandb_run_id


def test_resume_without_checkpoint_fails_clearly(tmp_path):
    with pytest.raises(FileNotFoundError, match="last.pt"):
        resume_yolo(tmp_path)


def test_wandb_run_id_none_without_wandb_files(tmp_path):
    assert wandb_run_id(tmp_path) is None


def test_wandb_run_id_picks_newest_run(tmp_path):
    for i, run_id in enumerate(["old1234", "new5678"]):
        folder = tmp_path / "wandb" / f"run-2026121{i}_000000-{run_id}"
        folder.mkdir(parents=True)
        path = folder / f"run-{run_id}.wandb"
        path.write_bytes(b"")
        os.utime(path, (1_000_000 + i, 1_000_000 + i))
    assert wandb_run_id(tmp_path) == "new5678"
