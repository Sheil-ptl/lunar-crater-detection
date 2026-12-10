"""Tests for run IDs and the results folder each run creates."""

import json
from datetime import datetime

import numpy as np
import pytest
import yaml

from craters.runs import make_run_id, set_seeds, start_run


def test_run_id_has_date_time_name_and_commit():
    run_id = make_run_id("phase1_yolo", "42e2698", dirty=False, now=datetime(2026, 12, 10, 8, 15))
    assert run_id == "20261210-0815-phase1_yolo-42e2698"


def test_run_id_marks_uncommitted_code():
    run_id = make_run_id("phase1_yolo", "42e2698", dirty=True, now=datetime(2026, 12, 10, 8, 15))
    assert run_id.endswith("-42e2698-dirty")


def test_seeds_make_numpy_repeat():
    set_seeds(7)
    first = np.random.rand(3)
    set_seeds(7)
    np.testing.assert_array_equal(np.random.rand(3), first)


def test_start_run_saves_config_and_info(tmp_path):
    config = {"run_name": "test_run", "seed": 1, "tracking": "none"}
    run_id, run_dir = start_run(config, tmp_path / "test.yaml", results_dir=tmp_path / "results")

    assert run_dir == tmp_path / "results" / run_id
    assert yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")) == config
    info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
    assert info["run_id"] == run_id


def test_start_run_never_reuses_a_folder(tmp_path):
    config = {"run_name": "test_run", "seed": 1}
    _, run_dir = start_run(config, tmp_path / "test.yaml", results_dir=tmp_path / "results")
    # Same name in the same minute -> same run ID -> must refuse, not overwrite.
    with pytest.raises(FileExistsError):
        start_run(config, tmp_path / "test.yaml", results_dir=tmp_path / "results")
