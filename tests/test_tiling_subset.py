"""Tests for the training dataset files (train + val only, optional random subset)."""

import pytest
import yaml

from craters.models.yolo.train import check_tracking
from craters.tiling.subset import write_training_dataset


@pytest.fixture
def set_dir(tmp_path):
    """A tile set folder with just its split lists (no images needed)."""
    for split, n in (("train", 50), ("val", 20), ("test", 20)):
        lines = [f"./images/{split}_{i:03d}.png" for i in range(n)]
        (tmp_path / f"{split}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tmp_path


def _read_list(path):
    return path.read_text(encoding="utf-8").splitlines()


def test_subset_has_requested_size_and_only_its_split(set_dir):
    write_training_dataset(set_dir, "debug", {"train": 10, "val": 5}, seed=42)
    train = _read_list(set_dir / "train_debug.txt")
    val = _read_list(set_dir / "val_debug.txt")
    assert len(train) == len(set(train)) == 10
    assert len(val) == 5
    assert all("/train_" in line for line in train)
    assert all("/val_" in line for line in val)


def test_subset_is_same_for_same_seed(set_dir):
    write_training_dataset(set_dir, "a", {"train": 10}, seed=42)
    write_training_dataset(set_dir, "b", {"train": 10}, seed=42)
    write_training_dataset(set_dir, "c", {"train": 10}, seed=43)
    assert _read_list(set_dir / "train_a.txt") == _read_list(set_dir / "train_b.txt")
    assert _read_list(set_dir / "train_a.txt") != _read_list(set_dir / "train_c.txt")


def test_dataset_file_never_lists_test(set_dir):
    path = write_training_dataset(set_dir, "full", {"train": None, "val": None}, seed=42)
    dataset = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert "test" not in dataset
    assert dataset["train"] == "train_full.txt"
    # None keeps the whole split.
    assert _read_list(set_dir / "train_full.txt") == _read_list(set_dir / "train.txt")
    listed = _read_list(set_dir / "train_full.txt") + _read_list(set_dir / "val_full.txt")
    assert not any("/test_" in line for line in listed)


def test_asking_for_too_many_tiles_fails(set_dir):
    with pytest.raises(ValueError, match="has 50"):
        write_training_dataset(set_dir, "big", {"train": 51}, seed=42)


@pytest.mark.parametrize("value", ["none", "wandb"])
def test_tracking_accepts_known_values(value):
    assert check_tracking(value) == value


@pytest.mark.parametrize("value", ["wandB", "", "tensorboard"])
def test_tracking_rejects_typos(value):
    with pytest.raises(ValueError, match="tracking"):
        check_tracking(value)
