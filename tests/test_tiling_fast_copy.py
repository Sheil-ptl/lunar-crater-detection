"""Tests for the SSD copy of a tile set (train + val only, never stale)."""

import os

import pytest

from craters.tiling.fast_copy import copy_for_training, training_set_dir


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    """A tiny main tile set (2 train, 1 val, 1 test tile) and an empty fast folder."""
    data_dir, fast_dir = tmp_path / "data", tmp_path / "fast"
    main = data_dir / "processed" / "tiles" / "toy"
    (main / "images").mkdir(parents=True)
    (main / "labels").mkdir()
    fast_dir.mkdir()
    for split, tile_ids in (("train", ["a", "b"]), ("val", ["c"]), ("test", ["t"])):
        for tile_id in tile_ids:
            (main / "images" / f"{tile_id}.png").write_bytes(b"old pixels " + tile_id.encode())
            (main / "labels" / f"{tile_id}.txt").write_text("0 0.5 0.5 0.1 0.1\n")
        (main / f"{split}.txt").write_text("".join(f"./images/{t}.png\n" for t in tile_ids))
    (main / "build_settings.json").write_text('{"tiles": {}}')
    monkeypatch.setenv("CRATERS_DATA_DIR", str(data_dir))
    monkeypatch.setenv("CRATERS_FAST_DIR", str(fast_dir))
    return main, fast_dir


def _rebuild(main):
    """Simulate make_tiles --overwrite: new pixels, build_settings.json rewritten (newer time)."""
    (main / "images" / "a.png").write_bytes(b"new pixels a")
    settings = main / "build_settings.json"
    stat = settings.stat()
    os.utime(settings, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))


def test_copies_train_and_val_but_never_test(dirs):
    main, fast_dir = dirs
    copied = copy_for_training("toy", fast_dir, min_free_gb=0)
    assert sorted(p.name for p in (copied / "images").iterdir()) == ["a.png", "b.png", "c.png"]
    assert not (copied / "test.txt").exists()
    assert training_set_dir("toy") == copied


def test_main_set_used_without_fast_dir(dirs, monkeypatch):
    main, fast_dir = dirs
    copy_for_training("toy", fast_dir, min_free_gb=0)
    monkeypatch.delenv("CRATERS_FAST_DIR")
    assert training_set_dir("toy") == main


def test_unfinished_copy_is_not_used(dirs):
    main, fast_dir = dirs
    copied = copy_for_training("toy", fast_dir, min_free_gb=0)
    (copied / "copied_from.json").unlink()  # as if the copy was cut off
    assert training_set_dir("toy") == main


def test_rebuilt_set_makes_copy_stale_then_recopy_fixes_it(dirs):
    main, fast_dir = dirs
    copied = copy_for_training("toy", fast_dir, min_free_gb=0)
    _rebuild(main)
    assert training_set_dir("toy") == main  # stale copy refused

    copy_for_training("toy", fast_dir, min_free_gb=0)
    assert (copied / "images" / "a.png").read_bytes() == b"new pixels a"  # not skipped
    assert training_set_dir("toy") == copied


def test_refuses_when_drive_would_get_too_full(dirs):
    main, fast_dir = dirs
    with pytest.raises(RuntimeError, match="minimum"):
        copy_for_training("toy", fast_dir, min_free_gb=10**9)
    assert not (fast_dir / "tiles" / "toy" / "images").exists()  # nothing copied
