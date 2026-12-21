"""
Test the Chinese val provenance guard: val must never read a source shard the
train split trains on (all train files except the reserved last one).

python -m pytest tests/test_zh_data.py -v
"""

import pytest

from nanochat.dataset import check_val_dir_disjoint, write_source_manifest


def write_fake_corpus(directory, source_shards, repo_id="org/dataset", subset="bucket"):
    """Create empty shard_XXXXX.parquet files plus the sources.json manifest."""
    directory.mkdir(parents=True, exist_ok=True)
    for shard in source_shards:
        (directory / f"shard_{shard:05d}.parquet").touch()
    if repo_id is not None:
        write_source_manifest(directory, source_shards, repo_id=repo_id, subset=subset)


def test_val_on_trained_shard_is_rejected(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"
    write_fake_corpus(train, [0, 1, 2]) # trains on 0 and 1; 2 is the reserved last file
    write_fake_corpus(val, [1])
    with pytest.raises(ValueError, match=r"shares source shards \[1\]"):
        check_val_dir_disjoint(str(val), [str(train)])


def test_val_on_reserved_last_shard_is_allowed(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"
    write_fake_corpus(train, [0, 1, 2]) # the loader drops the last file, so 2 is held out
    write_fake_corpus(val, [2])
    check_val_dir_disjoint(str(val), [str(train)])


def test_different_source_is_not_compared(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"
    write_fake_corpus(train, [0, 1, 2], repo_id="org/english")
    write_fake_corpus(val, [0, 1], repo_id="org/chinese")
    # same numeric indices but a different corpus, so no false positive
    check_val_dir_disjoint(str(val), [str(train)])


def test_missing_manifest_skips_the_check(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"
    write_fake_corpus(train, [0, 1], repo_id=None)
    write_fake_corpus(val, [0], repo_id=None)
    check_val_dir_disjoint(str(val), [str(train)])
