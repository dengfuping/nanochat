"""
Build the local Chinese corpus shards from Fineweb-Edu-Chinese-V2.1.

Two layouts, because the dataloader reads a directory and treats the last parquet
file as the validation split:

- `--split train` downloads one source shard per output file into
  `$NANOCHAT_BASE_DIR/base_data_zh_train/`, keeping the source index in the name so
  re-runs are idempotent and shards can be added later. The last file of that
  directory is dropped by the train split (same convention as ClimbMix), so ask
  for one more shard than you need.
- `--split val` merges whole source shards into a single
  `$NANOCHAT_BASE_DIR/base_data_zh/shard_00000.parquet` with many row groups, so
  the same `evaluate_bpb` can score Chinese text with the exact same packing and
  a multi-GPU run can shard the row groups. It defaults to source shard 1000, i.e.
  held out from the default `0..999` train download; if you change the train range,
  pass a disjoint `--start-shard`. Building a val shard from a source shard that
  the train split reads fails loudly instead of silently contaminating the eval.

Both layouts write `sources.json` (`repo_id`, `subset`, `source_shards`) so
`check_val_dir_disjoint` can catch an overlapping val directory at eval/train time.

Downloads go straight to the CDN in parallel. `hf_hub_download` is serialised by a
per-repo lock file (0.2 MB/s measured), while eight plain HTTP streams reach ~20 MB/s,
which is the difference between four hours and four minutes for a few hundred shards.

Example:
    source /data/fuping.dfp/probe/hf_env.sh   # proxy for huggingface.co metadata
    export NANOCHAT_BASE_DIR=/data/fuping.dfp/.cache/nanochat
    python -m scripts.zh_data --split train --start-shard 0 --num-shards 1000
    python -m scripts.zh_data --split val   # source shard 1000, held out from 0..999
"""
import os
import time
import shutil
import argparse
import tempfile
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq

from nanochat.common import get_base_dir, print0
from nanochat.dataset import val_train_overlap, write_source_manifest

REPO_ID = "opencsg/Fineweb-Edu-Chinese-V2.1"
SUBSET = "4_5" # the highest educational-score bucket of the corpus
NUM_ROW_GROUPS = 32 # enough row groups that 8 ranks can each shard the val file
TRAIN_DIRNAME = "base_data_zh_train"
VAL_DIRNAME = "base_data_zh"
DEFAULT_VAL_START_SHARD = 1000 # outside the default 0..999 train download, so held out
DOWNLOAD_WORKERS = 8


def shard_url(shard_index):
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    return f"{endpoint}/datasets/{REPO_ID}/resolve/main/{SUBSET}/{shard_index:06d}.parquet"


def download_shard(shard_index, output_path, attempts=5):
    """Download one source shard to output_path (atomically); skip if it is already there."""
    if os.path.exists(output_path):
        return False
    tmp_path = output_path + ".tmp"
    url = shard_url(shard_index)
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as response, open(tmp_path, "wb") as f:
                shutil.copyfileobj(response, f, length=1 << 20)
            # a cached error page is small and would parse as a corrupt parquet later
            with open(tmp_path, "rb") as f:
                head = f.read(4)
                f.seek(-4, os.SEEK_END)
                tail = f.read(4)
            assert head == b"PAR1" and tail == b"PAR1", f"not a parquet file: {shard_index}"
            os.rename(tmp_path, output_path) # atomic: list_parquet_files ignores .tmp
            return True
        except (urllib.error.URLError, OSError, AssertionError) as error:
            print0(f"shard {shard_index} attempt {attempt}/{attempts} failed: {error}")
            time.sleep(2 * attempt)
    raise RuntimeError(f"could not download shard {shard_index}")


def build_train(args):
    output_dir = args.out_dir or os.path.join(get_base_dir(), TRAIN_DIRNAME)
    os.makedirs(output_dir, exist_ok=True)
    shard_indices = range(args.start_shard, args.start_shard + args.num_shards)

    def fetch(shard_index):
        output_path = os.path.join(output_dir, f"shard_{shard_index:05d}.parquet")
        return download_shard(shard_index, output_path)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for done, _ in enumerate(pool.map(fetch, shard_indices), 1):
            if done % 25 == 0:
                print0(f"processed {done}/{args.num_shards} shards")

    files = [f for f in os.listdir(output_dir) if f.endswith(".parquet")]
    source_shards = []
    for filename in files:
        stem = os.path.splitext(filename)[0]
        if stem.startswith("shard_") and stem[len("shard_"):].isdigit():
            source_shards.append(int(stem[len("shard_"):]))
    write_source_manifest(output_dir, source_shards, repo_id=REPO_ID, subset=SUBSET)
    print0(f"Wrote {len(files)} shards to {output_dir} (source shards {min(source_shards)}..{max(source_shards)})")


def build_val(args):
    texts, total_chars = [], 0
    used_shards = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for shard_index in range(args.start_shard, args.start_shard + args.num_shards):
            path = os.path.join(tmp_dir, f"shard_{shard_index:05d}.parquet")
            download_shard(shard_index, path)
            shard_texts = pq.read_table(path, columns=["text"]).column("text").to_pylist()
            texts.extend(shard_texts)
            used_shards.append(shard_index)
            total_chars += sum(len(text) for text in shard_texts)
            print0(f"{SUBSET}/{shard_index:06d}.parquet: {len(shard_texts)} docs, running total {total_chars:,} chars")
            if total_chars >= args.max_chars:
                break

    output_dir = args.out_dir or os.path.join(get_base_dir(), VAL_DIRNAME)
    train_dirs = {os.path.join(get_base_dir(), TRAIN_DIRNAME),
                  os.path.join(os.path.dirname(os.path.abspath(output_dir)), TRAIN_DIRNAME)}
    for train_dir in sorted(train_dirs):
        overlap = val_train_overlap(used_shards, REPO_ID, SUBSET, train_dir)
        if overlap:
            raise ValueError(
                f"val source shards {sorted(overlap)} are trained on by {train_dir}; "
                f"pick a held-out --start-shard (default for val is {DEFAULT_VAL_START_SHARD})"
            )
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "shard_00000.parquet")
    table = pa.table({"text": pa.array(texts, type=pa.string())})
    # one row group per eval rank at least: the dataloader strides row groups across
    # ranks, and a rank with no row group to read would spin forever instead of yielding
    row_group_size = -(-len(texts) // args.num_row_groups) # ceil_div
    # write to a .tmp name first: list_parquet_files ignores anything not ending in .parquet
    tmp_path = output_path + ".tmp"
    pq.write_table(table, tmp_path, row_group_size=row_group_size)
    os.rename(tmp_path, output_path)
    write_source_manifest(output_dir, used_shards, repo_id=REPO_ID, subset=SUBSET)

    num_row_groups = pq.ParquetFile(output_path).num_row_groups
    print0(f"Wrote {len(texts)} docs / {total_chars:,} chars to {output_path}")
    print0(f"Row groups: {num_row_groups} (size {row_group_size})")
    assert num_row_groups >= 8, "too few row groups for distributed bpb evaluation"


def main():
    parser = argparse.ArgumentParser(description="Build local Chinese corpus shards")
    parser.add_argument('--split', choices=['train', 'val'], default='val',
                        help='train: one output file per source shard; val: merge into one packed file')
    parser.add_argument('--start-shard', type=int, default=None,
                        help=f'First source shard to read (default: 0 for train, {DEFAULT_VAL_START_SHARD} for val, '
                             'outside the default 0..999 train download so the val shard is held out)')
    parser.add_argument('--num-shards', type=int, default=1,
                        help='How many source shards to read (train) / at most (val)')
    parser.add_argument('--workers', type=int, default=DOWNLOAD_WORKERS, help='Parallel downloads for --split train')
    parser.add_argument('--max-chars', type=int, default=5_000_000,
                        help='val only: stop once this many characters are collected')
    parser.add_argument('--num-row-groups', type=int, default=NUM_ROW_GROUPS,
                        help='val only: row groups to split the output file into; at least the number of eval ranks')
    parser.add_argument('--out-dir', type=str, default=None, help='Override the output directory')
    args = parser.parse_args()
    if args.split == 'train':
        if args.start_shard is None:
            args.start_shard = 0
        build_train(args)
    else:
        if args.start_shard is None:
            args.start_shard = DEFAULT_VAL_START_SHARD
        build_val(args)


if __name__ == "__main__":
    main()
