#!/bin/bash
# Publish the exported release folder to the Hugging Face Hub through the local proxy.
#
#   scripts/publish_hf.sh <repo_id> [--public]
#
# Example:
#   scripts/publish_hf.sh someone/nanochat-1.4b-d24            # private repo (default)
#   scripts/publish_hf.sh someone/nanochat-1.4b-d24 --public   # public repo
#
# Requires a write token: either already stored by `hf auth login`, or exported as
# HF_TOKEN. The 2.77 GB weights upload as a single LFS file; measured ~28 MB/s
# through the proxy, so roughly two minutes.

set -euo pipefail

REPO_ID="${1:?usage: publish_hf.sh <repo_id> [--public]}"
VISIBILITY="${2:-private}"
RELEASE_DIR="${RELEASE_DIR:-/data/fuping.dfp/probe/hf_release/nanochat-1.4b-d24}"
HF_BIN="${HF_BIN:-/data/fuping.dfp/workspace/nanochat/.venv/bin/hf}"
PY_BIN="${PY_BIN:-/data/fuping.dfp/workspace/nanochat/.venv/bin/python}"

source /data/fuping.dfp/probe/hf_env.sh

if [ ! -f "$RELEASE_DIR/model.safetensors" ] || [ ! -f "$RELEASE_DIR/README.md" ]; then
  echo "release folder is incomplete: $RELEASE_DIR" >&2
  exit 1
fi

echo "endpoint : $HF_ENDPOINT"
echo "proxy    : $HTTPS_PROXY"
echo "repo     : $REPO_ID ($VISIBILITY)"
echo "folder   : $RELEASE_DIR ($(du -sh "$RELEASE_DIR" | cut -f1))"
"$HF_BIN" auth whoami

# `hf repo create` defaults to public even when the intent is a private model, and
# `--exist-ok` does not change the visibility of an existing repo. So create with
# --exist-ok and then set the visibility explicitly; this also repairs a repo that
# was created public by an earlier run.
"$HF_BIN" repo create "$REPO_ID" --repo-type model --exist-ok >/dev/null
"$PY_BIN" - "$REPO_ID" "$VISIBILITY" <<'PY'
import sys
from huggingface_hub import model_info, update_repo_settings

repo_id, visibility = sys.argv[1], sys.argv[2]
is_private = visibility != "public"
if model_info(repo_id).private == is_private:
    print(f"visibility already correct: {'private' if is_private else 'public'}")
else:
    update_repo_settings(repo_id, private=is_private, repo_type="model")
    print(f"visibility set to {'private' if is_private else 'public'}")
PY

"$HF_BIN" upload "$REPO_ID" "$RELEASE_DIR" --repo-type model \
  --exclude "*.pyc" --exclude "__pycache__/*" \
  --commit-message "Add nanochat d24 1.38B base model (step 8352, val bpb 0.6974, CORE 0.2586)"

# Read back the upload: every LFS file must match its local sha256, and the repo
# visibility must be what was asked for.
"$PY_BIN" - "$REPO_ID" "$RELEASE_DIR" "$VISIBILITY" <<'PY'
import hashlib
import os
import sys

from huggingface_hub import HfApi

repo_id, release_dir, visibility = sys.argv[1], sys.argv[2], sys.argv[3]
api = HfApi()
info = api.model_info(repo_id, files_metadata=True)
print(f"repo        : {info.id}")
print(f"visibility  : {'private' if info.private else 'public'} (requested {visibility})")
if info.private != (visibility != "public"):
    raise SystemExit("visibility mismatch")

problems = []
for sibling in info.siblings:
    # .gitattributes is added by the Hub itself (LFS tracking rules), not by us.
    if sibling.rfilename == ".gitattributes":
        print(f"  ok {sibling.rfilename:26s} {sibling.size:>10} bytes [hub-managed]")
        continue
    local = os.path.join(release_dir, sibling.rfilename)
    if not os.path.exists(local):
        problems.append(f"missing locally: {sibling.rfilename}")
        continue
    size = os.path.getsize(local)
    if sibling.size != size:
        problems.append(f"{sibling.rfilename}: size {sibling.size} != {size}")
        continue
    if sibling.lfs is not None:
        digest = hashlib.sha256(open(local, "rb").read()).hexdigest()
        if digest != sibling.lfs.sha256:
            problems.append(f"{sibling.rfilename}: sha256 mismatch")
    print(f"  ok {sibling.rfilename:26s} {size:>10} bytes" + (" [lfs]" if sibling.lfs else ""))
if problems:
    raise SystemExit("upload verification failed:\n  " + "\n  ".join(problems))
print("all files verified")
PY

echo "done: https://huggingface.co/$REPO_ID"
