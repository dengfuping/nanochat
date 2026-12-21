"""
Distributed dataloaders for pretraining.

BOS-aligned bestfit:
   - Every row starts with BOS token
   - Documents packed using best-fit algorithm to minimize cropping
   - When no document fits remaining space, crops a document to fill exactly
   - 100% utilization (no padding), ~35% tokens cropped at T=2048

Compared to the original tokenizing_distributed_data_loader:
BOS-aligned loses ~35% of tokens to cropping, but ensures that
there are fewer "confusing" tokens in the train/val batches as every token can
now attend back to the BOS token and sees the full context of the document.

Fallback to the original if you have very limited data AND long documents:
https://github.com/karpathy/nanochat/blob/3c3a3d7/nanochat/dataloader.py#L78-L117
"""

import torch
import pyarrow.parquet as pq

from nanochat.common import get_dist_info, print0
from nanochat.dataset import list_parquet_files

def _document_batches(split, resume_state_dict, tokenizer_batch_size, data_dir=None):
    """
    Infinite iterator over document batches (list of text strings) from parquet files.

    Handles DDP sharding and approximate resume. Each yield is (text_batch, state_dict)
    where text_batch is a list of document strings, and state_dict tracks (pq_idx, rg_idx)
    position for resumption plus epoch (how many times we've cycled through the dataset,
    starts at 1). The state is opaque to the caller so a mixture of corpora can nest it.
    """
    ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()

    warn_on_legacy = ddp_rank == 0 and split == "train" # rank 0 on train split will warn on legacy
    parquet_paths = list_parquet_files(data_dir, warn_on_legacy=warn_on_legacy)
    assert len(parquet_paths) != 0, "No dataset parquet files found, did you run dataset.py?"
    parquet_paths = parquet_paths[:-1] if split == "train" else parquet_paths[-1:]

    resume_pq_idx = resume_state_dict["pq_idx"] if resume_state_dict is not None else 0
    resume_rg_idx = resume_state_dict["rg_idx"] if resume_state_dict is not None else None
    resume_epoch = resume_state_dict.get("epoch", 1) if resume_state_dict is not None else 1
    first_pass = True
    pq_idx = resume_pq_idx
    epoch = resume_epoch

    while True:  # iterate infinitely (multi-epoch)
        pq_idx = resume_pq_idx if first_pass else 0
        while pq_idx < len(parquet_paths):
            filepath = parquet_paths[pq_idx]
            pf = pq.ParquetFile(filepath)
            # Start from resume point if resuming on same file, otherwise from DDP rank
            if first_pass and (resume_rg_idx is not None) and (pq_idx == resume_pq_idx):
                base_idx = resume_rg_idx // ddp_world_size
                base_idx += 1  # advance by 1 so we don't repeat data after resuming
                rg_idx = base_idx * ddp_world_size + ddp_rank
                if rg_idx >= pf.num_row_groups:
                    pq_idx += 1
                    continue
                resume_rg_idx = None  # only do this once
            else:
                rg_idx = ddp_rank
            while rg_idx < pf.num_row_groups:
                rg = pf.read_row_group(rg_idx)
                batch = rg.column('text').to_pylist()
                for i in range(0, len(batch), tokenizer_batch_size):
                    yield batch[i:i+tokenizer_batch_size], {"pq_idx": pq_idx, "rg_idx": rg_idx, "epoch": epoch}
                rg_idx += ddp_world_size
            pq_idx += 1
        first_pass = False
        epoch += 1


def _corpus_tokens_per_doc(tokenizer, data_dir, split, max_tokens, sample_docs=1024,
                           file_samples=8, tokenizer_threads=8):
    """
    Mean number of tokens a document from this corpus contributes to a packed row.

    The best-fit packer never trains on more than `max_tokens` tokens from one document
    (it crops the rest), so clamp there: without the clamp the Chinese token share would
    be overestimated and the realized mixture would drift away from the requested one.

    Both file and row group are sampled with a stride: document lengths vary a lot across
    a corpus, and a single row group from the first shard under-predicted the Chinese
    share by enough to land a 30% mix at 37% in a 327k-token check.
    """
    parquet_paths = list_parquet_files(data_dir)
    parquet_paths = parquet_paths[:-1] if split == "train" else parquet_paths[-1:]
    assert len(parquet_paths) != 0, f"No parquet files in {data_dir}"
    file_stride = max(1, len(parquet_paths) // file_samples)
    file_paths = parquet_paths[::file_stride][:file_samples]
    per_sample = max(1, sample_docs // (len(file_paths) * 3))

    docs = []
    for filepath in file_paths:
        pf = pq.ParquetFile(filepath)
        for rg_idx in sorted({0, pf.num_row_groups // 2, pf.num_row_groups - 1}):
            docs.extend(pf.read_row_group(rg_idx).column('text').to_pylist()[:per_sample])
    docs = docs[:sample_docs]
    token_lists = tokenizer.encode(docs, num_threads=tokenizer_threads)
    return sum(min(len(tokens), max_tokens) for tokens in token_lists) / len(token_lists)

def _mixture_batch_pattern(token_shares, tokens_per_doc, period=1000):
    """
    Turn requested token shares into a repeating pattern of corpus indices.

    A batch of documents is a fixed number of documents, not a fixed number of tokens,
    and the corpora have very different tokens per document, so the batch share is
    proportional to token_share / tokens_per_doc. The integer counts are distributed
    evenly over the period with smooth weighted round-robin, which keeps the languages
    interleaved at a step-sized granularity instead of alternating in long blocks.
    """
    raw = [share / tpd for share, tpd in zip(token_shares, tokens_per_doc)]
    total = sum(raw)
    scaled = [value / total * period for value in raw]
    counts = [int(value) for value in scaled]
    by_remainder = sorted(range(len(scaled)), key=lambda i: scaled[i] - counts[i], reverse=True)
    for i in by_remainder[:period - sum(counts)]:
        counts[i] += 1
    assert all(count > 0 for count in counts), f"mixture period too short for these shares: {counts}"

    pattern = []
    current = [0] * len(counts)
    for _ in range(period):
        for i in range(len(counts)):
            current[i] += counts[i]
        best = max(range(len(counts)), key=lambda i: (current[i], -i)) # lower index wins ties
        current[best] -= period
        pattern.append(best)
    return pattern, counts

def _mixture_document_batches(split, resume_state_dict, tokenizer_batch_size, tokenizer, corpora, max_tokens):
    """
    Infinite iterator over document batches drawn from several corpora by token share.

    `corpora` is a list of {"name", "data_dir", "token_share"}. Each corpus keeps its own
    (pq_idx, rg_idx, epoch) cursor and DDP sharding, and the composite state carries the
    position in the interleaving pattern plus every cursor, so a resumed run continues
    both the language mix and each corpus where it stopped.
    """
    assert split == "train", "mix corpora for training only; validate on one corpus at a time"
    names = [corpus["name"] for corpus in corpora]
    assert len(set(names)) == len(names), f"duplicate corpus names: {names}"
    assert all(corpus["token_share"] > 0 for corpus in corpora), "every corpus needs a positive token share"

    tokens_per_doc = [
        _corpus_tokens_per_doc(tokenizer, corpus["data_dir"], split, max_tokens)
        for corpus in corpora
    ]
    pattern, counts = _mixture_batch_pattern([corpus["token_share"] for corpus in corpora], tokens_per_doc)
    ddp_rank = get_dist_info()[1]
    if ddp_rank == 0:
        for corpus, tpd, count in zip(corpora, tokens_per_doc, counts):
            print0(f"mixture: {corpus['name']} token_share={corpus['token_share']:.3f} "
                   f"tokens/doc={tpd:.0f} -> {count}/{len(pattern)} batches ({corpus['data_dir']})")

    resume_sources, position = {}, 0
    if resume_state_dict is not None:
        if "mixture_position" not in resume_state_dict:
            raise ValueError(
                "checkpoint has a single-corpus dataloader state but this run uses --data-mixture; "
                "resume a mixture run, or start a new model tag"
            )
        position = resume_state_dict["mixture_position"]
        resume_sources = resume_state_dict["mixture_sources"]

    generators = [
        _document_batches(split, resume_sources.get(corpus["name"]), tokenizer_batch_size,
                          data_dir=corpus["data_dir"])
        for corpus in corpora
    ]
    latest = {name: resume_sources.get(name) for name in names}

    while True:
        idx = pattern[position % len(pattern)]
        position += 1
        batch, source_state = next(generators[idx])
        latest[names[idx]] = source_state
        yield batch, {"mixture_position": position, "mixture_sources": dict(latest)}

def tokenizing_distributed_data_loader_with_state_bos_bestfit(
    tokenizer, B, T, split,
    tokenizer_threads=4, tokenizer_batch_size=128,
    device="cuda", resume_state_dict=None,
    buffer_size=1000, data_dir=None, mixture=None
):
    """
    BOS-aligned dataloader with Best-Fit Cropping.

    Reduces token waste compared to simple greedy cropping by searching a buffer
    for documents that fit well, while maintaining 100% utilization (no padding).

    Algorithm for each row:
    1. From buffered docs, pick the LARGEST doc that fits entirely
    2. Repeat until no doc fits
    3. When nothing fits, crop a doc to fill remaining space exactly

    Key properties:
    - Every row starts with BOS
    - 100% utilization (no padding, every token is trained on)
    - Approximately 35% of all tokens are discarded due to cropping

    Data source: `data_dir` points at one corpus (default: the English ClimbMix corpus)
    and is also what validation uses; `mixture` interleaves several corpora for training
    by token share (see `_mixture_document_batches`).
    """
    assert split in ["train", "val"], "split must be 'train' or 'val'"
    assert not (data_dir and mixture), "pass either data_dir or mixture, not both"

    row_capacity = T + 1
    if mixture is not None:
        batches = _mixture_document_batches(split, resume_state_dict, tokenizer_batch_size,
                                            tokenizer, mixture, max_tokens=T)
    else:
        # data_dir defaults to the English ClimbMix corpus; pass a directory to score
        # bits per byte on a different corpus with the exact same packing
        batches = _document_batches(split, resume_state_dict, tokenizer_batch_size, data_dir=data_dir)
    bos_token = tokenizer.get_bos_token_id()
    doc_buffer = []
    state_dict = None

    def refill_buffer():
        nonlocal state_dict
        doc_batch, state_dict = next(batches)
        token_lists = tokenizer.encode(doc_batch, prepend=bos_token, num_threads=tokenizer_threads)
        for tokens in token_lists:
            doc_buffer.append(tokens)

    # Pre-allocate buffers once: layout is [inputs (B*T) | targets (B*T)]
    # This gives us contiguous views and a single HtoD transfer
    use_cuda = device == "cuda"
    row_buffer = torch.empty((B, row_capacity), dtype=torch.long) # for building rows without creating Python lists
    cpu_buffer = torch.empty(2 * B * T, dtype=torch.long, pin_memory=use_cuda) # staging area (CPU)
    gpu_buffer = torch.empty(2 * B * T, dtype=torch.long, device=device) # on-device buffer
    cpu_inputs = cpu_buffer[:B * T].view(B, T) # a few views into these buffers just for convenience
    cpu_targets = cpu_buffer[B * T:].view(B, T)
    inputs = gpu_buffer[:B * T].view(B, T)
    targets = gpu_buffer[B * T:].view(B, T)

    while True:
        for row_idx in range(B):
            pos = 0
            while pos < row_capacity:
                # Ensure buffer has documents
                while len(doc_buffer) < buffer_size:
                    refill_buffer()

                remaining = row_capacity - pos

                # Find largest doc that fits entirely
                best_idx = -1
                best_len = 0
                for i, doc in enumerate(doc_buffer):
                    doc_len = len(doc)
                    if doc_len <= remaining and doc_len > best_len:
                        best_idx = i
                        best_len = doc_len

                if best_idx >= 0:
                    doc = doc_buffer.pop(best_idx)
                    doc_len = len(doc)
                    row_buffer[row_idx, pos:pos + doc_len] = torch.tensor(doc, dtype=torch.long)
                    pos += doc_len
                else:
                    # No doc fits - crop shortest in buffer to fill remaining and minimize waste
                    shortest_idx = min(range(len(doc_buffer)), key=lambda i: len(doc_buffer[i]))
                    doc = doc_buffer.pop(shortest_idx)
                    row_buffer[row_idx, pos:pos + remaining] = torch.tensor(doc[:remaining], dtype=torch.long)
                    pos += remaining

        # Copy to pinned CPU buffer, then single HtoD transfer
        cpu_inputs.copy_(row_buffer[:, :-1])
        cpu_targets.copy_(row_buffer[:, 1:])

        # Single HtoD copy into persistent GPU buffer and yield
        gpu_buffer.copy_(cpu_buffer, non_blocking=use_cuda)
        yield inputs, targets, state_dict

def tokenizing_distributed_data_loader_bos_bestfit(*args, **kwargs):
    """Helper that omits state_dict from yields."""
    for inputs, targets, state_dict in tokenizing_distributed_data_loader_with_state_bos_bestfit(*args, **kwargs):
        yield inputs, targets
