"""
Test the multi-corpus (mixture) dataloader: the token-share -> batch-share mapping,
the interleaving pattern, and resume from a composite state.
Everything is built in-process on toy parquet corpora, no network.

python -m pytest tests/test_dataloader_mixture.py -v
"""

import itertools

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanochat.dataloader import (
    _corpus_tokens_per_doc,
    _mixture_batch_pattern,
    _mixture_document_batches,
    tokenizing_distributed_data_loader_with_state_bos_bestfit,
)
from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKENS

EN_DOCS = [
    "The quick brown fox jumps over the lazy dog. " * 4,
    "hello world, hello tokenizer, hello hello hello",
    "Numbers like 12345 and unicode like naive cafe should survive. " * 2,
]
ZH_DOCS = [
    "中国的首都是北京。这是一段用于测试的中文文本。" * 3,
    "人工智能正在改变世界，语言模型需要中文语料。" * 2,
    "一周有七天，一年有十二个月。" * 4,
]

@pytest.fixture(scope="module")
def tokenizer():
    vocab_size = 256 + len(SPECIAL_TOKENS) + 40
    return RustBPETokenizer.train_from_iterator(iter(EN_DOCS + ZH_DOCS), vocab_size)

def write_corpus(directory, docs, num_files=3, docs_per_file=6, row_groups=3):
    """Write a toy corpus in the dataloader's parquet layout (last file is the val split)."""
    directory.mkdir(parents=True, exist_ok=True)
    for file_idx in range(num_files):
        file_docs = docs[file_idx % len(docs):] + docs[:file_idx % len(docs)]
        file_docs = (file_docs * docs_per_file)[:docs_per_file]
        table = pa.table({"text": pa.array(file_docs, type=pa.string())})
        pq.write_table(table, directory / f"shard_{file_idx:05d}.parquet", row_group_size=2)
    return str(directory)

def corpora(tmp_path):
    en = write_corpus(tmp_path / "en", EN_DOCS)
    zh = write_corpus(tmp_path / "zh", ZH_DOCS)
    return [
        {"name": "en", "data_dir": en, "token_share": 0.5},
        {"name": "zh", "data_dir": zh, "token_share": 0.5},
    ]

def test_pattern_batch_shares_follow_token_shares():
    # a document from corpus 0 carries 2x the tokens of one from corpus 1, so equal
    # token shares need twice as many batches from corpus 1
    pattern, counts = _mixture_batch_pattern([0.5, 0.5], [100.0, 50.0], period=1000)
    assert counts == [333, 667]
    assert pattern.count(0) == 333 and pattern.count(1) == 667
    assert len(pattern) == 1000

def test_pattern_is_evenly_interleaved():
    pattern, _ = _mixture_batch_pattern([0.7, 0.3], [100.0, 100.0], period=1000)
    longest_run = max(len(list(group)) for _, group in itertools.groupby(pattern))
    # a block scheduler would have runs of 700; smooth round-robin keeps them tiny
    assert longest_run <= 4

def test_pattern_rejects_vanishing_share():
    with pytest.raises(AssertionError):
        _mixture_batch_pattern([0.999, 0.001], [100.0, 100.0], period=100)

def test_tokens_per_doc_clamps_oversized_documents(tokenizer, tmp_path):
    en = write_corpus(tmp_path / "en", EN_DOCS)
    unclamped = _corpus_tokens_per_doc(tokenizer, en, "train", max_tokens=100_000, sample_docs=4)
    clamped = _corpus_tokens_per_doc(tokenizer, en, "train", max_tokens=4, sample_docs=4)
    assert unclamped > 4
    assert clamped == 4.0

def test_mixture_yields_both_corpora(tokenizer, tmp_path):
    sources = corpora(tmp_path)
    gen = _mixture_document_batches("train", None, 4, tokenizer, sources, max_tokens=128)
    batches = [batch for batch, _ in itertools.islice(gen, 60)]
    assert any(any("中国的首都" in doc for doc in batch) for batch in batches)
    assert any(any("quick brown fox" in doc for doc in batch) for batch in batches)

def test_mixture_resume_replays_the_same_batches(tokenizer, tmp_path):
    sources = corpora(tmp_path)
    gen = _mixture_document_batches("train", None, 4, tokenizer, sources, max_tokens=128)
    batches, states = [], []
    for batch, state in itertools.islice(gen, 25):
        batches.append(batch)
        states.append(state)

    resumed = _mixture_document_batches("train", states[19], 4, tokenizer, sources, max_tokens=128)
    replay = [batch for batch, _ in itertools.islice(resumed, 4)]
    assert replay == batches[20:24]
    # the composite state carries every corpus cursor plus the pattern position
    assert states[19]["mixture_position"] == 20
    assert set(states[19]["mixture_sources"]) == {"en", "zh"}

def test_mixture_rejects_single_corpus_state(tokenizer, tmp_path):
    sources = corpora(tmp_path)
    single_corpus_state = {"pq_idx": 0, "rg_idx": 0, "epoch": 1}
    with pytest.raises(ValueError):
        next(_mixture_document_batches("train", single_corpus_state, 4, tokenizer, sources, max_tokens=128))

def test_loader_runs_with_a_mixture(tokenizer, tmp_path):
    sources = corpora(tmp_path)
    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tokenizer, 2, 32, split="train", device="cpu", mixture=sources)
    x, y, state = next(loader)
    assert tuple(x.shape) == (2, 32) and tuple(y.shape) == (2, 32)
    # filling one batch consumes many document batches, so the pattern has moved on
    assert state["mixture_position"] > 0
    # every row starts with BOS and targets are the next-token shift
    assert (x[:, 0] == tokenizer.get_bos_token_id()).all()

def test_loader_rejects_data_dir_with_mixture(tokenizer, tmp_path):
    sources = corpora(tmp_path)
    with pytest.raises(AssertionError):
        next(tokenizing_distributed_data_loader_with_state_bos_bestfit(
            tokenizer, 2, 32, split="train", device="cpu", data_dir=sources[0]["data_dir"], mixture=sources))
