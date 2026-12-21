"""
Train a tokenizer using our own BPE Tokenizer library.
In the style of GPT-4 tokenizer.

By default this trains on the English ClimbMix corpus. Pass `--extra-dir` to mix in a
second corpus (e.g. Chinese) as a fraction of the characters, which is what gives the
vocabulary merges for that language: a tokenizer trained only on English spends all of
its merges on English and encodes Chinese at ~2.5 tokens per character.

Example (48k bilingual vocabulary written next to the old one, not over it):
    python -m scripts.tok_train --vocab-size 49152 \
        --extra-dir $NANOCHAT_BASE_DIR/base_data_zh_train --extra-chars-fraction 0.35 \
        --output-dir $NANOCHAT_BASE_DIR/tokenizer_zh48k
"""
import os
import time
import argparse
import torch
from nanochat.tokenizer import RustBPETokenizer
from nanochat.common import get_base_dir
from nanochat.dataset import parquets_iter_batched

# -----------------------------------------------------------------------------
# Parse command line arguments

parser = argparse.ArgumentParser(description='Train a BPE tokenizer')
parser.add_argument('--max-chars', type=int, default=2_000_000_000, help='Maximum characters to train on (default: 2B)')
parser.add_argument('--doc-cap', type=int, default=10_000, help='Maximum characters per document (default: 10,000)')
parser.add_argument('--vocab-size', type=int, default=32768, help='Vocabulary size (default: 32768 = 2^15)')
parser.add_argument('--data-dir', type=str, default=None, help='Primary corpus directory (default: the English ClimbMix corpus)')
parser.add_argument('--extra-dir', type=str, default=None, help='Second corpus directory to mix in (e.g. the Chinese train shards)')
parser.add_argument('--extra-chars-fraction', type=float, default=0.35,
                    help='Target share of characters drawn from --extra-dir (default: 0.35)')
parser.add_argument('--output-dir', type=str, default=None,
                    help='Where to write tokenizer.pkl and token_bytes.pt (default: $NANOCHAT_BASE_DIR/tokenizer)')
args = parser.parse_args()
print(f"max_chars: {args.max_chars:,}")
print(f"doc_cap: {args.doc_cap:,}")
print(f"vocab_size: {args.vocab_size:,}")
print(f"extra_chars_fraction: {args.extra_chars_fraction}")

# -----------------------------------------------------------------------------
# Text iterator

def doc_stream(data_dir):
    """Yield documents from one corpus, in parquet order."""
    for batch in parquets_iter_batched(split="train", data_dir=data_dir):
        for doc in batch:
            yield doc

def text_iterator():
    """
    1) Draw documents from the primary corpus and, optionally, the extra corpus,
       keeping the extra corpus at roughly `--extra-chars-fraction` of the characters
    2) Crop every document to args.doc_cap characters
    3) Break when we've seen args.max_chars characters

    The ratio is tracked by characters rather than tokens on purpose: it is cheap,
    exact, and the point is to give the extra language enough of the merge budget
    rather than to match the pretraining token mixture.
    """
    primary = doc_stream(args.data_dir)
    extra = doc_stream(args.extra_dir) if args.extra_dir else None
    primary_done = False
    extra_done = extra is None
    nchars = extra_chars = 0

    while nchars < args.max_chars:
        want_extra = (
            extra is not None and not extra_done
            and (primary_done or extra_chars < args.extra_chars_fraction * nchars)
        )
        stream = extra if want_extra else primary
        doc = next(stream, None)
        if doc is None:
            if stream is extra:
                extra_done = True
            else:
                primary_done = True
            if primary_done and extra_done:
                return
            continue
        if stream is extra:
            extra_chars += len(doc)
        if len(doc) > args.doc_cap:
            doc = doc[:args.doc_cap]
        nchars += len(doc)
        yield doc

text_iter = text_iterator()

# -----------------------------------------------------------------------------
# Train the tokenizer
t0 = time.time()
tokenizer = RustBPETokenizer.train_from_iterator(text_iter, args.vocab_size)
t1 = time.time()
train_time = t1 - t0
print(f"Training time: {train_time:.2f}s")

# -----------------------------------------------------------------------------
# Save the tokenizer to disk
base_dir = get_base_dir()
tokenizer_dir = args.output_dir or os.path.join(base_dir, "tokenizer")
tokenizer.save(tokenizer_dir)

# -----------------------------------------------------------------------------
# Quick inline sanity check
test_text = """Hello world! This is a test.
Numbers: 123, 4567, 89
Contractions: I'm, you're, it's
Special chars: @#$%^&*()
Unicode: 你好世界 🌍"""
encoded = tokenizer.encode(test_text)
decoded = tokenizer.decode(encoded)
assert decoded == test_text

# -----------------------------------------------------------------------------
# One more thing: we wish to cache a mapping from token id to number of bytes of that token
# for efficient evaluation of bits per byte. Unlike the typical mean loss, this
# allows us to report a loss that is invariant to the vocab size of the tokenizer.
# The bits per byte on the validation set is then one of the primary metrics we care about.
vocab_size = tokenizer.get_vocab_size()
special_ids = set(tokenizer.encode_special(s) for s in tokenizer.get_special_tokens())
token_bytes = []
for token_id in range(vocab_size):
    if token_id in special_ids:
        token_bytes.append(0) # special tokens are not counted
    else:
        # use the raw bytes of the token: decoding to a string first corrupts
        # tokens that are not valid standalone UTF-8 (e.g. the raw bytes >= 0x80)
        num_bytes = len(tokenizer.decode_single_token_bytes(token_id))
        token_bytes.append(num_bytes)
token_bytes = torch.tensor(token_bytes, dtype=torch.int32, device='cpu')
token_bytes_path = os.path.join(tokenizer_dir, "token_bytes.pt")
with open(token_bytes_path, "wb") as f:
    torch.save(token_bytes, f)
print(f"Saved token_bytes to {token_bytes_path}")

# -----------------------------------------------------------------------------
# Report the compression on both languages: this is the whole point of the retrain
for label, text in [
    ("en", "The capital of France is Paris, and the population of the city is about 2.1 million."),
    ("zh", "中国的首都是北京，这座城市有两千多万人口。人工智能正在改变世界。"),
]:
    ids = tokenizer.encode(text)
    print(f"compression[{label}]: {len(ids)} tokens / {len(text)} chars = {len(ids) / len(text):.3f} tokens/char")
