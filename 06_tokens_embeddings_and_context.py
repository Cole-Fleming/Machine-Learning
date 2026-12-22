"""
================================================================================
CHAPTER 6: TOKENIZATION, EMBEDDINGS, AND POSITIONAL ENCODING
================================================================================

In Chapter 5, our Bigram model used single characters (`'a'`, `'b'`, ...).
Real LLMs don't operate on raw characters (too long/slow) or whole dictionary
words (too many rare words, typos, and code symbols). They use **Subword
Tokenization**—most famously **BPE (Byte-Pair Encoding)**.

Once text becomes a list of integer Token IDs like `[15496, 995]`, how do we
turn an integer ID into a vector of floats that a neural network can process?
We use a **Learned Embedding Table**, plus **Positional Encoding**.

In this chapter, you will learn:
  1. How **BPE (Byte-Pair Encoding)** builds a subword vocabulary from data.
  2. **Embeddings**: why `E[token_id]` is mathematically identical to a matrix
     multiply with a one-hot vector, just `O(1)` instead of `O(vocab_size)`.
  3. **Positional Encoding**: why neural networks that process tokens in
     parallel are blind to word order unless we explicitly inject position.
"""

import math
import random
from collections import Counter
from typing import Dict, List, Tuple


# ==============================================================================
# SECTION 1: SUBWORD TOKENIZATION (MINI BYTE-PAIR ENCODING / BPE)
# ==============================================================================
#
# Imagine how BPE works in ~30 lines of Python:
#   1. Start with a sequence of basic symbols (e.g., UTF-8 bytes or characters).
#   2. Count every adjacent pair `(a, b)` in the corpus.
#   3. Find the MOST FREQUENT pair `(a, b)` and mint a brand-new token ID for
#      the merged pair `ab`.
#   4. Replace all occurrences of `(a, b)` with the new ID.
#   5. Repeat `num_merges` times!
#
# Result:
#   - Common words like `" the"` become a SINGLE token.
#   - Rare words like `"unbelievable"` split into meaningful subwords:
#     `["un", "believ", "able"]`.
#   - Unknown words never cause `<UNK>` errors because you can always fall
#     back to individual characters/bytes!


def get_pair_counts(ids: List[int]) -> Counter:
    """Count frequency of every adjacent (id1, id2) pair."""
    return Counter(zip(ids, ids[1:]))


def merge_pair(ids: List[int], pair: Tuple[int, int], new_id: int) -> List[int]:
    """Replace every occurrence of `pair` in `ids` with `new_id`."""
    out: List[int] = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train_bpe(text: str, num_merges: int = 10) -> Tuple[List[int], Dict[Tuple[int, int], int]]:
    """
    Learn `num_merges` BPE merge rules from raw text (starting from UTF-8 bytes).
    GPT-2 / GPT-4 use this exact algorithm with ~50,000 to ~100,000 merges!
    """
    ids = list(text.encode("utf-8"))  # Raw bytes: integers 0..255
    merges: Dict[Tuple[int, int], int] = {}

    for step in range(num_merges):
        counts = get_pair_counts(ids)
        if not counts:
            break
        best_pair = max(counts, key=counts.get)
        new_id = 256 + step
        ids = merge_pair(ids, best_pair, new_id)
        merges[best_pair] = new_id

    return ids, merges


# ==============================================================================
# SECTION 2: EMBEDDINGS (TURNING INTEGER IDs INTO MEANINGFUL VECTORS)
# ==============================================================================
#
# CRITICAL INSIGHT: Never feed a raw Token ID (like `42` or `15496`) directly
# as a float into a linear layer! Why? Because Token `42` is NOT "twice as
# large" as Token `21`, and Token `42` is NOT "closer" to `43` than to `999`.
# Token IDs are arbitrary enum/dictionary keys, not numbers on a number line.
#
# Instead, we create an **Embedding Matrix** `E` of shape `(vocab_size, d_model)`:
#   - `E` is a lookup table (an array of `vocab_size` vectors, each of length `d_model`).
#   - To embed `token_id`, you simply index row `E[token_id]`.
#   - Those vectors start random, and **backpropagation updates them**!
#
# Over training, words that appear in similar contexts ("dog", "cat", "puppy")
# naturally migrate to nearby regions of this `d_model`-dimensional space.
#
# Note: Indexing `E[token_id]` is mathematically identical to multiplying a
# "one-hot vector" `[0, 0, ..., 1, ..., 0]` by `E`, just without wasting time
# multiplying by all those zeros.


def make_embedding_table(vocab_size: int, d_model: int) -> List[List[float]]:
    """Create a (vocab_size, d_model) table of random initial vectors."""
    return [
        [random.gauss(0.0, 0.1) for _ in range(d_model)]
        for _ in range(vocab_size)
    ]


# ==============================================================================
# SECTION 3: POSITIONAL ENCODING (WHY WORD ORDER MUST BE ADDED)
# ==============================================================================
#
# Suppose we embed a 3-token sentence `["dog", "bites", "man"]` by looking up
# `E[id]` for each token. We now have a matrix of shape `(3, d_model)`.
#
# Here is a subtle trap: in Chapter 7, Self-Attention compares every token
# against every other token like a SET, not a sequence. Without position info,
# `"dog bites man"` and `"man bites dog"` would look identical to Attention!
#
# THE FIX: Create a second embedding table `P` of shape `(max_seq_len, d_model)`
# (or a mathematical sine/cosine formula). For a token at index `pos` (`0, 1, 2...`):
#
#   input_vector[pos] = TokenEmbedding[token_id] + PositionEmbedding[pos]
#
# Yes, we literally **add** the two vectors element-wise! In high-dimensional
# spaces (e.g., `d_model = 768`), adding two vectors preserves both pieces of
# information cleanly for downstream linear layers to read.


def sinusoidal_position_encoding(max_len: int, d_model: int) -> List[List[float]]:
    """
    The original 2017 Transformer ("Attention Is All You Need") positional
    encoding using sine/cosine waves of different frequencies (like a binary
    clock, where fast dimensions tick every token and slow ones track paragraphs).
    (GPT-2 uses a learned lookup table `P[pos]` instead—both work great!)
    """
    pe: List[List[float]] = []
    for pos in range(max_len):
        row: List[float] = []
        for i in range(d_model):
            # Pair of (sin, cos) at exponentially decreasing frequencies
            angle = pos / (10000.0 ** ((2 * (i // 2)) / d_model))
            row.append(math.sin(angle) if i % 2 == 0 else math.cos(angle))
        pe.append(row)
    return pe


def embed_sequence(
    token_ids: List[int],
    token_table: List[List[float]],
    pos_table: List[List[float]],
) -> List[List[float]]:
    """
    Convert a sequence of token IDs (length T) into a (T, d_model) matrix
    ready to enter a Transformer block.
    """
    assert len(token_ids) <= len(pos_table), "Sequence exceeds max context length!"
    result: List[List[float]] = []
    for pos, tok_id in enumerate(token_ids):
        tok_vec = token_table[tok_id]
        pos_vec = pos_table[pos]
        combined = [t + p for t, p in zip(tok_vec, pos_vec)]
        result.append(combined)
    return result


# ==============================================================================
# WHAT TO GLEAN FOR LLMs
# ==============================================================================
#
# 1. Tokenization explains many "quirks" of LLMs: why they sometimes struggle
#    to count letters in a word (they see subword IDs, not characters!), or
#    why trailing spaces change token IDs (`"hello"` vs `" hello"`).
# 2. Every LLM has a hard `max_context_length` (e.g., 8k, 128k) because of
#    positional encoding limits and Attention's `O(T^2)` memory cost.
# 3. The very first line of a Transformer's `forward(token_ids)` method is:
#      `x = tok_emb(token_ids) + pos_emb(positions)`  # shape: (T, d_model)
#    Now `x` is a `(T, d_model)` matrix—ready for Chapter 7: Self-Attention!


if __name__ == "__main__":
    random.seed(42)
    print("--- Chapter 6 Demo: BPE Tokenization & Embeddings ---")

    sample_text = (
        "the cat sat on the mat. the cat ate the rat. "
        "the rat sat on the mat."
    )
    raw_bytes = list(sample_text.encode("utf-8"))
    compressed_ids, merges = train_bpe(sample_text, num_merges=12)

    print(f"Raw UTF-8 byte length: {len(raw_bytes)} tokens")
    print(f"After 12 BPE merges:   {len(compressed_ids)} tokens")
    print(f"First 5 merged pairs:  {list(merges.items())[:5]}")

    # Now embed the first 6 tokens into d_model = 8 dimensional vectors
    d_model = 8
    vocab_size = 256 + len(merges)
    tok_emb = make_embedding_table(vocab_size, d_model)
    pos_emb = sinusoidal_position_encoding(max_len=64, d_model=d_model)

    seq_matrix = embed_sequence(compressed_ids[:6], tok_emb, pos_emb)
    print(f"\nEmbedded sequence shape: ({len(seq_matrix)}, {len(seq_matrix[0])})  (T=6, d_model=8)")
    print(f"Token 0 vector (rounded): {[round(v, 3) for v in seq_matrix[0]]}")
