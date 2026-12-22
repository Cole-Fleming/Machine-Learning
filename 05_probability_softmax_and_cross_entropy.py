"""
================================================================================
CHAPTER 5: LOGITS, SOFTMAX, CROSS-ENTROPY, AND YOUR FIRST LANGUAGE MODEL
================================================================================

In Chapters 1-4, we predicted continuous numbers (price, XOR).
An LLM does NOT predict a continuous number. An LLM solves a **massive
classification problem**: given a vocabulary of V tokens (say, 50,000),
assign a probability to EVERY token for "what comes next?"

In this chapter, you will learn:
  1. **Logits**: raw, unbounded scores output by a model's final linear layer.
  2. **Softmax**: turning raw logits into a valid probability distribution
     (all positive, summing to 1.0) — plus the numerical stability trick.
  3. **Cross-Entropy Loss**: `-log(p_target)` — the universal loss function of
     every LLM, and why **Perplexity** (`exp(loss)`) is so intuitive.
  4. **Temperature Sampling**: how ChatGPT controls creativity vs. determinism.
  5. A complete, trainable **Next-Character Language Model** built from scratch!
"""

import math
import random
from typing import Dict, List


# ==============================================================================
# SECTION 1: LOGITS & SOFTMAX (RAW SCORES -> PROBABILITIES)
# ==============================================================================
#
# A neural network's final layer outputs raw scores called **logits**, e.g.:
#   logits = [2.0, 1.0, -0.5]  for ["apple", "banana", "zebra"]
#
# Logits can be negative, zero, or huge, and they don't sum to 1.
# To turn logits into probabilities, we apply **Softmax**:
#   prob[i] = exp(logit[i]) / sum(exp(logit[j]) for all j)
#
# Why `exp(x)` (e^x)?
#   1. `e^x` is ALWAYS strictly positive (even for negative logits).
#   2. `e^x` exaggerates differences: a slightly higher logit gets a much
#      higher probability.
#   3. Dividing by the sum guarantees all probabilities sum to 1.0.
#
# THE NUMERICAL STABILITY TRICK (CRITICAL ENGINEERING DETAIL):
#   What if a logit is `1000.0`? `math.exp(1000.0)` throws `OverflowError`!
#   Algebraic rescue: subtracting a constant `C` from all logits does NOT
#   change Softmax at all, because `exp(x - C) / sum(exp(y - C))` cancels `e^-C`!
#   So we ALWAYS subtract `max(logits)` first. Now the largest exponent is
#   `exp(0) = 1.0`—guaranteed never to overflow!


def softmax(logits: List[float], temperature: float = 1.0) -> List[float]:
    """Convert raw logits into a probability distribution safely."""
    assert temperature > 0.0, "Temperature must be > 0"
    scaled = [z / temperature for z in logits]
    max_z = max(scaled)  # Numerical stability trick!
    exps = [math.exp(z - max_z) for z in scaled]
    total = sum(exps)
    return [e / total for e in exps]


# ==============================================================================
# SECTION 2: CROSS-ENTROPY LOSS & PERPLEXITY
# ==============================================================================
#
# Suppose the true next token is index `target = 0` ("apple"), and our model
# assigned probability `p = probs[target]`.
#
# How should we score `p`?
#   Cross-Entropy Loss = -log(p)   (natural log, base e)
#
# Look at the behavior of `-log(p)`:
#   - If model is confident & RIGHT (`p = 0.99`): `-log(0.99) = 0.01` (tiny loss!)
#   - If model is unsure (`p = 0.50`):          `-log(0.50) = 0.69`
#   - If model is confident & WRONG (`p = 0.001`): `-log(0.001) = 6.91` (HUGE penalty!)
#   - If `p = 0.0`: `-log(0) = +infinity` (so we clamp `p` with a tiny `1e-12`).
#
# WHAT IS PERPLEXITY?
#   `perplexity = exp(average_cross_entropy_loss)`
#   Intuition: If an LLM has a perplexity of 12, it means on average the model
#   is as uncertain as if it were guessing uniformly among 12 equally likely
#   tokens. Lower is better (1.0 = perfect prediction).


def cross_entropy_loss(probs: List[float], target_idx: int) -> float:
    """Negative log-likelihood of the true target token."""
    p_target = max(probs[target_idx], 1e-12)
    return -math.log(p_target)


# ==============================================================================
# SECTION 3: TEMPERATURE & SAMPLING (HOW AN LLM GENERATES TEXT)
# ==============================================================================
#
# Once an LLM outputs `probs`, it doesn't always pick `argmax(probs)` (the
# single highest-probability token), because greedy decoding is repetitive
# and boring. Instead, it *samples* randomly weighted by `probs`.
#
# `temperature` divides the logits BEFORE softmax:
#   - `temperature < 1.0` (e.g., 0.2): sharpens the distribution -> conservative,
#     factual, deterministic.
#   - `temperature = 1.0`: standard learned distribution.
#   - `temperature > 1.0` (e.g., 1.5): flattens the distribution -> creative,
#     weird, eventually gibberish.


def sample_index(probs: List[float]) -> int:
    """Sample an index according to a probability distribution."""
    r = random.random()
    cumulative = 0.0
    for idx, p in enumerate(probs):
        cumulative += p
        if r <= cumulative:
            return idx
    return len(probs) - 1


# ==============================================================================
# SECTION 4: YOUR FIRST TRAINABLE LANGUAGE MODEL (A BIGRAM MODEL)
# ==============================================================================
#
# Let's train a tiny character-level Bigram Language Model using Gradient
# Descent + Softmax + Cross-Entropy!
#
# A Bigram model predicts the next character `c_{t+1}` using ONLY the current
# character `c_t`. Its entire "brain" is a single `V x V` matrix `W` of logits:
#   - Row `i` of `W` holds the raw logits for what character follows char `i`.
#   - Amazing calculus fact: the gradient of `CrossEntropy(Softmax(logits), target)`
#     with respect to `logits[j]` is simply:
#       `grad[j] = probs[j] - (1.0 if j == target else 0.0)`
#     Think about how intuitive that is!
#       - For the TRUE token (`j == target`): `grad = probs[j] - 1.0` (negative),
#         so `W -= lr * grad` PUSHES ITS LOGIT UP!
#       - For every WRONG token (`j != target`): `grad = probs[j]` (positive),
#         so `W -= lr * grad` PUSHES ITS LOGIT DOWN!


def train_bigram_lm(words: List[str], lr: float = 0.5, epochs: int = 80):
    # Special start/end token `.`
    chars = sorted(list(set("." + "".join(words))))
    stoi: Dict[str, int] = {ch: i for i, ch in enumerate(chars)}
    itos: Dict[int, str] = {i: ch for i, ch in enumerate(chars)}
    vocab_size = len(chars)

    # Initialize V x V logit matrix to zeros (uniform initial probabilities)
    W = [[0.0 for _ in range(vocab_size)] for _ in range(vocab_size)]

    # Build training pairs (current_char_id, next_char_id)
    pairs = []
    for w in words:
        seq = "." + w + "."
        for ch1, ch2 in zip(seq, seq[1:]):
            pairs.append((stoi[ch1], stoi[ch2]))

    for epoch in range(epochs):
        total_loss = 0.0
        for x_id, y_id in pairs:
            # 1. Forward: look up row x_id -> logits -> softmax -> loss
            logits = W[x_id]
            probs = softmax(logits)
            total_loss += cross_entropy_loss(probs, y_id)

            # 2. Backward + Update (using exact Softmax+CE gradient!)
            for j in range(vocab_size):
                target_indicator = 1.0 if j == y_id else 0.0
                grad = (probs[j] - target_indicator) / len(pairs)
                W[x_id][j] -= lr * len(pairs) * 0.02 * grad  # scaled step

        avg_loss = total_loss / len(pairs)
        if epoch % 20 == 0 or epoch == epochs - 1:
            perplexity = math.exp(avg_loss)
            print(f"epoch {epoch:2d} | loss: {avg_loss:.4f} | perplexity: {perplexity:.2f}")

    return W, stoi, itos


# ==============================================================================
# WHAT TO GLEAN FOR LLMs
# ==============================================================================
#
# 1. Every LLM (GPT-4, Llama, Claude) ends with a Linear layer projecting to
#    `vocab_size` logits, followed by Softmax + Cross-Entropy loss during
#    training, and Softmax + Temperature sampling during generation.
# 2. Look at the training pairs in `train_bigram_lm`: `(x, y)` pairs created
#    by simply shifting the text by 1 character! That is why LLMs don't need
#    human-labeled datasets for pretraining—the text itself IS the label
#    ("self-supervised learning").
# 3. Why is a Bigram model terrible at writing essays? Because it only looks
#    at 1 previous token (`W[x_id]`). To generate coherent text, we need a
#    model that looks at MANY previous tokens—which brings us to Tokenization,
#    Embeddings (Chapter 6), and Self-Attention (Chapter 7).


if __name__ == "__main__":
    random.seed(42)
    print("--- Chapter 5 Demo: Training a Tiny Character Language Model ---")

    sample_names = [
        "emma", "olivia", "ava", "isabella", "sophia", "mia", "charlotte",
        "amelia", "harper", "evelyn", "liam", "noah", "oliver", "elijah",
        "james", "william", "benjamin", "lucas", "henry", "alexander",
    ]

    W, stoi, itos = train_bigram_lm(sample_names, lr=1.0, epochs=80)

    for temp in [0.5, 1.0]:
        print(f"\nGenerated names (temperature={temp}):")
        for _ in range(5):
            idx = stoi["."]
            out = []
            while True:
                probs = softmax(W[idx], temperature=temp)
                idx = sample_index(probs)
                ch = itos[idx]
                if ch == ".":
                    break
                out.append(ch)
            print(" ", "".join(out))
