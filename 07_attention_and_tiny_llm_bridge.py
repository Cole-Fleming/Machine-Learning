"""
================================================================================
CHAPTER 7: SELF-ATTENTION AND THE BRIDGE TO LLMs (THE TRANSFORMER BLOCK)
================================================================================

Everything in Chapters 1-6 was building up to this single file.

Why did we need something beyond an MLP (Chapter 4)?
Because an MLP has a **fixed input size** and **fixed weights** per position.
In language, meaning is dynamic and long-range:
  "The trophy didn't fit in the suitcase because **it** was too big."
To know what `"it"` refers to, the token `"it"` needs to reach back across the
sentence and gather context from `"trophy"` (or `"suitcase"` if the word were
`"small"`).

**Self-Attention** is the mechanism that lets tokens dynamically communicate
with each other. Combined with Residual Connections, LayerNorm, and an MLP,
it forms a **Transformer Block**—and an LLM (GPT, Llama, Claude, Gemini) is
literally a stack of N identical Transformer blocks!

In this chapter, you will learn:
  1. **Query, Key, Value (Q, K, V)** as a differentiable hash-map / database lookup.
  2. **Scaled Dot-Product Attention**: `softmax(Q @ K.T / sqrt(d_k)) @ V`.
  3. **Causal Masking**: preventing tokens from cheating by peeking at the future.
  4. **Residual Connections & LayerNorm**: how 100-layer LLMs train stably.
  5. A complete, runnable **Mini Transformer Block** from inputs to next-token
     probabilities, plus your concrete roadmap to build a full LLM in PyTorch!
"""

import math
import random
from typing import List


# ==============================================================================
# HELPER FUNCTIONS (FROM CHAPTERS 1 & 5)
# ==============================================================================


def dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def matmul(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    rows_a, cols_a = len(A), len(A[0])
    rows_b, cols_b = len(B), len(B[0])
    assert cols_a == rows_b
    return [
        [sum(A[i][k] * B[k][j] for k in range(cols_a)) for j in range(cols_b)]
        for i in range(rows_a)
    ]


def softmax(logits: List[float]) -> List[float]:
    max_z = max(logits)
    exps = [math.exp(z - max_z) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]


def rand_matrix(rows: int, cols: int, std: float = 0.1) -> List[List[float]]:
    return [[random.gauss(0.0, std) for _ in range(cols)] for _ in range(rows)]


# ==============================================================================
# SECTION 1: QUERY, KEY, VALUE (A DIFFERENTIABLE DICTIONARY LOOKUP)
# ==============================================================================
#
# As a software engineer, think of a Python dictionary / database:
#   - You have a **Query** (`q`): "What am I looking for?"
#   - Every item in the database has a **Key** (`k`): "What do I contain / advertise?"
#   - Every item also has a **Value** (`v`): "What information will I give you if matched?"
#
# In a normal `dict`, lookup is exact and binary (`key == query` -> 1 or 0).
# In **Self-Attention**, lookup is SOFT and DIFFERENTIABLE:
#
#   1. Each token vector `x[t]` (length `d_model`) is projected via 3 learned
#      weight matrices (`W_q`, `W_k`, `W_v`) into:
#        q[t] = x[t] @ W_q   ("What am I looking for?")
#        k[t] = x[t] @ W_k   ("What do I advertise to others?")
#        v[t] = x[t] @ W_v   ("What payload do I share if attended to?")
#
#   2. Token `i` scores how relevant every token `j` is via the **dot product**
#      (Chapter 1!):
#        score[i][j] = dot(q[i], k[j]) / sqrt(d_head)
#      Why divide by `sqrt(d_head)`?
#      Because if `d_head` is large (e.g., 64), dot products grow large in
#      magnitude, pushing Softmax into extreme 0.0 / 1.0 saturation where
#      gradients vanish. Dividing by `sqrt(d_head)` keeps variance ≈ 1.0!
#
#   3. **CAUSAL MASKING** (for Decoder / GPT-style LLMs):
#      During training, we feed the entire sentence `[t=0, t=1, t=2, t=3]` at
#      once in parallel. When predicting the next token at `t=1`, token `1`
#      MUST NOT peek at tokens `2` or `3` (that would be cheating!).
#      So for any `j > i` (the future), we set `score[i][j] = -infinity`
#      BEFORE Softmax. Since `exp(-inf) == 0.0`, future tokens get ZERO weight!
#
#   4. Apply Softmax across each row `i` -> `weights[i]` (sums to 1.0).
#
#   5. Output for token `i` is the weighted average of all `v[j]`:
#        out[i] = sum(weights[i][j] * v[j] for all j)


def causal_self_attention(
    X: List[List[float]],
    W_q: List[List[float]],
    W_k: List[List[float]],
    W_v: List[List[float]],
) -> tuple[List[List[float]], List[List[float]]]:
    """
    Single-head Causal Self-Attention.
      X: (T, d_model) — T token vectors
      W_q, W_k, W_v: (d_model, d_head)
      returns: (output of shape (T, d_head), attention_weights of shape (T, T))
    """
    T = len(X)
    d_head = len(W_q[0])

    # Project inputs into Queries, Keys, Values: each is (T, d_head)
    Q = matmul(X, W_q)
    K = matmul(X, W_k)
    V = matmul(X, W_v)

    scale = math.sqrt(d_head)
    attn_weights: List[List[float]] = []
    out: List[List[float]] = []

    for i in range(T):
        # Compute attention scores from token `i` to all tokens `j`
        scores: List[float] = []
        for j in range(T):
            if j > i:
                # Future token -> mask out with -inf so softmax gives 0.0!
                scores.append(float("-inf"))
            else:
                scores.append(dot(Q[i], K[j]) / scale)

        weights = softmax(scores)
        attn_weights.append(weights)

        # Weighted sum of Value vectors
        mixed = [0.0] * d_head
        for j in range(T):
            w = weights[j]
            if w > 0.0:
                for d in range(d_head):
                    mixed[d] += w * V[j][d]
        out.append(mixed)

    return out, attn_weights


# ==============================================================================
# SECTION 2: RESIDUAL CONNECTIONS & LAYERNORM (KEEPING DEEP NETS ALIVE)
# ==============================================================================
#
# A real LLM stacks 32 to 96 Transformer blocks on top of each other.
# Two simple engineering tricks make 96 layers trainable:
#
#   1. **RESIDUAL CONNECTIONS (Skip Connections)**:
#      Instead of `x = sublayer(x)`, we write:
#        `x = x + sublayer(x)`
#      Why? Remember from Chapter 3 that `+` is a **gradient highway** (local
#      derivative = 1.0)! During backprop, gradients can flow straight from
#      layer 96 back to layer 1 through the `+` path without shrinking to zero.
#      Think of `x` as a shared message bus: each block *reads* from `x` and
#      *adds* its refinement back onto `x`.
#
#   2. **LAYER NORMALIZATION (LayerNorm)**:
#      Activations drifting to huge or tiny scales across 96 layers destabilize
#      training. LayerNorm normalizes each token vector independently to have
#      mean = 0.0 and standard deviation = 1.0.


def layer_norm(vec: List[float], eps: float = 1e-5) -> List[float]:
    """Normalize a single token vector to mean 0, variance 1."""
    mean = sum(vec) / len(vec)
    var = sum((v - mean) ** 2 for v in vec) / len(vec)
    std = math.sqrt(var + eps)
    return [(v - mean) / std for v in vec]


# ==============================================================================
# SECTION 3: PUTTING IT TOGETHER — A COMPLETE TRANSFORMER BLOCK
# ==============================================================================
#
# Look at how clean a modern Pre-Norm Transformer Block is:
#
#   1. Communication phase (tokens talk to each other):
#        x = x + Attention(LayerNorm(x))
#
#   2. Computation phase (each token thinks independently via Chapter 4's MLP!):
#        x = x + MLP(LayerNorm(x))
#
#   3. Final Language Model Head (Chapter 5!):
#        logits = x[-1] @ W_lm_head   # project last token to vocab_size
#        probs  = softmax(logits)     # next-token probability distribution!
#
# Note on Multi-Head Attention: Real LLMs run e.g. 12 or 32 smaller attention
# heads in parallel (one head tracks syntax, another tracks pronouns, another
# tracks code indentation) and concatenate their outputs before adding to `x`.


def relu(v: float) -> float:
    return v if v > 0.0 else 0.0


def transformer_block_forward(
    X: List[List[float]],
    W_q: List[List[float]],
    W_k: List[List[float]],
    W_v: List[List[float]],
    W_proj: List[List[float]],
    W_mlp1: List[List[float]],
    W_mlp2: List[List[float]],
) -> tuple[List[List[float]], List[List[float]]]:
    """One full Pre-Norm Transformer Block."""
    # 1. LayerNorm -> Causal Self-Attention -> Output Projection -> Residual Add
    X_norm1 = [layer_norm(row) for row in X]
    attn_out, attn_weights = causal_self_attention(X_norm1, W_q, W_k, W_v)
    attn_proj = matmul(attn_out, W_proj)
    X = [[a + b for a, b in zip(x_row, p_row)] for x_row, p_row in zip(X, attn_proj)]

    # 2. LayerNorm -> 2-Layer MLP with ReLU -> Residual Add
    X_norm2 = [layer_norm(row) for row in X]
    hidden = matmul(X_norm2, W_mlp1)
    hidden_act = [[relu(val) for val in row] for row in hidden]
    mlp_out = matmul(hidden_act, W_mlp2)
    X = [[a + b for a, b in zip(x_row, m_row)] for x_row, m_row in zip(X, mlp_out)]

    return X, attn_weights


# ==============================================================================
# WHAT TO GLEAN FOR LLMs (YOUR ROADMAP FROM HERE)
# ==============================================================================
#
# You now understand EVERY core primitive inside a modern LLM:
#   - Ch 1: Vectors, Matrices, Dot Products (`X @ W + b`)
#   - Ch 2: Loss Functions & Gradient Descent (`w -= lr * grad`)
#   - Ch 3: Autograd & Backpropagation (DAG + topological sort + chain rule)
#   - Ch 4: Nonlinearity & MLPs (`W2 @ act(W1 @ x)`)
#   - Ch 5: Logits, Softmax, Cross-Entropy, Perplexity, Temperature sampling
#   - Ch 6: BPE Tokenization, Embedding lookup, Positional Encoding
#   - Ch 7: Causal Self-Attention (`Q, K, V`), Residual streams, LayerNorm
#
# NEXT STEPS TO BUILD YOUR OWN LLM:
#   1. Install PyTorch (`pip install torch`) and map each chapter to PyTorch:
#        - Ch 1+3 -> `torch.Tensor` + `.backward()`
#        - Ch 4   -> `nn.Linear`, `nn.GELU`, `nn.Module`
#        - Ch 5   -> `F.cross_entropy(logits, targets)` (combines Softmax + CE)
#        - Ch 6   -> `nn.Embedding(vocab_size, d_model)` + `tiktoken` (BPE)
#        - Ch 7   -> `nn.MultiheadAttention` / `F.scaled_dot_product_attention`
#   2. Replace plain SGD (`w -= lr * grad`) with `torch.optim.AdamW`, which
#      adapts the learning rate per-parameter using momentum.
#   3. Follow Andrej Karpathy's "Let's build GPT: from scratch, in code,
#      spelled out" (nanoGPT) — every line in it will now make total sense!


if __name__ == "__main__":
    random.seed(42)
    print("--- Chapter 7 Demo: Mini Transformer Block Forward Pass ---")

    T = 4          # 4 tokens in the prompt, e.g. ["The", "cat", "sat", "down"]
    d_model = 8    # embedding dimension
    d_head = 8     # attention head dimension
    d_mlp = 32     # 4x expansion in the MLP (standard GPT ratio!)
    vocab_size = 20

    # Pretend X is already (TokenEmbedding + PositionEmbedding) from Chapter 6
    X_input = rand_matrix(T, d_model, std=0.5)

    # Random weights for 1 Transformer Block + Language Model Head
    W_q = rand_matrix(d_model, d_head)
    W_k = rand_matrix(d_model, d_head)
    W_v = rand_matrix(d_model, d_head)
    W_proj = rand_matrix(d_head, d_model)
    W_mlp1 = rand_matrix(d_model, d_mlp)
    W_mlp2 = rand_matrix(d_mlp, d_model)
    W_lm_head = rand_matrix(d_model, vocab_size)

    X_out, attn_weights = transformer_block_forward(
        X_input, W_q, W_k, W_v, W_proj, W_mlp1, W_mlp2
    )

    print(f"Transformer block output shape: ({len(X_out)}, {len(X_out[0])})  (same as input!)")
    print("\nCausal Attention Matrix (row i = token i's focus on past tokens j <= i):")
    for i, row in enumerate(attn_weights):
        formatted = [f"{w:.3f}" for w in row]
        print(f"  Token {i}: {formatted}")

    # Predict next token from the LAST token's representation `X_out[-1]`
    last_token_vec = [X_out[-1]]  # shape (1, d_model)
    logits = matmul(last_token_vec, W_lm_head)[0]  # shape (vocab_size,)
    probs = softmax(logits)
    print(f"\nNext-token probability distribution sum: {sum(probs):.4f}")
    print(f"Top predicted token ID (untrained): {probs.index(max(probs))} (p={max(probs):.4f})")
