"""
================================================================================
CHAPTER 1: DATA AS NUMBERS, VECTORS, MATRICES, AND LINEAR MODELS
================================================================================

Welcome to Chapter 1.

As a software engineer, you are used to thinking in types: strings, structs,
hash maps, trees, and JSON objects. Machine Learning (ML) has one strict rule:

    Everything must become a list of floating-point numbers before a model
    can touch it.

Text, images, audio, user behavior—all of it gets converted into arrays of
numbers. Once data is numbers, a "model" is just a mathematical function with
tunable constants (called "weights" or "parameters") that transforms input
numbers into output numbers.

In this chapter, you will learn:
  1. Scalars, Vectors, and Matrices (and why "shape" is the ML equivalent of
     static type checking).
  2. The Dot Product: the single most important operation in all of ML and LLMs.
  3. Matrix Multiplication: running many dot products in parallel.
  4. Your first model: a Linear Layer (`y = W @ x + b`).
"""

from typing import List


# ==============================================================================
# SECTION 1: SCALARS, VECTORS, AND MATRICES (THE DATA STRUCTURES OF ML)
# ==============================================================================
#
# In Python, we can represent these with plain floats and nested lists:
#   - Scalar: a single number, e.g., `3.14` (0D tensor)
#   - Vector: a 1D list of numbers, e.g., `[1.0, 2.0, 3.0]` (1D tensor, shape: (3,))
#   - Matrix: a 2D grid of numbers, i.e., list of rows (2D tensor, shape: (rows, cols))
#   - Tensor: the general word for an N-dimensional array of numbers.
#
# Think of "shape" like a type signature. In Go/TypeScript/Rust, mismatched
# types cause compile errors. In ML, mismatched tensor shapes cause 90% of
# your bugs. Always track shapes in comments!

Vector = List[float]
Matrix = List[List[float]]


def shape(m: Matrix) -> tuple[int, int]:
    """Return (num_rows, num_cols) for a 2D matrix."""
    return (len(m), len(m[0]) if m else 0)


# ==============================================================================
# SECTION 2: THE DOT PRODUCT (SIMILARITY & WEIGHTED VOTING)
# ==============================================================================
#
# Given two vectors `a` and `b` of the SAME length:
#   dot(a, b) = a[0]*b[0] + a[1]*b[1] + ... + a[n-1]*b[n-1]
#
# Why does this simple multiply-and-sum operation run the entire AI industry?
# Because it has two powerful interpretations:
#
#   1. WEIGHTED VOTING (Linear Model):
#      Suppose `x` represents a house: [sq_ft, bedrooms, age_years].
#      Suppose `w` represents importance weights: [200.0, 10000.0, -500.0].
#      Then `dot(x, w)` computes: 200*sq_ft + 10000*bedrooms - 500*age_years.
#
#   2. SIMILARITY SCORE (Attention & Embeddings):
#      If `a` and `b` point in the same direction (similar features), their
#      dot product is LARGE and POSITIVE.
#      If they are perpendicular (unrelated), their dot product is 0.
#      If they point in opposite directions, their dot product is NEGATIVE.
#      (Later, in Chapter 7, an LLM uses dot products to ask: "How relevant
#      is the word 'bank' to the word 'river' earlier in this sentence?")


def dot(a: Vector, b: Vector) -> float:
    """Compute the dot product of two equal-length vectors."""
    assert len(a) == len(b), f"Shape mismatch: {len(a)} != {len(b)}"
    return sum(x * y for x, y in zip(a, b))


# ==============================================================================
# SECTION 3: MATRIX MULTIPLICATION (BATCHING DOT PRODUCTS)
# ==============================================================================
#
# If you understand `dot(a, b)`, you already understand matrix multiplication.
#
# Suppose we have:
#   - Matrix A of shape (M, K)  -> M rows, each a vector of length K
#   - Matrix B of shape (K, N)  -> N columns, each a vector of length K
#
# Multiplying `A @ B` produces a matrix C of shape (M, N), where:
#   C[i][j] = dot(row i of A, column j of B)
#
# Notice the inner dimension rule:
#   (M, K) @ (K, N) -> (M, N)
#   The `K`s MUST match, and they "cancel out."
#
# Why do GPUs exist? Because computing every C[i][j] is completely independent!
# There are no data dependencies between cells, so a GPU can run thousands of
# these dot products simultaneously.


def matmul(A: Matrix, B: Matrix) -> Matrix:
    """Multiply matrix A (M x K) by matrix B (K x N) -> (M x N)."""
    rows_a, cols_a = shape(A)
    rows_b, cols_b = shape(B)
    assert cols_a == rows_b, (
        f"Cannot multiply ({rows_a}, {cols_a}) by ({rows_b}, {cols_b}): "
        f"inner dimensions {cols_a} != {rows_b}"
    )

    # Transpose B mentally by extracting its columns, then take dot products.
    result: Matrix = []
    for i in range(rows_a):
        row: Vector = []
        for j in range(cols_b):
            col_j = [B[k][j] for k in range(rows_b)]
            row.append(dot(A[i], col_j))
        result.append(row)
    return result


# ==============================================================================
# SECTION 4: THE LINEAR MODEL (`y = x @ W + b`)
# ==============================================================================
#
# A single linear transformation takes an input vector `x` (length D_in),
# multiplies it by a weight matrix `W` (shape D_in x D_out), and adds a
# bias vector `b` (length D_out):
#
#   y = x @ W + b
#
# What is `b` (the bias)?
# In `y = m*x + b` (the equation of a line from high school), `m` is the slope
# (weight) and `b` is the y-intercept (bias). Without `b`, the line is forced
# to pass through (0, 0). With `b`, the model has a baseline offset even when
# all inputs are zero.
#
# In ML, we almost always process a BATCH of inputs at once:
#   - `X` has shape `(batch_size, D_in)`   (each row is one example)
#   - `W` has shape `(D_in, D_out)`        (learned weights)
#   - `b` has shape `(D_out,)`             (learned baseline offsets)
#   - `Y = X @ W + b` has shape `(batch_size, D_out)`


def linear_forward(X: Matrix, W: Matrix, b: Vector) -> Matrix:
    """
    Compute Y = X @ W + b for a batch of inputs.
      X: (batch_size, d_in)
      W: (d_in, d_out)
      b: (d_out,)
      returns: (batch_size, d_out)
    """
    XW = matmul(X, W)
    # "Broadcasting": add the 1D bias vector `b` to every row of `XW`.
    return [[val + bias for val, bias in zip(row, b)] for row in XW]


# ==============================================================================
# WHAT TO GLEAN FOR LLMs
# ==============================================================================
#
# 1. An LLM's internal "state" for a single token is just a vector of floats
#    (e.g., length 768 in GPT-2, or 4096+ in modern 7B/70B models).
# 2. A sequence of 100 tokens is a matrix of shape `(100, 768)`.
# 3. A batch of 32 prompts of 100 tokens is a 3D tensor of shape `(32, 100, 768)`.
# 4. Almost every operation inside a Transformer—projecting into Queries/Keys/
#    Values, the Feed-Forward MLP, and predicting the final word probabilities—
#    is literally `linear_forward(X, W, b)`.
# 5. If you master tracking tensor shapes `(B, T, D)`—Batch, Time/Tokens,
#    Dimensions—you can read any LLM codebase on GitHub.


if __name__ == "__main__":
    print("--- Chapter 1 Demo: Linear Model Forward Pass ---")

    # Imagine 2 houses, each described by 3 features:
    # [size_in_1000_sqft, num_bedrooms, age_in_decades]
    X_houses: Matrix = [
        [2.0, 3.0, 1.0],  # House 0: 2000 sqft, 3 bed, 10 yrs old
        [1.2, 2.0, 4.0],  # House 1: 1200 sqft, 2 bed, 40 yrs old
    ]

    # Suppose we want to predict 2 outputs for each house:
    # [estimated_price_in_100k, estimated_monthly_rent_in_1k]
    # So W must have shape (3, 2): 3 input features -> 2 output predictions.
    W: Matrix = [
        [1.5, 0.8],   # weight of size
        [0.5, 0.3],   # weight of bedrooms
        [-0.2, -0.1], # weight of age (older = lower value)
    ]
    b: Vector = [0.5, 0.2]  # baseline price & rent

    predictions = linear_forward(X_houses, W, b)
    print(f"Input shape:      {shape(X_houses)}  (2 houses, 3 features each)")
    print(f"Weight shape:     {shape(W)}  (3 features -> 2 outputs)")
    print(f"Output shape:     {shape(predictions)}  (2 houses, 2 predictions each)")
    for i, pred in enumerate(predictions):
        print(f"House {i} -> Price: ${pred[0]*100:.1f}k, Rent: ${pred[1]*1000:.0f}/mo")

    # Dot product similarity check
    v_king = [0.9, 0.1, 0.8]
    v_queen = [0.85, 0.15, 0.75]
    v_banana = [-0.4, 0.9, -0.2]
    print("\nSimilarity via dot product:")
    print(f"dot(king, queen)  = {dot(v_king, v_queen):.3f}  (high -> similar!)")
    print(f"dot(king, banana) = {dot(v_king, v_banana):.3f}  (low/negative -> unrelated!)")
