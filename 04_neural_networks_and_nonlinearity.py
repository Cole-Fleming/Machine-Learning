"""
================================================================================
CHAPTER 4: NEURONS, LAYERS, NONLINEARITY, AND MULTI-LAYER PERCEPTRONS (MLPs)
================================================================================

Up to now, our models could only draw straight lines (`w*x + b`).
Real language, images, and logic are NOT straight lines.

In this chapter, you will learn:
  1. Why stacking 100 linear layers is mathematically useless without a
     **non-linear activation function**.
  2. How an activation function (`tanh`, `ReLU`) "folds space" so a network
     can represent any arbitrary curve or logic gate.
  3. How to compose `Value` from Chapter 3 into `Neuron -> Layer -> MLP`
     (the exact object-oriented pattern PyTorch's `nn.Module` uses).
  4. Training an MLP from scratch to solve **XOR** (impossible for a single
     linear model!).
"""

import importlib
import random
from typing import List

# Import `Value` from Chapter 3 (using importlib since filenames start with digits)
autograd = importlib.import_module("03_autograd_and_backprop")
Value = autograd.Value


# ==============================================================================
# SECTION 1: WHY LINEAR LAYERS ALONE COLLAPSE
# ==============================================================================
#
# Suppose Layer 1 computes:  h = W1 * x + b1
# Suppose Layer 2 computes:  y = W2 * h + b2
#
# Substitute `h` into Layer 2:
#   y = W2 * (W1 * x + b1) + b2
#   y = (W2 * W1) * x + (W2 * b1 + b2)
#   y = W_combined * x + b_combined
#
# Two linear functions composed together are STILL just ONE linear function!
# You could stack 1,000 linear layers and have no more expressive power than
# a single straight line.
#
# THE FIX: Put a non-linear "activation function" between layers:
#   h = tanh(W1 * x + b1)
#   y = W2 * h + b2
#
# Now `W2` cannot algebraically merge into `W1` because `tanh` is in the way.
# Each neuron acts like a soft conditional branch ("if this combination of
# features is active, fire; otherwise stay quiet"), letting the network bend
# and fold space to solve non-linear problems.


# ==============================================================================
# SECTION 2: NEURON -> LAYER -> MLP (THE COMPOSABLE ARCHITECTURE)
# ==============================================================================
#
# Notice the clean hierarchy, just like PyTorch's `nn.Module`:
#   - `Module`: base interface providing `parameters()` and `zero_grad()`.
#   - `Neuron`: takes `n_in` inputs, computes `act(dot(w, x) + b)`.
#   - `Layer`:  a list of `n_out` Neurons running in parallel on the same input.
#   - `MLP`:    a pipeline of Layers chained sequentially (`x -> L1 -> L2 -> ...`).
#
# CRITICAL BUG TO AVOID: `zero_grad()`!
# Remember from Chapter 3 that `.backward()` uses `+=` on `.grad`.
# If you forget to reset `p.grad = 0.0` before each training step, gradients
# from step 1, 2, 3... pile up and explode! Every PyTorch training loop
# starts with `optimizer.zero_grad()`.


class Module:
    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = 0.0

    def parameters(self) -> List[Value]:
        return []


class Neuron(Module):
    """A single artificial neuron: y = activation(w . x + b)."""

    def __init__(self, n_in: int, nonlin: bool = True):
        # Random initialization breaks symmetry!
        # If all weights started at 0.0, every neuron in a layer would compute
        # the exact same thing and receive the exact same gradient forever.
        self.w = [Value(random.uniform(-1.0, 1.0)) for _ in range(n_in)]
        self.b = Value(0.0)
        self.nonlin = nonlin

    def __call__(self, x: List[Value]) -> Value:
        # Weighted sum + bias
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh() if self.nonlin else act

    def parameters(self) -> List[Value]:
        return self.w + [self.b]


class Layer(Module):
    """A layer of `n_out` independent neurons, each taking `n_in` inputs."""

    def __init__(self, n_in: int, n_out: int, nonlin: bool = True):
        self.neurons = [Neuron(n_in, nonlin=nonlin) for _ in range(n_out)]

    def __call__(self, x: List[Value]) -> List[Value]:
        return [n(x) for n in self.neurons]

    def parameters(self) -> List[Value]:
        return [p for n in self.neurons for p in n.parameters()]


class MLP(Module):
    """
    Multi-Layer Perceptron: a stack of Layers.
    Example: MLP(2, [4, 4, 1]) has:
      - 2 inputs
      - Hidden Layer 1: 4 neurons (with tanh)
      - Hidden Layer 2: 4 neurons (with tanh)
      - Output Layer:   1 neuron  (linear, NO activation, so output can be any range)
    """

    def __init__(self, n_in: int, layer_sizes: List[int]):
        sizes = [n_in] + layer_sizes
        self.layers = [
            Layer(
                sizes[i],
                sizes[i + 1],
                # Usually the final output layer has NO non-linearity so it can
                # output unbounded raw scores (regression values or logits).
                nonlin=(i < len(layer_sizes) - 1),
            )
            for i in range(len(layer_sizes))
        ]

    def __call__(self, x: List[float | Value]) -> List[Value]:
        # Wrap raw floats in Value on entry
        out: List[Value] = [v if isinstance(v, Value) else Value(v) for v in x]
        for layer in self.layers:
            out = layer(out)
        return out

    def parameters(self) -> List[Value]:
        return [p for layer in self.layers for p in layer.parameters()]


# ==============================================================================
# WHAT TO GLEAN FOR LLMs
# ==============================================================================
#
# 1. Inside EVERY Transformer block in GPT / Llama / Claude / Gemini, right
#    after Self-Attention, there is a 2-layer MLP (often called the FFN,
#    Feed-Forward Network):
#      FFN(x) = W2 @ GELU(W1 @ x + b1) + b2
#    Typically it expands the token vector 4x wider (e.g., 768 -> 3072 -> 768),
#    applies a non-linearity, and projects back down.
# 2. Researchers have found that while Attention moves information *between*
#    tokens, the MLP acts like a key-value memory bank storing factual
#    knowledge ("Paris is the capital of France")!
# 3. Notice the `zero_grad() -> forward -> loss -> backward -> step` pattern.
#    You will write those exact 5 lines in every PyTorch script for the rest
#    of your career.


if __name__ == "__main__":
    random.seed(42)
    print("--- Chapter 4 Demo: Training an MLP to Solve XOR ---")

    # XOR truth table (using -1 and +1):
    # Cannot be separated by any single straight line!
    xs = [
        [-1.0, -1.0],
        [-1.0,  1.0],
        [ 1.0, -1.0],
        [ 1.0,  1.0],
    ]
    ys = [-1.0, 1.0, 1.0, -1.0]

    # 2 inputs -> 4 hidden neurons -> 4 hidden neurons -> 1 output
    model = MLP(2, [4, 4, 1])
    print(f"Total trainable parameters: {len(model.parameters())}")

    lr = 0.05
    for step in range(250):
        # 1. Forward pass: predict for all 4 examples
        preds = [model(x)[0] for x in xs]

        # 2. Loss: Mean Squared Error
        loss = sum((pred - y_true) ** 2 for pred, y_true in zip(preds, ys)) / len(xs)

        # 3. Zero gradients, then Backward pass
        model.zero_grad()
        loss.backward()

        # 4. Gradient Descent update
        for p in model.parameters():
            p.data -= lr * p.grad

        if step % 50 == 0 or step == 249:
            print(f"step {step:3d} | loss: {loss.data:.6f}")

    print("\nFinal predictions vs Ground Truth:")
    for x, y_true in zip(xs, ys):
        pred = model(x)[0].data
        print(f"  input={x} -> pred={pred:+.4f}  (target={y_true:+.1f})")
