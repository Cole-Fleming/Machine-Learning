"""
================================================================================
CHAPTER 3: AUTOMATIC DIFFERENTIATION (AUTOGRAD) AND BACKPROPAGATION
================================================================================

In Chapter 2, we derived the exact gradient formulas by hand for `w*x + b`.
Now imagine doing that by hand for a 100-layer neural network or a Transformer.
It would be impossible—every time you changed an architecture, you'd spend
weeks doing calculus.

Software engineers solved this with **Autograd** (Automatic Differentiation).
Instead of deriving global formulas, you:
  1. Build a **Directed Acyclic Graph (DAG)** of small operations as the
     forward pass executes (like an AST or expression tree).
  2. Teach each tiny operation (`+`, `*`, `relu`, `exp`, ...) ONE local rule:
     "Given the gradient flowing into my output, how much gradient should
      flow to each of my inputs?"
  3. Walk the DAG in reverse topological order (**Backpropagation**),
     applying the **Chain Rule** at every node.

This 100-line file is literally the conceptual heart of PyTorch, JAX, and
TensorFlow. (PyTorch just does this over C++/CUDA arrays instead of Python
floats.)
"""

import math
from typing import Callable, List, Set, Tuple


# ==============================================================================
# SECTION 1: THE `Value` CLASS (A NODE IN THE COMPUTATION GRAPH)
# ==============================================================================
#
# Think of `Value` as a wrapper around a `float` that remembers:
#   - `data`: the forward-pass numeric value.
#   - `grad`: d(Loss)/d(self) — "if I nudge `self.data` up by 1, how much
#             does the final Loss change?" Starts at 0.0.
#   - `_prev`: pointers to the child `Value` nodes that produced this node.
#   - `_backward`: a closure (function) that knows how to push `self.grad`
#                  backward into `self._prev`'s `.grad` fields.
#
# CRITICAL DETAIL: Notice we use `+=` (accumulate) when updating `grad`, NEVER `=`.
# Why? Because in a DAG, a variable `x` can be used in TWO places (e.g., `x + x`
# or `y = a*x + b*x`). In calculus, the total derivative is the SUM of the
# contributions from all paths! Forgetting `+=` is one of the classic autograd
# bugs.


class Value:
    """A scalar value that tracks its computation graph for backpropagation."""

    def __init__(
        self,
        data: float,
        _children: Tuple["Value", ...] = (),
        _op: str = "",
    ):
        self.data = float(data)
        self.grad = 0.0
        self._backward: Callable[[], None] = lambda: None
        self._prev: Set["Value"] = set(_children)
        self._op = _op  # Useful for debugging / visualizing the graph

    def __repr__(self) -> str:
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    # --------------------------------------------------------------------------
    # ADDITION: out = self + other
    # Local derivatives: d(out)/d(self) = 1, d(out)/d(other) = 1
    # Intuition: addition is a "gradient router" — it passes the upstream
    # gradient unchanged to both inputs.
    # --------------------------------------------------------------------------
    def __add__(self, other: "Value | float") -> "Value":
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward() -> None:
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad

        out._backward = _backward
        return out

    def __radd__(self, other: "Value | float") -> "Value":
        return self + other

    # --------------------------------------------------------------------------
    # MULTIPLICATION: out = self * other
    # Local derivatives: d(out)/d(self) = other.data, d(out)/d(other) = self.data
    # Intuition: multiplication is a "gradient switcher" — each input's
    # gradient gets scaled by the *other* input's value.
    # --------------------------------------------------------------------------
    def __mul__(self, other: "Value | float") -> "Value":
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward() -> None:
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __rmul__(self, other: "Value | float") -> "Value":
        return self * other

    # --------------------------------------------------------------------------
    # POWER: out = self ** exponent (where exponent is a constant int/float)
    # Local derivative: d(x^k)/dx = k * x^(k - 1)
    # --------------------------------------------------------------------------
    def __pow__(self, exponent: float) -> "Value":
        assert isinstance(exponent, (int, float)), "exponent must be int or float"
        out = Value(self.data ** exponent, (self,), f"**{exponent}")

        def _backward() -> None:
            self.grad += (exponent * (self.data ** (exponent - 1))) * out.grad

        out._backward = _backward
        return out

    # Negation, subtraction, and division are just compositions of +, *, and **!
    def __neg__(self) -> "Value":
        return self * -1.0

    def __sub__(self, other: "Value | float") -> "Value":
        return self + (-other)

    def __rsub__(self, other: "Value | float") -> "Value":
        return Value(other) - self if not isinstance(other, Value) else other - self

    def __truediv__(self, other: "Value | float") -> "Value":
        return self * (other ** -1)

    def __rtruediv__(self, other: "Value | float") -> "Value":
        return Value(other) * (self ** -1)

    # --------------------------------------------------------------------------
    # NON-LINEAR ACTIVATION FUNCTIONS (Needed in Chapter 4!)
    # --------------------------------------------------------------------------
    def relu(self) -> "Value":
        """Rectified Linear Unit: max(0, x). Dead simple, powers modern NNs."""
        out = Value(0.0 if self.data < 0 else self.data, (self,), "ReLU")

        def _backward() -> None:
            # If x > 0, slope is 1. If x <= 0, slope is 0 (gate is closed).
            self.grad += (1.0 if out.data > 0 else 0.0) * out.grad

        out._backward = _backward
        return out

    def tanh(self) -> "Value":
        """Hyperbolic tangent: squashes any number smoothly into (-1, +1)."""
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward() -> None:
            # Calculus identity: d(tanh(x))/dx = 1 - tanh(x)^2
            self.grad += (1.0 - t * t) * out.grad

        out._backward = _backward
        return out

    def exp(self) -> "Value":
        """Exponential e^x (used in Softmax in Chapter 5)."""
        e = math.exp(self.data)
        out = Value(e, (self,), "exp")

        def _backward() -> None:
            # Calculus identity: d(e^x)/dx = e^x
            self.grad += e * out.grad

        out._backward = _backward
        return out

    # ==========================================================================
    # SECTION 2: BACKPROPAGATION VIA TOPOLOGICAL SORT
    # ==========================================================================
    #
    # Suppose we have `L = (a * b) + c`.
    # We CANNOT compute `a.grad` until we have already computed `(a * b).grad`,
    # which requires `L.grad` first!
    #
    # Standard CS algorithm to the rescue: Topological Sort of the DAG.
    #   1. DFS from `self` (the Loss node) to order all nodes so every parent
    #      appears AFTER its children.
    #   2. Set `self.grad = 1.0` (because dL/dL = 1).
    #   3. Iterate `reversed(topo)` and call `node._backward()`.
    #
    # That's it. That is the entire backpropagation algorithm.

    def backward(self) -> None:
        topo: List[Value] = []
        visited: Set[Value] = set()

        def build_topo(node: Value) -> None:
            if node not in visited:
                visited.add(node)
                for child in node._prev:
                    build_topo(child)
                topo.append(node)

        build_topo(self)

        self.grad = 1.0
        for node in reversed(topo):
            node._backward()


# ==============================================================================
# WHAT TO GLEAN FOR LLMs
# ==============================================================================
#
# 1. PyTorch's `torch.Tensor(..., requires_grad=True)` and `loss.backward()`
#    are doing THIS EXACT THING—building a dynamic DAG during the forward pass
#    and walking it in reverse topological order during `.backward()`.
# 2. Memory implication for LLMs: Notice that every intermediate `Value` in the
#    forward pass stays alive in memory (`_prev`) until `.backward()` finishes!
#    That is why LLM training uses huge amounts of GPU VRAM—not just for the
#    weights, but for all the intermediate activations saved for backprop.
#    (During inference/chatting, we turn autograd OFF with `torch.no_grad()`
#    so nothing is saved.)
# 3. Notice `relu`'s gradient: when `out.data <= 0`, `grad` multiplied by 0
#    stops flowing ("dead ReLU"). Smooth activations like GELU/SwiGLU used in
#    modern LLMs avoid completely killing gradients.


if __name__ == "__main__":
    print("--- Chapter 3 Demo: Automatic Differentiation ---")

    # Build a small expression: L = (w * x + b - y)^2
    x = Value(2.0)
    y = Value(10.0)
    w = Value(3.0)
    b = Value(1.0)

    pred = w * x + b       # 3*2 + 1 = 7.0
    err = pred - y         # 7 - 10 = -3.0
    loss = err ** 2        # (-3)^2 = 9.0

    # One call computes d(loss)/d(every node in the graph)!
    loss.backward()

    print(f"pred = {pred.data}, loss = {loss.data}")
    print(f"w.grad = {w.grad:.4f}  (expected: 2 * err * x = 2 * (-3) * 2 = -12.0)")
    print(f"b.grad = {b.grad:.4f}  (expected: 2 * err * 1 = 2 * (-3) * 1 = -6.0)")
    print(f"x.grad = {x.grad:.4f}  (expected: 2 * err * w = 2 * (-3) * 3 = -18.0)")
