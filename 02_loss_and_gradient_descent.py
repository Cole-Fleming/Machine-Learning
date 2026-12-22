"""
================================================================================
CHAPTER 2: LOSS FUNCTIONS, DERIVATIVES, AND GRADIENT DESCENT
================================================================================

In Chapter 1, we hand-picked weights `W` and bias `b` for a linear model.
Obviously, for an LLM with 7 billion weights, nobody types them in by hand.
Instead, the computer *learns* them.

How does a computer learn numbers? Through a 4-step feedback loop that is
identical for a 2-parameter line and a 70-billion-parameter LLM:

    1. FORWARD PASS: Make a prediction using current weights.
    2. LOSS:         Compute a single number measuring "how wrong are we?"
    3. GRADIENT:     Figure out which direction to nudge each weight to reduce loss.
    4. UPDATE:       Nudge the weights slightly in that downhill direction.

In this chapter, you will learn:
  1. Loss Functions (specifically Mean Squared Error, MSE).
  2. What a Derivative / Gradient actually is (a "sensitivity knob").
  3. How to compute gradients numerically (finite differences) to build intuition.
  4. Gradient Descent: watching a model learn a hidden rule from scratch.
"""

from typing import List, Tuple


# ==============================================================================
# SECTION 1: THE LOSS FUNCTION ("HOW WRONG IS THE MODEL?")
# ==============================================================================
#
# Imagine we have training data: pairs of `(x, y_true)`.
# For example, Celsius -> Fahrenheit: y_true = 1.8 * x + 32.
# Pretend we DON'T know `1.8` and `32`. We start with random guesses:
#   w = 0.0, b = 0.0.
#
# To improve `(w, b)`, we first need a single scalar score that tells us how
# bad our current guesses are across the whole dataset. That score is the LOSS.
#
# For continuous numbers, the classic loss is Mean Squared Error (MSE):
#   MSE = average of (y_pred - y_true)^2
#
# Why square the error?
#   1. Positive and negative errors don't cancel out (-5 and +5 would average to 0!).
#   2. Big errors are punished much harder than small errors (10^2 = 100 vs 1^2 = 1).
#   3. Squaring produces a smooth U-shaped curve (no sharp corners), which makes
#      calculus/optimization easy.


def predict(x: float, w: float, b: float) -> float:
    return w * x + b


def mse_loss(data: List[Tuple[float, float]], w: float, b: float) -> float:
    """Compute Mean Squared Error across all (x, y_true) pairs."""
    total_sq_error = 0.0
    for x, y_true in data:
        y_pred = predict(x, w, b)
        diff = y_pred - y_true
        total_sq_error += diff * diff
    return total_sq_error / len(data)


# ==============================================================================
# SECTION 2: THE GRADIENT ("WHICH WAY IS DOWNHILL?")
# ==============================================================================
#
# Think of `loss(w, b)` as a 3D landscape of hills and valleys.
# We are blindfolded at `(w, b)` and want to walk to the bottom of the valley
# (where `loss == 0`).
#
# How do you find downhill when blindfolded? You tap your foot slightly to
# the right (`w + eps`) and see if the ground goes UP or DOWN.
#
# That's literally the definition of a derivative:
#   d(loss)/dw ≈ (loss(w + eps, b) - loss(w, b)) / eps
#
# Interpretation:
#   - If `grad_w` is POSITIVE (+10): increasing `w` INCREASES the loss.
#     So to DECREASE the loss, we must DECREASE `w` (move opposite the gradient!).
#   - If `grad_w` is NEGATIVE (-10): increasing `w` DECREASES the loss.
#     So to DECREASE the loss, we must INCREASE `w` (again, subtract the gradient!).
#   - If `grad_w` is 0: we are at the bottom of the valley (or a flat plateau).
#
# Note: The "gradient" is simply the vector of partial derivatives for all
# parameters: `[d(loss)/dw, d(loss)/db]`.


def numerical_gradients(
    data: List[Tuple[float, float]], w: float, b: float, eps: float = 1e-5
) -> Tuple[float, float]:
    """
    Estimate gradients by nudging each parameter by a tiny `eps`.
    Easy to understand, great for unit-testing real autograd (Chapter 3!),
    but too slow for large models (requires 1 full forward pass per parameter).
    """
    base_loss = mse_loss(data, w, b)
    grad_w = (mse_loss(data, w + eps, b) - base_loss) / eps
    grad_b = (mse_loss(data, w, b + eps) - base_loss) / eps
    return grad_w, grad_b


# ==============================================================================
# SECTION 3: ANALYTICAL GRADIENTS (DOING IT WITH EXACT CALCULUS)
# ==============================================================================
#
# Why not use numerical_gradients for an LLM?
# Because an LLM has 7,000,000,000 parameters. Doing 7 billion forward passes
# just to take ONE step would take years.
#
# Instead, we use calculus (and in Chapter 3, Backpropagation) to compute
# ALL gradients in a SINGLE backward pass.
#
# For MSE = (1/N) * sum((w*x + b - y)^2):
#   Let `err = (w*x + b) - y`.
#   By the chain rule:
#     d(err^2)/dw = 2 * err * d(err)/dw = 2 * err * x
#     d(err^2)/db = 2 * err * d(err)/db = 2 * err * 1
#
# Notice how clean that is: we compute `grad_w` and `grad_b` simultaneously
# in one pass over the data!


def analytical_gradients(
    data: List[Tuple[float, float]], w: float, b: float
) -> Tuple[float, float]:
    """Exact gradients for MSE loss on y = w*x + b."""
    n = len(data)
    grad_w = 0.0
    grad_b = 0.0
    for x, y_true in data:
        err = predict(x, w, b) - y_true
        grad_w += (2.0 / n) * err * x
        grad_b += (2.0 / n) * err * 1.0
    return grad_w, grad_b


# ==============================================================================
# SECTION 4: GRADIENT DESCENT & THE LEARNING RATE
# ==============================================================================
#
# Once we have the gradients, we update our parameters:
#   w = w - learning_rate * grad_w
#   b = b - learning_rate * grad_b
#
# Why multiply by `learning_rate` (often written `lr`, e.g. 0.001 or 3e-4)?
#   - The gradient tells us the slope RIGHT HERE, not 10 miles away.
#   - If `lr` is TOO LARGE: we overshoot the valley and bounce higher and higher
#     until the numbers hit `inf` / `NaN` ("gradient explosion").
#   - If `lr` is TOO SMALL: training crawls at a snail's pace and gets stuck.
#
# Tuning `lr` (and using adaptive optimizers like AdamW) is one of the biggest
# practical skills in training neural networks and LLMs.


def train_linear_model(
    data: List[Tuple[float, float]],
    lr: float = 0.001,
    steps: int = 4000,
) -> Tuple[float, float]:
    # Start with completely wrong initial guesses
    w, b = 0.0, 0.0

    for step in range(steps):
        loss = mse_loss(data, w, b)
        grad_w, grad_b = analytical_gradients(data, w, b)

        # Gradient Descent step: move OPPOSITE the gradient
        w -= lr * grad_w
        b -= lr * grad_b

        if step % 500 == 0 or step == steps - 1:
            print(f"step {step:4d} | loss: {loss:10.4f} | w: {w:6.3f} | b: {b:6.3f}")

    return w, b


# ==============================================================================
# WHAT TO GLEAN FOR LLMs
# ==============================================================================
#
# 1. Every ML training script you will ever read—from linear regression to
#    GPT-4—has the exact same core loop:
#      pred = model(x)
#      loss = loss_fn(pred, y)
#      grads = backward(loss)
#      weights -= lr * grads
# 2. "Loss" is your single most important debugging metric. If loss isn't
#    going down, something is wrong (learning rate, data, or bug in gradients).
# 3. Numerical gradients (`(f(x + eps) - f(x)) / eps`) are your secret weapon
#    for testing custom gradient code: if your analytical gradient disagrees
#    with the numerical gradient, you have a bug!


if __name__ == "__main__":
    # Training data: Celsius -> Fahrenheit (true rule: y = 1.8 * x + 32.0)
    celsius_to_fahrenheit = [
        (-10.0, 14.0),
        (0.0, 32.0),
        (10.0, 50.0),
        (20.0, 68.0),
        (30.0, 86.0),
    ]

    # Quick sanity check: verify analytical gradients match numerical gradients
    num_gw, num_gb = numerical_gradients(celsius_to_fahrenheit, w=0.5, b=1.0)
    ana_gw, ana_gb = analytical_gradients(celsius_to_fahrenheit, w=0.5, b=1.0)
    print("Gradient check at (w=0.5, b=1.0):")
    print(f"  Numerical:  grad_w={num_gw:.5f}, grad_b={num_gb:.5f}")
    print(f"  Analytical: grad_w={ana_gw:.5f}, grad_b={ana_gb:.5f}\n")

    print("Training model to discover F = 1.8 * C + 32...")
    learned_w, learned_b = train_linear_model(celsius_to_fahrenheit, lr=0.002, steps=4000)
    print(f"\nResult: y = {learned_w:.4f} * x + {learned_b:.4f}  (True: 1.8000 * x + 32.0000)")
