# From Software Engineer to LLM Builder: A Code-First Book

Welcome. You already have 6 years of programming experience, which means you already understand functions, data structures, control flow, debugging, and abstraction. You do **not** need a PhD in mathematics to understand and build Large Language Models (LLMs).

What you *do* need is a shift in mental model:

- **Traditional Software:** You write the rules (`if/else`, parsers, state machines) and feed in data to get answers.
- **Machine Learning:** You write a *parameterized skeleton* of a function (a model), feed in data + answers, and an optimization algorithm automatically discovers the rules (the weights).
- **Large Language Models:** A specific, remarkably clean architecture (the Transformer) trained on one deceptively simple task: **predict the next token**.

## How to Read This Book

Every `.py` file in this repository is a self-contained (or cleanly layered) chapter written as **executable prose**. Read the comments from top to bottom like book chapters, run each file, and pay special attention to the **"What to Glean for LLMs"** callouts at the end of every section.

All code uses **pure Python 3 (standard library only)**—no `numpy`, `torch`, or `tensorflow` required yet. Why? Because frameworks hide the mechanics behind C++/CUDA kernels. Once you build autograd, backpropagation, softmax, cross-entropy, BPE tokenization, and self-attention in plain Python, switching to PyTorch will feel like switching from writing a linked list in C to using `std::vector` or Python `list`.

## Table of Contents

1. [`01_tensors_and_linear_models.py`](./01_tensors_and_linear_models.py) — **Data as Numbers & Linear Models**
   - Vectors, matrices, dot products, and shapes.
   - Why every layer in an LLM is fundamentally `y = x @ W + b`.
2. [`02_loss_and_gradient_descent.py`](./02_loss_and_gradient_descent.py) — **Loss Functions & Gradient Descent**
   - Measuring error, derivatives as "sensitivity knobs," and the 4-step training loop.
3. [`03_autograd_and_backprop.py`](./03_autograd_and_backprop.py) — **Automatic Differentiation & Backpropagation**
   - Building a real computation-graph autograd engine (`Value`) from scratch using the chain rule.
4. [`04_neural_networks_and_nonlinearity.py`](./04_neural_networks_and_nonlinearity.py) — **Neurons, Layers, Nonlinearity & MLPs**
   - Why linear layers alone collapse, how activations (ReLU/tanh) bend space, and solving XOR.
5. [`05_probability_softmax_and_cross_entropy.py`](./05_probability_softmax_and_cross_entropy.py) — **Logits, Softmax, Cross-Entropy & Language Modeling**
   - Turning raw scores into probabilities, the universal LLM loss function, perplexity, and training a next-character generator.
6. [`06_tokens_embeddings_and_context.py`](./06_tokens_embeddings_and_context.py) — **Tokenization, Embeddings & Positional Encoding**
   - Subword tokenization (mini-BPE), learned embedding lookup tables, and why order must be explicitly encoded.
7. [`07_attention_and_tiny_llm_bridge.py`](./07_attention_and_tiny_llm_bridge.py) — **Self-Attention & The Bridge to LLMs**
   - Query/Key/Value as a differentiable dictionary lookup, causal masking, residual connections, LayerNorm, and a full mini-Transformer block.

## Running the Chapters

From this directory, run any chapter with Python 3.8+:

```bash
python 01_tensors_and_linear_models.py
python 02_loss_and_gradient_descent.py
python 03_autograd_and_backprop.py
python 04_neural_networks_and_nonlinearity.py
python 05_probability_softmax_and_cross_entropy.py
python 06_tokens_embeddings_and_context.py
python 07_attention_and_tiny_llm_bridge.py
```

## Where to Go After Chapter 7

Once you finish these 7 files, you have 100% of the conceptual foundation needed to:
1. Learn **PyTorch** (`torch.Tensor`, `nn.Module`, `AdamW`)—which is just Chapter 3 + Chapter 1 running on a GPU.
2. Build **nanoGPT** (a full character/subword GPT-2 trained on real text).
3. Understand modern LLM innovations (RoPE, KV-cache, FlashAttention, LoRA, RLHF/DPO) as straightforward engineering extensions of these exact primitives.
