# Lab 05 — Attention and Transformer

## Key ideas

- An RNN squeezes the whole prefix into one hidden state, so distant words fade and positions must be computed one after another. Attention lets every position look at all earlier positions directly and take a weighted average of them.
- Self-attention has no sense of order, so a learned position embedding is added to each token embedding.
- A causal mask sets future scores to `-inf` before softmax, so a language model cannot see the word it is supposed to predict. A padding mask does the same for `<pad>` keys.
- A Transformer block wraps attention with residual connections, LayerNorm, and a feed-forward network (attention mixes positions; the FFN adds nonlinearity per position).

## Shapes (vanilla single-head attention)

| Tensor | Shape |
|---|---|
| token ids `x` | `[B, T]` |
| `h = tok + pos` | `[B, T, d]` |
| `Q, K, V` | `[B, T, d]` |
| `scores = Q Kᵀ / √d` | `[B, T, T]` (row = query, column = key) |
| causal mask | `[T, T]`, `triu(diagonal=1)` |
| padding mask | `[B, 1, T]` here; `[B, T]` as `key_padding_mask` in `nn.MultiheadAttention` |
| `weights = softmax(scores, dim=-1)` | `[B, T, T]`, each row sums to 1 |
| `context = weights V` | `[B, T, d]` |
| logits | `[B, T, V]` |

## What is in this repository

- [HW5](../hw/hw05_attention_heatmap.ipynb) trains the single-head `AttentionLanguageModel` (200 epochs, final loss ≈ 0.74) and plots its weights for `<bos> i want chinese`. All six future cells are exactly 0, and each row sums to 1. In this run the `chinese` row puts 0.99 on itself and `want` puts 0.63 on itself, so the model leans heavily on the current token in this small corpus.
- [HW6](../hw/hw06_berp_lm.ipynb) is the Transformer side: a 2-layer Pre-LN Transformer LM on BeRP, 636,544 parameters, validation PPL 16.86, with a weight-tying comparison.
- The lab's four-model comparison (RNN / LSTM / Attention / Transformer) is not published; the Lab 04 baseline is in [lab04_reproduction](../labs/lab04_reproduction.ipynb).
