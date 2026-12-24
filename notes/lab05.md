# Lab 05 — Attention and Transformer

## Key ideas

Causal self-attention mixes information from earlier positions while masking future tokens. Positional information distinguishes token order.

A Transformer block combines attention with residual connections, normalization and a feed-forward network. The output projection produces next-token logits.

## Shapes

With batch B, sequence length T, embedding size D and vocabulary V: token IDs are [B,T], embeddings and hidden states are [B,T,D], single-head attention scores are [B,T,T], and logits are [B,T,V]. The causal mask acts on the T x T scores before softmax.

## Work in this repository

The current [Lab 05 notebook](../labs/lab05_transformer.ipynb) is setup and Lab 04 reproduction, not a completed four-model comparison. The [BeRP homework](../hw/hw_berp_compact_lm.ipynb) provides a separate compact Transformer LM and a weight-tying comparison; its recorded validation PPL is 16.86 with 636,544 parameters.

## Next

Add the remaining Lab 05 attention and Transformer work with its outputs when the original notebook is available; compare models under the same data and evaluation settings.
