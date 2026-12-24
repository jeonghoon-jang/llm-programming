# LLM Programming — From N-grams to Fine-tuned LLMs

![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![GPU](https://img.shields.io/badge/Colab-T4%2016GB-F9AB00?logo=googlecolab&logoColor=white)

Study log for the core building blocks of language models in PyTorch —
from count-based N-grams and word embeddings to RNNs, attention, Transformers,
pretrained LLMs, and parameter-efficient fine-tuning.

**Coursework:** *LLM Programming*, Dept. of Computer Science, Sangmyung University (Fall 2026)

---

## Highlights

- [HW6 · BeRP compact Transformer LM](hw/hw_berp_compact_lm.ipynb): 636,544 parameters, validation PPL 16.86 (30/30). Includes a weight-tying comparison.
- [HW7 · LoRA fine-tuning](hw/hw07_lora.ipynb): Qwen2.5-1.5B-Instruct with 1,089,536 trainable parameters (0.0705%) on `q_proj`/`v_proj`; T4 peak memory 3.47 GB, adapter 4.2 MB.
- [HW5 · Causal attention heatmap](hw/hw05_attention_heatmap.ipynb): every future position gets exactly 0 weight after masking; each row sums to 1.
- [Lab 02 + HW2 · N-gram perplexity](labs/lab02_ngram.ipynb): on six held-out sentences, unigram PPL is 13.6–24.5 and bigram 1.65–3.36 where defined, while the trigram model gives `inf` on all six — data sparsity made visible.

## How I study

Each lab follows the course code line by line, then goes one step further:

- **Annotated code** — what each line does, with tensor shapes (`[batch, seq, dim]`)
- **Experiments** — change one thing, predict the result first, then measure it
- **Notes** in [`notes/`](notes/) — key ideas, shapes, and what I tried

## Course map

| Step | Topic | Notebook | What it shows |
|---|---|---|---|
| Lab 02 + HW2 | N-gram LM | [lab02_ngram](labs/lab02_ngram.ipynb) | Unigram/bigram/trigram counts, MLE, sampling, perplexity on held-out sentences |
| HW3 | Word2Vec | [hw03_skipgram](hw/hw03_skipgram.ipynb) | Skip-gram with window 1 vs 4, cosine similarity, 2-D PCA |
| Lab 04 | RNN / LSTM | [`common/`](common/), [`models/`](models/) | Shared data/training/sampling code; RNN 31,201 vs LSTM 105,697 params, both converge to loss ≈ 0.65 |
| HW4 | RNN trace | [hw04_rnn_trace](hw/hw04_rnn_trace.ipynb) | One sentence traced through ids → (x, y) → embeddings → logits → top-5 |
| Lab 05 | Attention setup | [lab05_transformer](labs/lab05_transformer.ipynb) | Colab setup and Lab 04 reproduction with the shared package |
| HW5 | Causal self-attention | [hw05_attention_heatmap](hw/hw05_attention_heatmap.ipynb) | Q/K/V attention with causal + padding masks, attention weights as a heatmap |
| HW6 | Compact Transformer LM | [hw_berp_compact_lm](hw/hw_berp_compact_lm.ipynb) | Pre-LN Transformer on BeRP, weight tying, perplexity |
| Lab 06 | Pretrained LLM | — | *Not published* |
| HW7 | LoRA | [hw07_lora](hw/hw07_lora.ipynb) | SFT with prompt masking (`-100`), LoRA, before/after comparison |
| Lab 07 | QLoRA | — | *Not published* (concept notes in [`notes/lab07.md`](notes/lab07.md)) |

## Structure

```
llm-programming/
├── common/   # shared package from Lab 04: vocab & DataLoader, training loop, sampling (temperature, top-k), device
├── models/   # rnn.py, lstm.py
├── labs/     # lab notebooks
├── hw/       # homework notebooks with saved outputs
├── notes/    # per-lab study notes
└── data/     # git-ignored
```

Notebooks that use the shared code import it as `import common as cm`
(`cm.device`, `cm.loader`, `cm.train_model`, `cm.generate_text`, ...).

## Run

1. Open a notebook in Google Colab (*File → Open notebook → GitHub*) or locally in Jupyter.
2. For notebooks that use `common`, clone the repo and run from its root so `import common` works.
3. HW7 needs a GPU (Colab T4) and downloads Qwen2.5-1.5B-Instruct from Hugging Face.

## Notes

- Lab code is based on the course materials of *LLM Programming* (Sangmyung University).
  Annotations, experiments, and notes are my own; parts reconstructed without a reference are marked `# [추측]`.
- Early labs were run locally (MacBook Air M1, CPU); later ones on Google Colab (free tier, NVIDIA T4).
