# LLM Programming — From RNNs to Pretrained LLMs

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jeonghoon-jang/llm-programming/blob/main/labs/lab05_transformer.ipynb)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![GPU](https://img.shields.io/badge/Colab-T4%2016GB-F9AB00?logo=googlecolab&logoColor=white)

Study log for the core building blocks of language models in PyTorch —
from recurrent models to attention, Transformers, pretrained LLMs, and parameter-efficient fine-tuning.

**Coursework:** *LLM Programming*, Dept. of Computer Science, Sangmyung University (Fall 2026)

---

## Highlights

- [BeRP compact Transformer LM](hw/hw_berp_compact_lm.ipynb): 636,544 parameters, validation PPL 16.86, and 30/30. Includes a weight-tying comparison.
- [HW7 LoRA fine-tuning](hw/hw07_lora.ipynb): Qwen2.5-1.5B with 1,089,536 trainable parameters (0.0705%); T4 peak memory 3.47 GB and adapter size 4.2 MB.

## How I study

I study language-model building blocks through annotated code and experiments, then compare results such as weight tying and parameter-efficient fine-tuning. The table below distinguishes published notebooks from material still being organized.

## Labs

| # | Topic | What gets implemented | Notebook | Status |
|---|---|---|---|---|
| 02–04 | Prerequisites | N-gram, Word2Vec, RNN, LSTM → consolidated into `common/`, `models/` | — | ✅ |
| 05 | Transformer | Setup and Lab 4 reproduction | [Notebook](labs/lab05_transformer.ipynb) | In progress |
| 06 | Pretrained LLM | Tokenization and next-token generation | — | Not published |
| 07 | Fine-tuning | LoRA and QLoRA study | — | Not published |
| HW6 | BeRP compact LM | Transformer LM and weight-tying comparison | [Notebook](hw/hw_berp_compact_lm.ipynb) | Published |
| HW7 | LoRA | Qwen2.5-1.5B fine-tuning | [Notebook](hw/hw07_lora.ipynb) | Published |

## Structure

`common/` and `models/` contain the shared language-model code. `labs/` contains the Lab 05 setup and reproduction; `hw/` contains the BeRP and LoRA notebooks with saved outputs. `notes/` is reserved for study logs and `data/` for local data.

## Notes

- Lab code is based on the course materials of *LLM Programming* (Sangmyung University).
  Annotations, experiments, and notes are my own; parts reconstructed without a reference are marked `# [추측]`.
- Environment: Google Colab (free tier, NVIDIA T4).
