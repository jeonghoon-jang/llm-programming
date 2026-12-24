# Lab 07 — LoRA and QLoRA

This note separates the LoRA homework result from the QLoRA concept; the standalone Lab 7 notebook is not yet published.

## Key ideas

LoRA freezes the base weight and learns a low-rank update instead of updating the full matrix. The adapter can be saved separately from the base model.

QLoRA combines a quantized frozen base model with trainable LoRA adapters. Quantizing the base is not the same as training all its 4-bit weights.

## Shape

For a linear weight W in R^(d_out x d_in), A is r x d_in and B is d_out x r. The update is (alpha/r) BA, so its shape matches W. In HW7, r=8 and alpha=16.

## HW7: what was tried

[HW7 notebook](../hw/hw07_lora.ipynb) applies LoRA to q_proj and v_proj of Qwen2.5-1.5B, with dropout 0.05 and no bias training. It compares generation before and after fine-tuning.

The notebook reports 1,089,536 trainable parameters out of 1,544,803,840 (0.0705%). Its summary reports a T4 peak of 3.47 GB and a 4.2 MB adapter. These are for that run, not a general memory benchmark.

## Next

Reproduce QLoRA under the same settings and record peak memory and generation separately. A QLoRA result is not claimed here.
