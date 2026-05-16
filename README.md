# LoRA from Scratch

A 3-part "Build in Public" series implementing low-rank adaptation in pure PyTorch and benchmarking it against full fine-tuning on a moons-rotation transfer task.

## Series Overview

1. **Part 1: The Low-Rank Decomposition** -- why fine-tuning weight deltas are low-rank, the BA factorization, why A=random / B=0 initialization preserves the base, the alpha/r scaling trick.
2. **Part 2: Fifty Lines of PyTorch** -- a `LoRALinear` wrapper, a recursive injector, and a 5-line `merge_lora` to fold adapters back into the base for zero-overhead inference.
3. **Part 3: 4.59% of the Parameters Beats Full Fine-Tuning** -- adapt a moons-trained MLP to a 45°-rotated moons task; LoRA at rank 2 wins on accuracy at a fraction of the trainable parameters.

## Files

- `lora.py` -- `LoRALinear`, `inject_lora`, helpers (freeze, trainable count, etc.)
- `train.py` -- pretrain, rotate task, three adaptation strategies (scratch / full FT / LoRA at r=2,4,8), decision-boundary plots

## Key Results

| Method | Trainable | % of full FT | Final acc | Time |
|--------|-----------|--------------|-----------|------|
| From scratch | 33,666 | 100.00% | 98.90% | 0.4s |
| Full fine-tune | 33,666 | 100.00% | 99.00% | 0.5s |
| **LoRA (r=2)** | **1,544** | **4.59%** | **99.10%** | 0.5s |
| LoRA (r=4) | 3,088 | 9.17% | 99.10% | 0.5s |
| LoRA (r=8) | 6,176 | 18.34% | 98.90% | 0.5s |

**Zero-shot accuracy of pretrained model on rotated task: 63.2%** (the model retained useful structure but needed adaptation).

**Key insight:** LoRA at rank 2 — 1,544 trainable parameters, 32,122 frozen — matches or beats full fine-tuning. The intrinsic rank of "useful weight changes" is genuinely small. Adding rank past it (r=8) buys noise, not signal.

## The Whole Algorithm

```
y = W x + (alpha/r) * B A x       # W frozen, A and B trainable
A: (rank, in)       ~ Normal(0, 1/r)
B: (out,  rank)     = 0           # so B@A = 0 at init → no behaviour change at t=0
```

## Requirements

- Python 3.10+
- PyTorch
- numpy
- matplotlib

## Usage

```bash
python train.py
```

Outputs: `train.log`, `moons_base.png`, `moons_rotated.png`, `decision_boundary_*.png` (one per method), `trainable_params_vs_accuracy.png`.
