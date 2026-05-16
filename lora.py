"""
LoRA from Scratch — Low-Rank Adaptation in Pure PyTorch
========================================================
Hu et al., 2021. The fine-tuning method that put trillion-parameter LLMs
within reach of consumer hardware.

The idea in one line:
    y = W x + (BA) x        where A: r×in, B: out×r, with r << min(in, out)

W is frozen. Only A and B are trained. BA is a rank-r update to the
frozen weight matrix W — a rank-r approximation of the weight change
the model needs to adapt to the new task.

Why "low-rank"?  Empirically, the change in weights during fine-tuning
has very low intrinsic rank: roughly speaking, fine-tuning only nudges
the model along a low-dimensional manifold of "useful updates." LoRA
forces the parameterisation to live on that manifold, so a tiny rank-r
delta can recover most of the gain of full fine-tuning.

Initialisation:
    A ~ Normal(0, 1/r)     (small random)
    B = 0                  (zero)
    -> BA = 0 at init, so the model starts as the *exact* pretrained model

Two hyperparameters:
    r       : the rank (4, 8, 16 typical for LLM fine-tuning)
    alpha   : scaling constant; effective scale is alpha/r so r-changes
              don't require re-tuning the learning rate
"""

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """
    Wraps a frozen nn.Linear and adds a trainable low-rank update B @ A.

    The base linear's weight and bias remain frozen (requires_grad=False).
    Only A and B are trained.

    Forward:    y = base(x) + (alpha/r) * (x @ A^T) @ B^T
    """

    def __init__(self, base: nn.Linear, rank: int = 4, alpha: float = 8.0):
        super().__init__()
        self.base = base
        # Freeze the base weights — gradients are disabled, not the param itself.
        for p in self.base.parameters():
            p.requires_grad_(False)

        in_features = base.in_features
        out_features = base.out_features
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank

        # A: (rank, in_features), B: (out_features, rank)
        # Init A with small Gaussian, B with zeros -> initial update is exactly 0
        self.A = nn.Parameter(torch.randn(rank, in_features) / rank)
        self.B = nn.Parameter(torch.zeros(out_features, rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        # Low-rank update: x @ A^T -> (..., rank); then @ B^T -> (..., out)
        lora_out = (x @ self.A.T) @ self.B.T * self.scale
        return base_out + lora_out

    def lora_parameters(self):
        return [self.A, self.B]


def inject_lora(module: nn.Module, target_class=nn.Linear,
                rank: int = 4, alpha: float = 8.0):
    """
    Recursively replace every *target_class* submodule of *module* with a
    LoRALinear wrapper of the same shape. Returns the list of inserted
    LoRA layers so the caller can collect their trainable parameters.
    """
    injected = []
    for name, child in list(module.named_children()):
        if isinstance(child, target_class):
            lora = LoRALinear(child, rank=rank, alpha=alpha)
            setattr(module, name, lora)
            injected.append(lora)
        else:
            injected.extend(inject_lora(child, target_class, rank, alpha))
    return injected


def count_trainable(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def count_total(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def freeze_all(module: nn.Module):
    for p in module.parameters():
        p.requires_grad_(False)


def unfreeze_all(module: nn.Module):
    for p in module.parameters():
        p.requires_grad_(True)
