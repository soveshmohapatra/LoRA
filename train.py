"""
LoRA Fine-Tuning Benchmark
===========================
Stage 1: pretrain a 4-layer MLP on standard moons (the "base" task).
Stage 2: define a related target task by rotating the moons by 45°.
Stage 3: adapt the pretrained model to the rotated task three ways:
        (a) Train a fresh MLP from scratch on the rotated task.
        (b) Full fine-tune of the pretrained MLP (all params trainable).
        (c) LoRA fine-tune at ranks 2, 4, 8.

Compare:
    - final accuracy on the rotated task
    - number of trainable parameters
    - training time

The claim being tested: LoRA recovers most of the full-fine-tuning gain
with a tiny fraction of the trainable parameters.

Produces:
    train.log
    moons_base.png, moons_rotated.png
    decision_boundary_*.png
    trainable_params_vs_accuracy.png
"""

import matplotlib
matplotlib.use("Agg")

import sys
import time
import copy
import logging
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from lora import (
    LoRALinear, inject_lora, count_trainable, count_total,
    freeze_all,
)

# ── reproducibility ──────────────────────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ── logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    handlers=[
        logging.FileHandler("train.log", mode="w"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)


# ============================================================================
# Datasets
# ============================================================================
def make_moons(n=1000, noise=0.15, rotation_deg=0.0, seed=SEED):
    """Two-moons with an optional rotation (target-task drift)."""
    rng = np.random.default_rng(seed)
    half = n // 2
    theta = np.linspace(0, np.pi, half)
    x0 = np.cos(theta) + rng.normal(0, noise, size=half)
    y0 = np.sin(theta) + rng.normal(0, noise, size=half)
    x1 = 1.0 - np.cos(theta) + rng.normal(0, noise, size=half)
    y1 = -np.sin(theta) + 0.5 + rng.normal(0, noise, size=half)
    X = np.stack([np.concatenate([x0, x1]), np.concatenate([y0, y1])], axis=1)
    y = np.concatenate([np.zeros(half), np.ones(half)]).astype(np.int64)

    if rotation_deg != 0.0:
        rad = np.deg2rad(rotation_deg)
        R = np.array([[np.cos(rad), -np.sin(rad)],
                      [np.sin(rad),  np.cos(rad)]])
        X = X @ R.T

    perm = rng.permutation(n)
    return (torch.tensor(X[perm], dtype=torch.float32),
            torch.tensor(y[perm]))


# ============================================================================
# Model
# ============================================================================
class MLP(nn.Module):
    """4-layer MLP — fc1 -> tanh -> fc2 -> tanh -> fc3 -> tanh -> fc4."""

    def __init__(self, hidden=128):
        super().__init__()
        self.fc1 = nn.Linear(2, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, hidden)
        self.fc4 = nn.Linear(hidden, 2)
        self.act = nn.Tanh()

    def forward(self, x):
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        x = self.act(self.fc3(x))
        return self.fc4(x)


# ============================================================================
# Training
# ============================================================================
def train(model, X, y, epochs, lr, batch_size, params=None, label="model"):
    """Train *params* (defaults to all model params) on (X, y)."""
    if params is None:
        params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()
    n = X.size(0)
    losses, accs = [], []
    t0 = time.time()
    for _ in range(epochs):
        perm = torch.randperm(n)
        model.train()
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            logits = model(X[idx])
            loss = criterion(logits, y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            model.eval()
            logits = model(X)
            losses.append(criterion(logits, y).item())
            accs.append((logits.argmax(1) == y).float().mean().item())
    train_time = time.time() - t0
    return losses, accs, train_time


# ============================================================================
# Plotting
# ============================================================================
def plot_dataset(X, y, title, filename):
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(X[y == 0, 0], X[y == 0, 1], c="#4C72B0", s=10, alpha=0.7)
    ax.scatter(X[y == 1, 0], X[y == 1, 1], c="#DD8452", s=10, alpha=0.7)
    ax.set_title(title)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)
    log.info(f"Saved {filename}")


def plot_decision_boundary(model, X, y, title, filename):
    model.eval()
    h = 0.02
    x_min, x_max = X[:, 0].min().item() - 0.5, X[:, 0].max().item() + 0.5
    y_min, y_max = X[:, 1].min().item() - 0.5, X[:, 1].max().item() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    grid = torch.tensor(np.c_[xx.ravel(), yy.ravel()], dtype=torch.float32)
    with torch.no_grad():
        preds = model(grid).argmax(1).numpy().reshape(xx.shape)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.contourf(xx, yy, preds, alpha=0.5,
                cmap=ListedColormap(["#c6dbef", "#fdd0a2"]))
    ax.scatter(X[y == 0, 0], X[y == 0, 1], c="#4C72B0", s=10, alpha=0.8)
    ax.scatter(X[y == 1, 0], X[y == 1, 1], c="#DD8452", s=10, alpha=0.8)
    ax.set_title(title)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)
    log.info(f"Saved {filename}")


# ============================================================================
# Main
# ============================================================================
def main():
    log.info("=" * 70)
    log.info("LoRA from Scratch — adapting a moons-trained MLP to a rotated moons task")
    log.info("=" * 70)

    # ── Datasets ─────────────────────────────────────────────────────────────
    X_base, y_base = make_moons(n=1000, noise=0.15, rotation_deg=0)
    X_rot,  y_rot  = make_moons(n=1000, noise=0.15, rotation_deg=45)
    plot_dataset(X_base.numpy(), y_base.numpy(), "Base task: moons",
                 "moons_base.png")
    plot_dataset(X_rot.numpy(), y_rot.numpy(),
                 "Target task: moons rotated by 45°", "moons_rotated.png")

    # ── Stage 1: pretrain ───────────────────────────────────────────────────
    log.info("\n--- Stage 1: pretrain MLP on base moons ---")
    torch.manual_seed(SEED)
    base = MLP(hidden=128)
    _, accs_pre, _ = train(base, X_base, y_base, epochs=100, lr=1e-3, batch_size=128)
    log.info(f"  Base task final accuracy: {accs_pre[-1]:.4f}")
    log.info(f"  Total parameters in base MLP: {count_total(base):,}")

    # Evaluate the pretrained model on the target task (zero-shot transfer baseline)
    with torch.no_grad():
        base.eval()
        zs_acc = (base(X_rot).argmax(1) == y_rot).float().mean().item()
    log.info(f"  Zero-shot accuracy of pretrained MLP on rotated task: {zs_acc:.4f}")

    results = []

    # ── Stage 2a: from scratch on rotated task ───────────────────────────────
    log.info("\n--- (a) From-scratch MLP on rotated task ---")
    torch.manual_seed(SEED + 1)
    fresh = MLP(hidden=128)
    _, accs, t = train(fresh, X_rot, y_rot, epochs=60, lr=1e-3, batch_size=128)
    n_train = count_trainable(fresh)
    log.info(f"  Trainable: {n_train:,}   final acc: {accs[-1]:.4f}   time: {t:.1f}s")
    results.append({"label": "From scratch", "trainable": n_train,
                    "final_acc": accs[-1], "time": t, "model": fresh})

    # ── Stage 2b: full fine-tune ─────────────────────────────────────────────
    log.info("\n--- (b) Full fine-tune of pretrained MLP on rotated task ---")
    full_ft = copy.deepcopy(base)
    for p in full_ft.parameters():
        p.requires_grad_(True)
    _, accs, t = train(full_ft, X_rot, y_rot, epochs=60, lr=1e-3, batch_size=128)
    n_train = count_trainable(full_ft)
    log.info(f"  Trainable: {n_train:,}   final acc: {accs[-1]:.4f}   time: {t:.1f}s")
    results.append({"label": "Full fine-tune", "trainable": n_train,
                    "final_acc": accs[-1], "time": t, "model": full_ft})

    # ── Stage 2c: LoRA at several ranks ──────────────────────────────────────
    for rank in [2, 4, 8]:
        log.info(f"\n--- (c) LoRA(r={rank}) fine-tune of pretrained MLP ---")
        lora_model = copy.deepcopy(base)
        freeze_all(lora_model)
        inject_lora(lora_model, target_class=nn.Linear, rank=rank, alpha=2 * rank)
        n_train = count_trainable(lora_model)
        log.info(f"  Total params: {count_total(lora_model):,}  "
                 f"Trainable (LoRA only): {n_train:,}  "
                 f"({100.0 * n_train / count_total(lora_model):.2f}%)")
        _, accs, t = train(lora_model, X_rot, y_rot, epochs=60, lr=3e-3, batch_size=128)
        log.info(f"  Final acc: {accs[-1]:.4f}   time: {t:.1f}s")
        results.append({"label": f"LoRA (r={rank})", "trainable": n_train,
                        "final_acc": accs[-1], "time": t, "model": lora_model})

    # ── Decision boundaries ─────────────────────────────────────────────────
    for r in results:
        safe = r["label"].lower().replace(" ", "_").replace("(", "").replace(")", "").replace("=", "")
        plot_decision_boundary(r["model"], X_rot, y_rot,
                               f"{r['label']} on rotated moons",
                               f"decision_boundary_{safe}.png")

    # ── Trainable-params vs final-accuracy plot ──────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 4.8))
    colors = ["#888888", "#4C72B0", "#55A868", "#DD8452", "#C44E52"]
    for r, c in zip(results, colors):
        ax.scatter([r["trainable"]], [r["final_acc"]], s=130, color=c,
                   edgecolor="black", linewidth=0.6, label=r["label"])
        ax.annotate(r["label"], (r["trainable"], r["final_acc"]),
                    textcoords="offset points", xytext=(6, 6), fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("Trainable parameters (log)")
    ax.set_ylabel("Final accuracy on rotated task")
    ax.set_title("LoRA: most of the gain with ~1% of the parameters")
    fig.tight_layout()
    fig.savefig("trainable_params_vs_accuracy.png", dpi=150)
    plt.close(fig)
    log.info("\nSaved trainable_params_vs_accuracy.png")

    # ── Summary ──────────────────────────────────────────────────────────────
    log.info("\n" + "=" * 70)
    log.info("SUMMARY")
    log.info("=" * 70)
    log.info(f"{'Method':<20} {'Trainable':>12} {'Frac of full':>14} "
             f"{'Final acc':>10} {'Time':>8}")
    log.info("-" * 70)
    full_n = next(r["trainable"] for r in results if r["label"] == "Full fine-tune")
    for r in results:
        log.info(f"{r['label']:<20} {r['trainable']:>12,} "
                 f"{100.0 * r['trainable'] / full_n:>13.2f}% "
                 f"{r['final_acc']:>10.4f} {r['time']:>7.1f}s")
    log.info(f"\nZero-shot pretrained acc on rotated task: {zs_acc:.4f}")
    log.info("=" * 70)


if __name__ == "__main__":
    main()
