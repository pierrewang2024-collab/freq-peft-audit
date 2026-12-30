#!/usr/bin/env python3
"""Fig 5: training loss + grad_norm curves (12 methods on WebNLG).

Data source: results/U3_*/log_history.json (state.log_history of the HF Trainer)
HF Trainer log format (standard): [{step, loss, grad_norm, learning_rate, epoch}, ...]
"""
import json, glob, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "figs"))
import _helpers as H


def parse_method_from_run(name: str):
    rid = name
    for p in ("SOTA3_", "U3_", "SMOKE_", "PA_", "SOTA_"):
        if rid.startswith(p):
            rid = rid[len(p):]; break
    parts = rid.split("__")[0].split("_")
    if len(parts) < 4: return None
    seed_idx = next((i for i, t in enumerate(parts) if t.startswith("seed")), -1)
    if seed_idx < 4: return None
    method = "_".join(parts[3:seed_idx])
    task = parts[2]
    return method, task


def load_log_history(run_dir: Path):
    p = run_dir / "log_history.json"
    if not p.exists(): return []
    try: return json.load(open(p))
    except Exception: return []


def main():
    plt = H.setup_matplotlib(font_size=9)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # Collect the runs of each method
    method_curves = {}  # method -> [(step, loss, grad_norm), ...]
    for d in sorted(ROOT.glob("results/U3_gpt2_medium_webnlg_*")):
        if not d.is_dir(): continue
        info = parse_method_from_run(d.name)
        if info is None: continue
        method, task = info
        if task != "webnlg": continue
        hist = load_log_history(d)
        # Filter the training log (needs loss + step)
        steps, losses, grads = [], [], []
        for h in hist:
            if not isinstance(h, dict): continue
            if "loss" in h and "step" in h:
                steps.append(int(h["step"]))
                losses.append(float(h["loss"]))
                grads.append(float(h.get("grad_norm", 0)) if h.get("grad_norm") else None)
        if steps:
            method_curves[method] = (steps, losses, grads)

    print(f"[fig5] collected {len(method_curves)} methods on webnlg")

    # Left: train loss
    ax = axes[0]
    for method, (steps, losses, grads) in method_curves.items():
        c = H.COLORS.get(method, "#888")
        ax.plot(steps, losses, label=method.replace("heufouft_", "HF-"),
                color=c, linewidth=1.0, alpha=0.85)
    ax.set_xlabel("step"); ax.set_ylabel("train loss")
    ax.set_title("(a) Training loss", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.3)
    if method_curves:
        ax.legend(fontsize=6, ncol=2, loc="upper right")

    # Right: grad_norm (log scale; methods differ by 100x)
    ax = axes[1]
    for method, (steps, losses, grads) in method_curves.items():
        if not any(g for g in grads): continue
        c = H.COLORS.get(method, "#888")
        valid = [(s, g) for s, g in zip(steps, grads) if g is not None and g > 0]
        if not valid: continue
        s2, g2 = zip(*valid)
        ax.plot(s2, g2, label=method.replace("heufouft_", "HF-"),
                color=c, linewidth=1.0, alpha=0.85)
    ax.set_xlabel("step"); ax.set_ylabel("grad_norm")
    ax.set_yscale("log")
    ax.set_title("(b) Gradient norm (log)", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.3, which="both")

    plt.suptitle("Fig 5: Training dynamics (webnlg, v3uni)", fontsize=11, y=1.02)
    plt.tight_layout()
    H.save_fig(fig, "fig5_training_curves")
    plt.close(fig)


if __name__ == "__main__":
    main()
