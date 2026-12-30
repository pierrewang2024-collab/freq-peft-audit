#!/usr/bin/env python3
"""Generate the main paper figures (camera-ready): model names are unified to GPT-2-Medium and Llama-3-8B."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.ticker as mticker

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")
os.makedirs(FIG, exist_ok=True)
D = json.load(open(os.path.join(HERE, "all_results.json")))

plt.rcParams.update({
    "font.size": 10.5, "axes.titlesize": 11.5, "axes.labelsize": 11,
    "legend.fontsize": 8.8, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "DejaVu Sans",
    "axes.formatter.use_mathtext": False,
})

CLR = {"LoRA": "#1f77b4", "DoRA": "#17becf", "WaveFT": "#d62728", "Fisher": "#ff7f0e",
       "Vanilla": "#2ca02c", "RandomUniform": "#7f7f7f", "LoCA": "#9467bd",
       "Fisher-c_attn": "#8c564b"}
MK = {"LoRA": "*", "DoRA": "D", "WaveFT": "s", "Fisher": "^", "Vanilla": "o",
      "RandomUniform": "v", "LoCA": "P", "Fisher-c_attn": "X"}

def savefig(fig, name, exts=("pdf",)):
    for ext in exts:
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"))
    plt.close(fig)
    print("saved", name)

PARETO_EPS = 0.15

def pareto_frontier(pts, eps=PARETO_EPS):
    front, best = [], -float("inf")
    for t, b in sorted(pts):
        if b > best + eps:
            front.append((t, b))
            best = b
    return front

def train_minutes(v):
    vals = [x for x in v.get("train_phase_min", {}).get("vals", []) if x > 0]
    if not vals:
        raise ValueError("missing train_phase_min")
    return float(np.mean(vals))

# ============ Fig 1: Pareto ============
fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.5))
panels = [
    ("webnlg_gpt2_b1nr0", "(a) GPT-2-Medium WebNLG (98K)"),
    ("e2e_gpt2_b5nr2", "(b) GPT-2-Medium E2E (98K)"),
    ("llama_b1nr2", "(c) Llama-3-8B WebNLG (426K)"),
]
LBL = dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.82)
OFF = {
    ("webnlg_gpt2_b1nr0", "LoRA"): (-30, 9),
    ("webnlg_gpt2_b1nr0", "DoRA"): (4, -17),
    ("webnlg_gpt2_b1nr0", "WaveFT"): (9, -4),
    ("webnlg_gpt2_b1nr0", "LoCA"): (9, -4),
    ("webnlg_gpt2_b1nr0", "Fisher"): (-40, 5),
    ("webnlg_gpt2_b1nr0", "Vanilla"): (-50, 5),
    ("e2e_gpt2_b5nr2", "LoRA"): (-30, 9),
    ("e2e_gpt2_b5nr2", "DoRA"): (0, 10),
    ("e2e_gpt2_b5nr2", "WaveFT"): (8, 7),
    ("e2e_gpt2_b5nr2", "LoCA"): (-34, -14),
    ("e2e_gpt2_b5nr2", "Fisher"): (0, 9),
    ("e2e_gpt2_b5nr2", "Vanilla"): (0, -16),
    ("llama_b1nr2", "LoRA"): (-14, -22),
    ("llama_b1nr2", "DoRA"): (8, 9),
    ("llama_b1nr2", "WaveFT"): (0, -15),
    ("llama_b1nr2", "Fisher"): (9, -3),
    ("llama_b1nr2", "Vanilla"): (9, -13),
    ("llama_b1nr2", "LoCA"): (9, 7),
}
STYLE = {
    ("e2e_gpt2_b5nr2", "Vanilla"): dict(ms=13, mfc="white", mec=CLR["Vanilla"], mew=1.6),
    ("e2e_gpt2_b5nr2", "Fisher"): dict(zorder=4),
}
for ax, (sec, title) in zip(axes, panels):
    M = D[sec]
    methods = [m for m in ("LoRA", "DoRA", "WaveFT", "Fisher", "Vanilla", "LoCA") if M.get(m) and M[m]["BLEU"]]
    pts, pt_meta = [], []
    for m in methods:
        v = M[m]
        tm = train_minutes(v)
        b, sd = v["BLEU"]["mean"], v["BLEU"]["sd"]
        pts.append((tm, b))
        pt_meta.append((m, tm, b, sd))
    front = pareto_frontier(pts)
    ft, fb = zip(*front)
    ybot = min(b for _, _, b, _ in pt_meta) - 2.5
    xs_step = list(ft) + [max(p[1] for p in pt_meta) * 1.6]
    ys_step = list(fb) + [fb[-1]]
    ax.fill_between(xs_step, ys_step, ybot, step="post",
                    color="#9e9e9e", alpha=0.10, lw=0, zorder=0)
    ax.step(ft, fb, where="post", color="#555555", lw=1.5, ls=(0, (4, 2)),
            zorder=1, solid_capstyle="round")
    for m, tm, b, sd in pt_meta:
        st = STYLE.get((sec, m), {})
        ax.errorbar(tm, b, yerr=sd, fmt=MK[m], color=CLR[m],
                    ms=st.get("ms", 11 if m == "LoRA" else 8),
                    capsize=3, lw=1.4, mew=st.get("mew", 1.2),
                    mec=st.get("mec", "white" if m != "LoRA" else CLR[m]),
                    mfc=st.get("mfc", CLR[m] if m != "LoRA" else "white"),
                    zorder=st.get("zorder", 3 if m == "LoRA" else 2))
        dx, dy = OFF.get((sec, m), (6, 4))
        ax.annotate(m, (tm, b), xytext=(dx, dy), textcoords="offset points",
                    fontsize=9.2, color=CLR[m], fontweight="bold", bbox=LBL)
    ax.set_xscale("log")
    tmin = min(p[1] for p in pt_meta)
    tmax = max(p[1] for p in pt_meta)
    ax.set_xlim(tmin / 2, tmax * 1.6)
    ax.set_ylim(bottom=ybot)
    ax.set_xticks([t for t in (10, 30, 100, 300, 1000, 3000, 10000)
                   if tmin / 2 <= t <= tmax * 1.6])
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.ticklabel_format(axis="x", style="plain")
    ax.set_xlabel("Training-phase wall-clock (min)")
    ax.set_title(title, pad=8)
    ax.grid(True, which="both", alpha=0.22, lw=0.5)
axes[0].set_ylabel("BLEU (3 seeds, mean ± SD)")
axes[1].plot([], [], color="#555555", lw=1.5, ls=(0, (4, 2)),
             label="Pareto frontier\n(grey: dominated)")
axes[1].legend(frameon=False, loc=(0.04, 0.05), fontsize=8.4)
fig.subplots_adjust(wspace=0.24)
_wn = D["webnlg_gpt2_b1nr0"]
_wn_ratio = train_minutes(_wn["WaveFT"]) / train_minutes(_wn["LoRA"])
axes[0].annotate(f"WaveFT (96 proj.): {_wn_ratio:.1f}× cost", xy=(13, 32.2), xytext=(13, 32.2),
                 fontsize=8.6, color="#d62728", bbox=LBL)
axes[1].annotate("WaveFT (96 proj.): 1.9× cost", xy=(122, 12.9), xytext=(95, 12.42),
                 fontsize=8.6, color="#d62728", bbox=LBL)
axes[2].annotate("WaveFT: dominated by LoRA\n(11.7× training cost)",
                 xy=(2750, 27.9), xytext=(230, 26.35), va="bottom",
                 fontsize=8.6, color="#d62728", bbox=LBL,
                 arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0))
savefig(fig, "fig1_pareto_time_bleu")

# ============ Fig 2: budget curves ============
fig, ax = plt.subplots(figsize=(5.4, 3.8))
C = D["webnlg_gpt2_budget_curves"]
budgets = [24, 48, 96, 192]
for m in ("Fisher", "Vanilla", "RandomUniform"):
    xs, ys, es = [], [], []
    for b in budgets:
        k = f"{b}K"
        if k in C.get(m, {}):
            xs.append(b); ys.append(C[m][k]["BLEU"]["mean"]); es.append(C[m][k]["BLEU"]["sd"])
    ax.errorbar(xs, ys, yerr=es, marker=MK[m], color=CLR[m], ms=7, capsize=3,
                lw=1.6, label=m, mfc="white", mew=1.4)
REF_LBL = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)
W = D["webnlg_gpt2_b1nr0"]
ax.axhline(W["LoRA"]["BLEU"]["mean"], color=CLR["LoRA"], ls="--", lw=1.3, alpha=0.85)
ax.text(185, W["LoRA"]["BLEU"]["mean"] - 0.35, "LoRA r1 (98K, 5e-4)", color=CLR["LoRA"],
        fontsize=8.6, ha="right", va="top", bbox=REF_LBL)
ax.axhline(W["WaveFT"]["BLEU"]["mean"], color=CLR["WaveFT"], ls=":", lw=1.3, alpha=0.85)
ax.text(185, W["WaveFT"]["BLEU"]["mean"] + 0.35, "WaveFT (98K, 96 proj.)", color=CLR["WaveFT"],
        fontsize=8.6, ha="right", va="bottom", bbox=REF_LBL)
ax.set_xscale("log"); ax.set_xticks(budgets); ax.set_xticklabels([f"{b}K" for b in budgets])
ax.minorticks_off()
ax.set_xlabel("Trainable spectrum parameters"); ax.set_ylabel("BLEU (3 seeds)")
ax.set_title("GPT-2-Medium WebNLG budget curves", pad=8)
ax.legend(frameon=False, loc="lower right")
ax.grid(True, alpha=0.22, lw=0.5)
savefig(fig, "fig2_budget_curves")

# ============ Fig 3: per-seed plot ============
fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9), sharey=False)
for ax, (sec, title) in zip(axes, [
        ("webnlg_gpt2_b1nr0", "(a) GPT-2-Medium WebNLG (98K, greedy)"),
        ("e2e_gpt2_b5nr2", "(b) GPT-2-Medium E2E (98K)"),
        ("llama_b1nr2", "(c) Llama-3-8B WebNLG (426K)")]):
    M = D[sec]
    methods = [m for m in ("LoRA", "DoRA", "WaveFT", "Fisher", "Vanilla", "LoCA") if M.get(m)]
    xs = np.arange(len(methods))
    for i, m in enumerate(methods):
        vals = M[m]["BLEU"]["vals"]
        jit = np.linspace(-0.13, 0.13, len(vals))
        ax.scatter(i + jit, vals, s=46, color=CLR[m], marker=MK[m], zorder=3,
                   edgecolors="white", linewidths=0.7)
        mean = np.mean(vals)
        ax.hlines(mean, i - 0.24, i + 0.24, color=CLR[m], lw=2.0, alpha=0.75, zorder=2)
    ax.set_xticks(xs); ax.set_xticklabels(methods, rotation=28, ha="right")
    ax.set_title(title, pad=8)
    ax.grid(True, axis="y", alpha=0.22, lw=0.5)
axes[0].set_ylabel("BLEU per seed (bars: 3-seed mean)")
savefig(fig, "fig3_per_seed")

# ============ Fig 4: gap relative to LoRA ============
fig, ax = plt.subplots(figsize=(6.8, 4.0))
settings = [("webnlg_gpt2_b1nr0", "GPT-2-Medium\nWebNLG"), ("e2e_gpt2_b5nr2", "GPT-2-Medium\nE2E"), ("llama_b1nr2", "Llama-3-8B\nWebNLG")]
methods = ["WaveFT", "Fisher", "Vanilla", "LoCA", "DoRA"]
w, gap = 0.15, 0.02
for j, m in enumerate(methods):
    deltas = []
    for sec, _ in settings:
        M = D[sec]
        deltas.append(M[m]["BLEU"]["mean"] - M["LoRA"]["BLEU"]["mean"])
    pos = np.arange(len(settings)) + (j - (len(methods) - 1) / 2) * (w + gap)
    bars = ax.bar(pos, deltas, width=w, color=CLR[m], label=m, edgecolor="white", lw=0.6)
    for p, dv in zip(pos, deltas):
        ax.text(p, dv + (0.15 if dv >= 0 else -0.45), f"{dv:+.1f}", ha="center",
                fontsize=7.6, color=CLR[m], fontweight="bold")
ax.axhline(0, color="black", lw=1.1)
ax.set_xticks(np.arange(len(settings)))
ax.set_xticklabels([s[1] for s in settings])
ax.set_ylabel(r"$\Delta$BLEU vs LoRA (Table 2 baseline)")
ax.set_title("Frequency-domain methods vs LoRA across settings", pad=8)
ax.legend(frameon=False, ncol=5, loc="upper right", fontsize=9)
ax.grid(True, axis="y", alpha=0.22, lw=0.5)
ax.set_ylim(-14.8, 4.4)
savefig(fig, "fig4_scale_effect")

# ============ Fig 5: DoRA LR sensitivity ============
fig, ax = plt.subplots(figsize=(5.2, 3.6))
G = D["webnlg_dora_grid_b1nr0"]
lrs = ["1e-4", "2e-4", "5e-4"]
for i, lr in enumerate(lrs):
    v = G[lr]
    vals = v["BLEU"]["vals"]
    jit = np.linspace(-0.06, 0.06, len(vals))
    ax.scatter(i + jit, vals, s=52, color=CLR["DoRA"], marker="D", edgecolors="white", zorder=3)
    ax.hlines(np.mean(vals), i - 0.16, i + 0.16, color=CLR["DoRA"], lw=2.2, alpha=0.8)
ax.axhline(D["webnlg_gpt2_b1nr0"]["LoRA"]["BLEU"]["mean"], color=CLR["LoRA"], ls="--", lw=1.3)
ax.text(0.02, D["webnlg_gpt2_b1nr0"]["LoRA"]["BLEU"]["mean"] + 0.3, "LoRA r1 (5e-4)",
        color=CLR["LoRA"], fontsize=9)
ax.set_xticks(range(3)); ax.set_xticklabels(lrs)
ax.set_xlabel("DoRA r=1 learning rate"); ax.set_ylabel("BLEU (3 seeds)")
ax.set_title("DoRA LR sensitivity (GPT-2-Medium WebNLG, +75% params)", pad=8)
ax.grid(True, axis="y", alpha=0.22, lw=0.5)
savefig(fig, "fig5_dora_lr_sensitivity")

# ============ Fig 7: effective rank of Delta W ============
S = json.load(open(os.path.join(HERE, "spectral_energy.json")))
_V3 = "_meta" in S
_ER = "effective_rank" if _V3 else "effective_rank_top256"
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))
_all = []
for ax, model, mname in zip(axes, ("gpt2", "llama"), ("(a) GPT-2-Medium", "(b) Llama-3-8B")):
    lt_f = S[model]["Fisher"]["by_layer_type"]
    lt_v = S[model]["Vanilla"]["by_layer_type"]
    names = list(lt_f.keys())
    disp = [n.replace("attn.c_attn", "c_attn").replace("mlp.c_fc", "c_fc") for n in names]
    xs = np.arange(len(names))
    fv = [lt_f[k][_ER] for k in names]
    vv = [lt_v[k][_ER] for k in names]
    _all += fv + vv
    ax.scatter(xs - 0.16, fv, s=64, marker="^", color=CLR["Fisher"],
               edgecolors="white", linewidths=0.7, zorder=3, label="Fisher")
    ax.scatter(xs + 0.16, vv, s=64, marker="o", color=CLR["Vanilla"],
               edgecolors="white", linewidths=0.7, zorder=3, label="Vanilla")
    ax.set_xticks(xs); ax.set_xticklabels(disp, rotation=42, ha="right", fontsize=8.4)
    ax.tick_params(axis="x", pad=7)
    ax.set_yscale("log")
    ax.set_title(f"{mname} ({len(names)} projection types)", pad=8)
    ax.grid(True, axis="y", which="both", alpha=0.22, lw=0.5)
for ax in axes:
    ax.set_ylim(max(min(_all) / 1.6, 0.5), max(_all) * 1.6)
axes[0].set_ylabel(r"Effective rank of $\Delta W$")
axes[0].legend(frameon=False, loc="center left", fontsize=9)
fig.tight_layout()
savefig(fig, "fig7_effective_rank")

# ============ Fig 9: NLU accuracy ============
NLU_X = {
    "WaveFT":  (0.9079, 0.0017, 0.5680, 0.0457),
    "LoCA":    (0.9010, 0.0117, 0.6619, 0.0042),
    "PSO":   (0.8815, 0.0096, 0.6258, 0.0315),
    "GA-SA": (0.8834, 0.0118, 0.5487, 0.0911),
    "CS":    (0.8846, 0.0113, 0.5884, 0.0674),
}
NLU_ORDER = [("Full FT", "full_ft"), ("LoRA", "lora"), ("DoRA", "dora"),
             ("Vanilla", "vanilla_fourierft"),
             ("WaveFT", None), ("LoCA", None),
             ("PSO", None), ("GA-SA", None), ("CS", None)]
NLU_CLR = {"Full FT": "#8c564b", "LoRA": CLR["LoRA"], "DoRA": CLR["DoRA"],
           "Vanilla": CLR["Vanilla"], "WaveFT": CLR["WaveFT"], "LoCA": CLR["LoCA"],
           "PSO": "#7f7f7f", "GA-SA": "#b0b0b0", "CS": "#4a4a4a"}

fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
xs = np.arange(len(NLU_ORDER))
for ax, task, title in zip(axes, ("sst2", "rte"),
                           ("(a) SST-2 (67K train)", "(b) RTE (2.5K train)")):
    for i, (disp, jk) in enumerate(NLU_ORDER):
        if jk:
            a = D["nlu_roberta"][f"{task}/{jk}"]["accuracy"]
            m, sd = a["mean"] * 100, a["sd"] * 100
        else:
            m = NLU_X[disp][0 if task == "sst2" else 2] * 100
            sd = NLU_X[disp][1 if task == "sst2" else 3] * 100
        ax.errorbar(i, m, yerr=sd, fmt="o", ms=7, color=NLU_CLR[disp],
                    capsize=3, lw=1.4, mec="white", mew=1.0, zorder=3)
    ax.set_xticks(xs)
    ax.set_xticklabels([d for d, _ in NLU_ORDER], fontsize=8.4)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(title, pad=8)
    ax.grid(True, axis="y", alpha=0.22, lw=0.5)
axes[1].axhline(50, color="#d62728", ls="--", lw=1.2, alpha=0.8)
axes[1].text(0.02, 50.8, "chance level", color="#d62728", fontsize=8.4,
             transform=axes[1].get_yaxis_transform(), va="bottom")
axes[1].set_ylim(bottom=44)
axes[1].annotate("seed 43:\n47.29%", xy=(7, 54.87), xytext=(5.0, 46.5),
                 fontsize=8.2, color="#b0b0b0",
                 arrowprops=dict(arrowstyle="->", color="#b0b0b0", lw=1.0))
fig.tight_layout()
savefig(fig, "fig9_nlu_accuracy")

print("all figures regenerated in", FIG)
