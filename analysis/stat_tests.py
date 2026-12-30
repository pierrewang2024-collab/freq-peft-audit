#!/usr/bin/env python3
"""
Statistical tests: all key method comparisons (n=3 vs n=3)
Method: two-tailed Welch's t-test + Cohen's d (pooled) + per-seed paired differences
Note: with n=3 the power is limited (df≈3-4; the smallest attainable two-tailed p is about 0.02-0.05),
     so the paper also reports effect sizes and sign agreement across seeds (3/3).
No scipy: the t-distribution CDF is implemented with the regularized incomplete beta function (Numerical Recipes).
"""
import json, math, os

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "all_results.json")))

def betacf(a, b, x):
    MAXIT, EPS, FPMIN = 200, 3e-12, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < FPMIN: d = FPMIN
    d = 1.0 / d; h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN: d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN: c = FPMIN
        d = 1.0 / d; h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN: d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN: c = FPMIN
        d = 1.0 / d; de = d * c; h *= de
        if abs(de - 1.0) < EPS: break
    return h

def betai(a, b, x):
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                  + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * betacf(a, b, x) / a
    return 1.0 - bt * betacf(b, a, 1.0 - x) / b

def t_sf(t, df):
    """P(T > t); two-tailed uses 2*t_sf(|t|, df)"""
    return 0.5 * betai(df / 2.0, 0.5, df / (df + t * t))

def welch(a, b):
    n1, n2 = len(a), len(b)
    m1, m2 = sum(a) / n1, sum(b) / n2
    v1 = sum((x - m1) ** 2 for x in a) / (n1 - 1)
    v2 = sum((x - m2) ** 2 for x in b) / (n2 - 1)
    se2 = v1 / n1 + v2 / n2
    t = (m1 - m2) / math.sqrt(se2)
    df = se2 ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
    p = 2 * t_sf(abs(t), df)
    sp = math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    d = (m1 - m2) / sp if sp > 0 else float("inf")
    return t, df, p, d, m1 - m2

def pairs(a, b, sa=(42, 43, 44)):
    """Per-seed pairing (sign agreement when seeds are aligned)"""
    out = []
    for s in sa:
        if s < len(a) + 42 and s - 42 < len(a) and s - 42 < len(b):
            out.append(a[s - 42] - b[s - 42])
    return out

COMPARISONS = {
  "webnlg_gpt2_b1nr0": [
    ("WaveFT", "LoRA"), ("DoRA", "LoRA"), ("Fisher", "LoRA"),
    ("Vanilla", "LoRA"), ("LoCA", "LoRA"), ("Fisher", "Vanilla"),
    ("WaveFT", "DoRA"),
  ],
  "e2e_gpt2_b5nr2": [
    ("WaveFT", "LoRA"), ("DoRA", "LoRA"), ("Fisher", "Vanilla"),
    ("WaveFT", "Fisher"),
  ],
  "llama_b1nr2": [
    ("DoRA", "LoRA"), ("Fisher", "LoRA"), ("LoCA", "LoRA"),
    ("WaveFT", "LoRA"), ("Vanilla", "LoRA"), ("Fisher", "Vanilla"),
    ("WaveFT", "Fisher"),
  ],
}

lines = ["# Statistical tests (Welch's t, two-tailed, n=3 vs n=3)", "",
         "| Matrix | Comparison | ΔBLEU | t | df | p | Cohen's d | Same sign across seeds |",
         "|---|---|---:|---:|---:|---:|---:|---|"]
sig_count = total = 0
for sec, comps in COMPARISONS.items():
    M = D[sec]
    for m1, m2 in comps:
        a = M[m1]["BLEU"]["vals"]; b = M[m2]["BLEU"]["vals"]
        t, df, p, d, dm = welch(a, b)
        same = all((x - y) * dm > 0 for x, y in zip(a, b))
        total += 1
        if p < 0.05: sig_count += 1
        flag = "*" if p < 0.05 else ""
        lines.append(f"| {sec} | {m1} vs {m2} | {dm:+.3f} | {t:.2f} | {df:.1f} | "
                     f"{p:.4f}{flag} | {d:+.2f} | {'3/3' if same else 'no'} |")

lines += ["", f"{sig_count} of {total} comparisons have p<0.05.",
          "", "## NLU（accuracy）", "",
          "| Task | Comparison | Δacc | t | df | p | d |", "|---|---|---:|---:|---:|---:|---:|---:|"]
for task in ("sst2", "rte"):
    N = D["nlu_roberta"]
    for m1, m2 in (("lora", "vanilla_fourierft"), ("dora", "vanilla_fourierft"),
                   ("full_ft", "vanilla_fourierft")):
        k1, k2 = f"{task}/{m1}", f"{task}/{m2}"
        if k1 not in N or k2 not in N: continue
        a = N[k1]["accuracy"]["vals"]; b = N[k2]["accuracy"]["vals"]
        t, df, p, d, dm = welch(a, b)
        lines.append(f"| {task} | {m1} vs {m2} | {dm*100:+.2f}pp | {t:.2f} | {df:.1f} | {p:.4f} | {d:+.2f} |")

lines += ["",
    "## Methodological notes",
    "1. A per-example paired bootstrap is not possible: historical runs store only corpus-level metrics (metrics.json),",
    "   and per-example scores exist only for the first 50 examples (nlg_samples.jsonl), not for the full validation set.",
    "2. With n=3 the smallest attainable permutation-test p is 1/C(6,3)=0.10 (>0.05), so Welch's t is used,",
    "   supported by the effect size Cohen's d and by sign agreement across seeds (3/3) as robustness evidence.",
    "3. The unified-decoding re-score (b5/nr2→b1/nr0) is a deterministic evaluation of the same weights; no test is needed.",
    "4. A per-example test would require re-running evaluation with the saved adapters and storing per-example BLEU;",
    "   see the notes next to spectral_energy_analysis.py (optional)."
]

out = os.path.join(HERE, "statistical_tests.md")
open(out, "w").write("\n".join(lines))
print("\n".join(lines[:40]))
print("...\nsaved:", out)
