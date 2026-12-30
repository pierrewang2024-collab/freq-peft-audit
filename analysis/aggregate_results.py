#!/usr/bin/env python3
"""
Aggregate all final experiment data into all_results.json (v2: explicit mapping, no heuristic matching).
Single data source for the paper's figures, tables, and statistical tests; numbers match the final results document.
"""
import glob, json, os, re
import statistics as st

R = "results"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "all_results.json")

def grab(patterns, seed_re=r"_s(\d+)$"):
    """patterns: list of globs (may contain **); returns {seed: metrics}"""
    rows = {}
    for pat in patterns:
        for d in glob.glob(os.path.join(R, pat)):
            m = os.path.join(d, "metrics.json")
            tag = os.path.basename(d.rstrip("/"))
            if not os.path.isfile(m):
                continue
            mo = re.search(seed_re, tag)
            if not mo:
                continue
            j = json.load(open(m))
            if j.get("BLEU") is None and j.get("eval_accuracy") is None and j.get("accuracy") is None:
                continue
            rows[int(mo.group(1))] = j
    return rows

def agg(rows):
    if not rows:
        return None
    have = sorted(rows)
    out = {"seeds": have, "n": len(have)}
    numkeys = ("BLEU", "METEOR", "ROUGE_L", "CIDEr", "TER", "NIST",
               "time_min", "train_phase_min", "eval_phase_min", "method_apply_phase_min",
               "peak_mem_gb")
    for k in numkeys:
        vals = [rows[s][k] for s in have if isinstance(rows[s].get(k), (int, float))]
        if len(vals) == len(have):
            out[k] = {"mean": st.mean(vals),
                      "sd": st.stdev(vals) if len(vals) > 1 else 0.0,
                      "vals": [round(v, 4) for v in vals]}
    tp = [rows[s].get("trainable_params") for s in have]
    if all(isinstance(v, int) for v in tp):
        out["params"] = tp[0]
    for k in ("accuracy", "eval_accuracy", "f1"):
        vals = [rows[s].get(k) for s in have if isinstance(rows[s].get(k), (int, float))]
        if len(vals) == len(have):
            out[k] = {"mean": st.mean(vals), "sd": st.stdev(vals) if len(vals) > 1 else 0.0,
                      "vals": [round(v, 4) for v in vals]}
    return out

D = {}

# ================= 1) GPT-2 WebNLG, unified decoding b1/nr0 =================
# After re-scoring the three-point Fisher/Vanilla LR grid under b1/nr0, the best Fisher rate is
# 3e-2 (29.997±0.148 vs. 26.744 at 1e-2), so the main-table Fisher row uses the 3e-2 eval-only re-scored run;
# the 1e-2 protocol point is kept as "Fisher-lr1e-2" (budget sweep, probe, GES, and c_attn ablations all use that shared rate).
# The best Vanilla rate is still 1e-2 (96K approximate budget); unchanged.
W = {
  "LoRA":  ["LORA_R1_98K_LR5E4_*__matched98k_lora_r1_lr5e4_s*",
            "LORA_R1_98K_LR5E4_*__completion0826_lora_r1_lr5e4_s*"],
  "Fisher": ["FISHER98K_B64_*__C001_B1NR0_EVAL_fisher_lr3e-2_s*"],
  "Fisher-lr1e-2": ["FISHER98K_B64_*__matched98k_fisher98k_s*"],
  "Fisher-c_attn": ["FISHER_CATTN_98K_*__matched98k_fisher_cattn98k_s*"],
  "Vanilla": ["VANILLA96K_B64_*__evalfix_main_van96k_s*"],
  "WaveFT": ["*__webnlg_b1nr0_eval0904_waveft_lr1e-2_s*"],
  "LoCA":   ["*__webnlg_b1nr0_eval0904_loca_lr1e-2_s*"],
  "DoRA":   ["*__webnlg_b1nr0_eval0904_dora_lr5e-4_s*"],
}
D["webnlg_gpt2_b1nr0"] = {k: agg(grab(v)) for k, v in W.items()}
# Split-phase timing on WebNLG: the historical main-matrix runs predate split timing, and the DoRA/WaveFT/LoCA/Fisher entries are
# eval-only re-scores (train_phase=0). WT98K_SPLIT retrains all six methods in one batch under the main-table protocol (b1/nr0, same seeds, same configs);
# the per-seed BLEU of its 18 runs matches the entries above to 4 decimals. Fisher is retrained at the 1e-2 protocol point: the training phase is
# independent of the learning rate (same batch: 3e-3 vs. 3e-2, 78.66 vs. 78.70 min on average). The train_phase_min of all main entries
# is taken from this batch, replacing the 0 values of eval-only runs and the LR-grid batch values (that batch: Fisher/Vanilla 78.70/79.91 min,
# 5-6% below this batch's 83.80/83.89, a host-load difference between batches).
TIMING = {"LoRA": "lora", "DoRA": "dora", "WaveFT": "waveft", "LoCA": "loca",
          "Fisher": "fisher", "Vanilla": "vanilla"}
D["webnlg_gpt2_timing"] = {k: agg(grab([f"*__WT98K_SPLIT_{t}_s*"])) for k, t in TIMING.items()}
for k in TIMING:
    _t = D["webnlg_gpt2_timing"].get(k)
    if _t and D["webnlg_gpt2_b1nr0"].get(k):
        D["webnlg_gpt2_b1nr0"][k]["train_phase_min"] = _t["train_phase_min"]
if D["webnlg_gpt2_timing"].get("Fisher") and D["webnlg_gpt2_b1nr0"].get("Fisher-lr1e-2"):
    D["webnlg_gpt2_b1nr0"]["Fisher-lr1e-2"]["train_phase_min"] = D["webnlg_gpt2_timing"]["Fisher"]["train_phase_min"]
D["webnlg_dora_grid_b1nr0"] = {lr: agg(grab([f"*__webnlg_b1nr0_eval0904_dora_lr{lr}_s*"]))
                                for lr in ("1e-4", "2e-4", "5e-4")}
# LR grid (re-scored under b1/nr0); the 1e-2 column is the main-table protocol point (Vanilla at the 96K approximate budget)
D["webnlg_fourier_lr_grid_b1nr0"] = {
  "Fisher": {"3e-3": agg(grab(["*__C001_B1NR0_EVAL_fisher_lr3e-3_s*"])),
             "1e-2": D["webnlg_gpt2_b1nr0"]["Fisher-lr1e-2"],
             "3e-2": agg(grab(["*__C001_B1NR0_EVAL_fisher_lr3e-2_s*"]))},
  "Vanilla": {"3e-3": agg(grab(["*__C001_B1NR0_EVAL_vanilla_lr3e-3_s*"])),
              "1e-2": D["webnlg_gpt2_b1nr0"]["Vanilla"],
              "3e-2": agg(grab(["*__C001_B1NR0_EVAL_vanilla_lr3e-2_s*"]))},
}

# ================= 2) GPT-2 E2E, unified b5/nr2 =================
E = {
  "WaveFT": ["E2E_WAVEFT_98K_*__e2e98k_*waveft_lr5e-3_s*"],
  "LoRA":   ["E2E_LORA_R1_98K_*__e2e98k_*lora_r1_lr2e-4_s*"],
  "LoCA":   ["E2E_LOCA_98K_*__e2e98k_*loca_lr1e-2_s*"],
  "Fisher": ["E2E_FISH98K_*__e2e98k_*fisher98k_s*"],
  "Vanilla":["E2E_VAN98K_*__e2e98k_*vanilla98k_s*"],
  "DoRA":   ["E2E_DORA_R1_98K_*__gpt2_dora98k_0904_e2e_dora_lr1e-4_s*"],
}
D["e2e_gpt2_b5nr2"] = {k: agg(grab(v)) for k, v in E.items()}

# ================= 3) Llama-3-8B, unified b1/nr2 =================
L = {
  "LoRA":   ["LLAMA3_LORA_R1_426K_*__llama3_lrgrid_0901_lora_r1_lr3e-4_s*",
             "LLAMA3_LORA_R1_426K_*__llama3_wave2_0902_lora_r1_lr3e-4_s*"],
  "DoRA":   ["LLAMA3_DORA_R1_426K_*__llama3_dora_0903_dora_r1_lr3e-4_s*"],
  "LoCA":   ["LLAMA3_LOCA426K_*__llama3_lrgrid_0901_loca_lr5e-3_s*",
             "LLAMA3_LOCA426K_*__llama3_wave2_0902_loca_lr5e-3_s*"],
  "WaveFT": ["LLAMA3_WAVEFT426K_*__llama3_lrgrid_0901_waveft_lr5e-3_s42",
             "LLAMA3_WAVEFT426K_*__llama3_wave2_0902_waveft_lr5e-3_s*"],
  "Fisher": ["LLAMA3_FISHER426K_*__llama3_fisheval_0905_fisher_lr1e-2_s42",
             "LLAMA3_FISHER426K_*__llama3_wave3_0905_fisher_lr1e-2_s*"],
  "Vanilla":["LLAMA3_VANILLA426K_*__llama3_fisheval_0905_vanilla_lr1e-2_s42",
             "LLAMA3_VANILLA426K_*__llama3_wave3_0905_vanilla_lr1e-2_s*"],
}
D["llama_b1nr2"] = {k: agg(grab(v)) for k, v in L.items()}

# ================= 4) GPT-2 WebNLG budget curves =================
C = {}
for name, pref in (("Fisher", "fish"), ("Vanilla", "van"), ("RandomUniform", "run")):
    C[name] = {}
    for b in (24, 48, 96, 192):
        a = agg(grab([f"*__evalfix_main_{pref}{b}k_s*"]))
        if a:
            C[name][f"{b}K"] = a
D["webnlg_gpt2_budget_curves"] = C

# ================= 5) NLU RoBERTa =================
N = {}
for task in ("sst2", "rte"):
    for method in ("full_ft", "lora", "dora", "vanilla_fourierft",
                   "heufouft_pso", "heufouft_ga_sa", "heufouft_cs"):
        rows = {}
        for d in glob.glob(os.path.join(R, f"roberta_base_{task}_{method}_seed*")):
            tag = os.path.basename(d.rstrip("/"))
            if "nlu_sentinel" not in tag:
                continue
            m = os.path.join(d, "metrics.json")
            if not os.path.isfile(m):
                continue
            mo = re.search(r"seed(\d+)_", tag)
            if mo:
                rows[int(mo.group(1))] = json.load(open(m))
        a = agg(rows)
        if a:
            N[f"{task}/{method}"] = a
D["nlu_roberta"] = N

json.dump(D, open(OUT, "w"), indent=1)
print("saved:", OUT, "\n")
for sec in ("webnlg_gpt2_b1nr0", "e2e_gpt2_b5nr2", "llama_b1nr2"):
    print(f"[{sec}]")
    for k, v in D[sec].items():
        if v:
            b = v["BLEU"]
            tr = v.get("train_phase_min", {}).get("mean", 0)
            print(f"  {k:14s} n={v['n']} BLEU={b['mean']:7.3f}±{b['sd']:.3f}  train={tr:6.0f}min  params={v.get('params',0):>9,d}")
        else:
            print(f"  {k:14s} MISSING")
print("[budget curves]", {m: list(v.keys()) for m, v in D["webnlg_gpt2_budget_curves"].items()})
print("[nlu]", len(D["nlu_roberta"]), "entries")
