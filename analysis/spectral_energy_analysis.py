#!/usr/bin/env python3
"""
Spectral analysis script v3: spectral structure of the trained Delta W for Fisher (gradient-based selection) vs. Vanilla (random selection).

v3 fix (important): v2 inferred the FFT grid size from indices.max()+1 (checkpoints do not store the base weights,
so the fallback branch applied to every checkpoint). When the selected indices do not reach the matrix border, the inferred grid is too small and the reconstruction is not
the trained Delta W (e.g. the GPT-2 Fisher mlp.c_proj indices all lie in column 0 and were inferred as a 1024×1 grid).
v3 reconstructs at the true layer size (out_features, in_features), consistent with the runtime layer
code/fourier_ft/layer.py:get_delta_weight: Delta W = Re(ifft2(dense_spectrum))·scaling.
scaling is a constant that does not affect the effective rank or the normalized entropy, so it is omitted (dw_fro is unscaled).

Other v3 changes:
  * Exact singular values: the full spectrum from the eigenvalues of the Gram matrix (float64) instead of a top-256 randomized SVD,
    so the effective rank no longer saturates by truncation; the numerical rank is also reported.
  * Reports the support structure of the selection: number of distinct rows R and columns Q, structural rank bound 2·min(R,Q),
    and the fraction of conjugate pairs (with real coefficients, q and -q map to the same cosine atom).
  * Sampling: all 24 GPT-2 layers; every fourth Llama layer (0,4,...,28). GPT-2's attn.c_proj and
    mlp.c_proj are reported separately (v2 merged them because both are named c_proj).
  * No torch dependency: torch checkpoints are read directly with zip+pickle (numpy only), so it runs on any machine.

Run from any directory (paths are resolved from the script location; numpy only):
  python3 analysis/spectral_energy_analysis.py --smoke  # Self-test: compute only layer 0 of each model
  python3 analysis/spectral_energy_analysis.py  # Full run
Output: spectral_energy.json in the same directory (--smoke writes spectral_energy_smoke.json and does not overwrite the full result)
"""
import collections
import glob
import json
import os
import pickle
import re
import sys
import time
import zipfile

import numpy as np

SMOKE = "--smoke" in sys.argv

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))

# True layer size (out_features, in_features), consistent with the rows/columns of the FourierFT dense_spectrum.
# GPT-2-Medium: n_embd=1024, n_inner=4096 (Conv1D weights are stored as (in, out); converted to out×in inside the layer).
# Llama-3-8B: hidden=4096, intermediate=14336, num_key_value_heads=8, head_dim=128。
SHAPES = {
    "gpt2": {"attn.c_attn": (3072, 1024), "attn.c_proj": (1024, 1024),
             "mlp.c_fc": (4096, 1024), "mlp.c_proj": (1024, 4096)},
    "llama": {"q_proj": (4096, 4096), "k_proj": (1024, 4096), "v_proj": (1024, 4096),
              "o_proj": (4096, 4096), "gate_proj": (14336, 4096), "up_proj": (14336, 4096),
              "down_proj": (4096, 14336)},
}
LAYERS = {"gpt2": set(range(24)), "llama": set(range(0, 32, 4))}
if SMOKE:
    LAYERS = {"gpt2": {0}, "llama": {0}}

RUNS = {
    "gpt2": {
        "Fisher":  "results/FISHER96K_B64_*__evalfix_main_fish96k_s42/final_adapter.pt",
        "Vanilla": "results/VANILLA96K_B64_*__evalfix_main_van96k_s42/final_adapter.pt",
        "WaveFT":  "results/WAVEFT_98K_B64_*__lrgrid_loca_waveft_0830_waveft_match98k_lr1e-2/final_adapter.pt",
    },
    "llama": {
        "Fisher":  "results/LLAMA3_FISHER426K_*__llama3_lrgrid_0901_fisher_lr1e-2_s42/final_adapter.pt",
        "Vanilla": "results/LLAMA3_VANILLA426K_*__llama3_lrgrid_0901_vanilla_lr1e-2_s42/final_adapter.pt",
        "WaveFT":  "results/LLAMA3_WAVEFT426K_*__llama3_lrgrid_0901_waveft_lr5e-3_s42/final_adapter.pt",
    },
}


# ---------------------------------------------------------------- checkpoint reader (no torch)
_DT = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
       "LongStorage": np.int64, "IntStorage": np.int32, "ShortStorage": np.int16,
       "CharStorage": np.int8, "ByteStorage": np.uint8, "BoolStorage": np.bool_,
       "BFloat16Storage": "bf16"}


class _Storage:
    def __init__(self, name):
        self.name = name


def _rebuild(storage, offset, size, stride, *rest):
    if len(size) == 0:
        return storage[offset].copy()
    it = storage.itemsize
    return np.array(np.lib.stride_tricks.as_strided(
        storage[offset:], shape=tuple(size), strides=tuple(s * it for s in stride)))


class _Unpickler(pickle.Unpickler):
    def __init__(self, f, zf, prefix):
        super().__init__(f)
        self.zf, self.prefix, self.cache = zf, prefix, {}

    def find_class(self, module, name):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild
        if module == "torch._utils" and name == "_rebuild_parameter":
            return lambda data, *a: data
        if module == "torch" and name.endswith("Storage"):
            return _Storage(name)
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "torch":
            return name
        return super().find_class(module, name)

    def persistent_load(self, pid):
        _, stype, key, _loc, _n = pid
        if key not in self.cache:
            raw = self.zf.read(f"{self.prefix}/data/{key}")
            dt = _DT[stype.name]
            self.cache[key] = ((np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
                               if dt == "bf16" else np.frombuffer(raw, dt))
        return self.cache[key]


def load_ckpt(path):
    zf = zipfile.ZipFile(path)
    pkl = next(n for n in zf.namelist() if n.endswith("/data.pkl"))
    with zf.open(pkl) as f:
        return _Unpickler(f, zf, pkl[: -len("/data.pkl")]).load()


# ---------------------------------------------------------------- metrics
def norm_entropy(x):
    p = np.abs(np.asarray(x)).astype(np.float64).ravel()  # Take the modulus before converting to real, so complex input keeps its imaginary part
    p = p / (p.sum() + 1e-300)
    p = p[p > 1e-10]
    return float(-np.sum(p * np.log(p)) / np.log(len(p))) if len(p) > 1 else 0.0


def singular_values(w):
    """Full singular-value spectrum: square roots of the eigenvalues of the smaller Gram matrix, float64."""
    w = np.ascontiguousarray(w, dtype=np.float64)  # A non-contiguous .real view makes matmul fall back from the BLAS fast path
    g = w @ w.T if w.shape[0] <= w.shape[1] else w.T @ w
    ev = np.linalg.eigvalsh(g)
    return np.sqrt(np.clip(ev[::-1], 0.0, None))


def eff_rank(s, rel_tol=1e-6):
    s = s[s > rel_tol * s[0]] if s[0] > 0 else s[:0]
    if len(s) == 0:
        return 0.0, 0
    p = s / s.sum()
    return float(np.exp(-np.sum(p * np.log(p)))), int(len(s))


def module_type(scale, mod):
    for key in SHAPES[scale]:
        if mod.endswith(key):
            return key
    raise KeyError(mod)


def layer_id(mod):
    m = re.search(r"\.(\d+)\.", mod)
    return int(m.group(1)) if m else -1


def analyze_fourierft(scale, path):
    raw = load_ckpt(path)
    st, idx_map = raw["adapter_state_dict"], raw["indices_by_module"]
    rows = []
    for k, sp in st.items():
        if "fourierft_spectrum" not in k:
            continue
        mod = k.split(".fourierft_spectrum")[0]
        if layer_id(mod) not in LAYERS[scale]:
            continue
        t0 = time.time()
        t = module_type(scale, mod)
        out_f, in_f = SHAPES[scale][t]
        ind = np.asarray(next(iter(idx_map[mod].values())), dtype=np.int64)
        assert ind[0].max() < out_f and ind[1].max() < in_f, f"indices out of range {mod}"
        sp = np.asarray(sp, dtype=np.float64).ravel()
        dense = np.zeros((out_f, in_f), dtype=np.complex128)
        dense[ind[0], ind[1]] = sp
        dw = np.ascontiguousarray(np.fft.ifft2(dense).real)
        del dense
        s = singular_values(dw)
        er, nrank = eff_rank(s)
        uniq = set(zip(ind[0].tolist(), ind[1].tolist()))
        conj = sum(((-u) % out_f, (-v) % in_f) in uniq and ((-u) % out_f, (-v) % in_f) != (u, v)
                   for u, v in uniq)
        R, Q = len(set(ind[0].tolist())), len(set(ind[1].tolist()))
        rows.append({
            "module": mod, "type": t, "layer": layer_id(mod), "out": out_f, "in": in_f,
            "n_freq": int(sp.size), "distinct_rows": R, "distinct_cols": Q,
            "structural_rank_bound": int(min(2 * min(R, Q), min(out_f, in_f))),
            "conjugate_paired_frac": conj / max(len(uniq), 1),
            "effective_rank": er, "numerical_rank": nrank,
            "effective_rank_top256": eff_rank(s[:256])[0],
            "spec_entropy_2d": norm_entropy(np.fft.fft2(dw)),
            "dw_fro_unscaled": float(np.linalg.norm(dw)),
        })
        print(f"  [{scale}] {t:12s} L{layer_id(mod):02d} eff_rank={er:8.2f} num_rank={nrank:5d} "
              f"R={R:5d} Q={Q:5d} conj={rows[-1]['conjugate_paired_frac']:.3f} "
              f"({time.time() - t0:.1f}s)", flush=True)
    return rows


def analyze_waveft_stats(path):
    raw = load_ckpt(path)
    st = raw.get("adapter_state_dict", raw)
    specs = [np.asarray(v, dtype=np.float64).ravel() for k, v in st.items()
             if "spectrum" in k and np.ndim(v) >= 1]
    if not specs:
        return None
    allsp = np.concatenate(specs)
    return {"n_modules": len(specs), "n_params": int(allsp.size),
            "spectrum_l2": float(np.linalg.norm(allsp)), "spectrum_entropy": norm_entropy(allsp),
            "spectrum_absmean": float(np.abs(allsp).mean())}


AGG_FIELDS = ("effective_rank", "numerical_rank", "effective_rank_top256", "spec_entropy_2d",
              "distinct_rows", "distinct_cols", "structural_rank_bound", "conjugate_paired_frac",
              "dw_fro_unscaled")

out = {"_meta": {"version": "v3-2026-10-01", "grid": "true layer shape (out_features, in_features)",
                 "singular_values": "exact, full spectrum (float64 Gram eigenvalues)",
                 "layers": {k: sorted(v) for k, v in LAYERS.items()}, "seed": 42}}
for scale, methods in RUNS.items():
    out[scale] = {}
    for name, pat in methods.items():
        hits = sorted(glob.glob(os.path.join(ROOT, pat)))
        if not hits:
            print(f"[{scale}] {name}: MISS ({pat})")
            continue
        print(f"[{scale}] {name}: {hits[-1]}", flush=True)
        if name == "WaveFT":
            out[scale][name] = {"adapter_stats": analyze_waveft_stats(hits[-1]), "rows": []}
            continue
        rows = analyze_fourierft(scale, hits[-1])
        by_type = collections.OrderedDict()
        for r in rows:
            by_type.setdefault(r["type"], []).append(r)
        agg = {t: {"n_layers": len(rs), "n_freq": rs[0]["n_freq"], "out": rs[0]["out"], "in": rs[0]["in"],
                   **{f: float(np.mean([r[f] for r in rs])) for f in AGG_FIELDS}}
               for t, rs in by_type.items()}
        out[scale][name] = {"by_layer_type": agg, "n_modules": len(rows), "rows": rows}

dst = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "spectral_energy_smoke.json" if SMOKE else "spectral_energy.json")
json.dump(out, open(dst, "w"), indent=1)
print("\nsaved:", dst)
print("DONE")
for scale in ("gpt2", "llama"):
    for name in ("Fisher", "Vanilla"):
        for t, a in out[scale].get(name, {}).get("by_layer_type", {}).items():
            print(f"{scale:6s} {name:8s} {t:12s} effR={a['effective_rank']:8.2f} numR={a['numerical_rank']:7.1f} "
                  f"bound={a['structural_rank_bound']:7.1f} R={a['distinct_rows']:7.1f} Q={a['distinct_cols']:7.1f} "
                  f"conj={a['conjugate_paired_frac']:.3f} ent2d={a['spec_entropy_2d']:.3f}")
