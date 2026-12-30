#!/usr/bin/env python3
# ============================================================================
# File: scripts/figs/_helpers.py
# Purpose: shared utilities for the paper figures (color scheme / fonts / subplot helpers / data loading)
# used by fig2_*.py / fig3_*.py / ... / fig8_*.py.
#
# Design principles:
# - colors are grouped by method family (LoRA family blue / Fourier family orange / Full-FT gray)
# - academic fonts (serif: Times-like, sans: DejaVu Sans)
# - all figures are written as PDF (vector); PNG fallback at dpi=300
# ============================================================================
"""Shared figure style and utilities (reusable module for the paper figures)."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"
AGGREGATED_CSV = RESULTS / "_v3_full" / "aggregated" / "main_results.csv"
PAPER_FIGS = ROOT / "paper" / "figs"
PAPER_TABLES = ROOT / "paper" / "tables"

# ---------------------------------------------------------------------------
# Section: colors and style
# ---------------------------------------------------------------------------

# Method-family grouping (the method taxonomy of the paper)
FAMILY_LORA = ["lora", "dora", "adalora", "vera"]
FAMILY_FOURIER = [
    "vanilla_fourierft", "random_uniform", "gaussian_bandpass",
    "heufouft_pso", "heufouft_ga_sa", "heufouft_cs",
    "foura", "loca",
]
FAMILY_FULL_FT = ["full_ft"]

# Color scheme (soft academic colors, color-blind friendly)
COLORS = {
    # LoRA family (blues, light to dark)
    "lora":        "#1f77b4",  # standard blue
    "dora":        "#4a90c2",  # light blue
    "adalora":     "#2c5e8a",  # dark blue
    "vera":        "#5b9bd5",  # sky blue
    # Fourier family (orange/red tones)
    "vanilla_fourierft": "#ff9f40",  # light orange
    "random_uniform":    "#a0a0a0",  # gray (baseline control)
    "gaussian_bandpass": "#cccccc",  # light gray (degenerate baseline)
    "heufouft_pso":   "#d62728",  # red
    "heufouft_ga_sa": "#e74c3c",  # red-orange
    "heufouft_cs":    "#c0392b",  # dark red
    "foura":          "#2ca02c",  # green (a strong frequency-domain PEFT baseline, with its own color)
    "loca":           "#17becf",  # cyan
    # Full-FT
    "full_ft":     "#666666",  # gray
}

# Shape markers (by family)
MARKERS = {
    "lora": "o", "dora": "s", "adalora": "^", "vera": "D",
    "vanilla_fourierft": "v", "random_uniform": "x", "gaussian_bandpass": "+",
    "heufouft_pso": "*", "heufouft_ga_sa": "P", "heufouft_cs": "X",
    "foura": "h", "loca": "p",
    "full_ft": "8",
}


def get_family(method: str) -> str:
    """Return the family of a method (lora / fourier / full_ft / unknown)."""
    if method in FAMILY_LORA:
        return "lora"
    if method in FAMILY_FOURIER:
        return "fourier"
    if method in FAMILY_FULL_FT:
        return "full_ft"
    return "unknown"


def family_color(family: str) -> str:
    """Family-level color (for background fills, etc.)."""
    return {"lora": "#cce0f4", "fourier": "#ffe0c0", "full_ft": "#e0e0e0"}.get(family, "#f0f0f0")


# ---------------------------------------------------------------------------
# Section: global matplotlib settings
# ---------------------------------------------------------------------------

def setup_matplotlib(font_size: int = 10):
    """Unified matplotlib rc settings. Call at the entry of every figure script."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",     # cross-platform sans-serif (no fallback Times font available)
        "font.size": font_size,
        "axes.titlesize": font_size + 1,
        "axes.labelsize": font_size,
        "xtick.labelsize": font_size - 1,
        "ytick.labelsize": font_size - 1,
        "legend.fontsize": font_size - 1,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.5,
        "pdf.fonttype": 42,   # embed fonts so that LaTeX can compile the output
        "ps.fonttype": 42,
    })
    return plt


# ---------------------------------------------------------------------------
# Section: data loading
# ---------------------------------------------------------------------------

def load_aggregated(csv_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Load the standardized data from main_results.csv."""
    csv_path = csv_path or AGGREGATED_CSV
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} does not exist; run `python3 scripts/aggregate_main_results.py` first")
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # Convert numeric fields to float (None stays None)
    NUM_FIELDS = ("BLEU", "NIST", "METEOR", "ROUGE_L", "CIDEr", "TER",
                  "trainable_params", "peak_mem_gb", "time_min")
    for r in rows:
        for k in NUM_FIELDS:
            v = r.get(k)
            if v == "" or v is None:
                r[k] = None
            else:
                try:
                    r[k] = float(v)
                except ValueError:
                    r[k] = None
    return rows


def filter_rows(rows, *, task=None, method=None, config_label=None,
                search_kind=None) -> List[Dict[str, Any]]:
    """Filter rows along several dimensions; a dimension with None is not filtered."""
    out = []
    for r in rows:
        if task is not None and r.get("task") != task: continue
        if method is not None and r.get("method") != method: continue
        if config_label is not None and r.get("config_label") != config_label: continue
        if search_kind is not None and r.get("search_kind") != search_kind: continue
        out.append(r)
    return out


# ---------------------------------------------------------------------------
# Section: output utilities
# ---------------------------------------------------------------------------

def save_fig(fig, name: str, formats=("pdf", "png")):
    """Save a figure to paper/figs/<name>.<ext> in several formats."""
    PAPER_FIGS.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        path = PAPER_FIGS / f"{name}.{ext}"
        fig.savefig(path)
        print(f"[fig] saved: {path}")
    return PAPER_FIGS / f"{name}.{formats[0]}"


def write_latex_table(content: str, name: str):
    """Write a LaTeX table to paper/tables/<name>.tex."""
    PAPER_TABLES.mkdir(parents=True, exist_ok=True)
    path = PAPER_TABLES / f"{name}.tex"
    path.write_text(content, encoding="utf-8")
    print(f"[table] saved: {path}")
    return path


# ---------------------------------------------------------------------------
# Section: number formatting (for LaTeX)
# ---------------------------------------------------------------------------

def fmt_num(v, digits=2, na="--") -> str:
    """Format a number: None / NaN -> '--', otherwise keep `digits` decimals."""
    import math
    if v is None: return na
    try:
        if isinstance(v, float) and math.isnan(v):
            return na
        return f"{v:.{digits}f}"
    except (TypeError, ValueError):
        return na


def fmt_params(p) -> str:
    """Format a parameter count: 48000 -> '48K', 192000 -> '192K', 75890688 -> '75.9M'."""
    if p is None: return "--"
    p = float(p)
    if p >= 1e6: return f"{p/1e6:.1f}M"
    if p >= 1e3: return f"{p/1e3:.0f}K"
    return f"{p:.0f}"


def bold_max(values: List[Optional[float]], digits=2) -> List[str]:
    """Bold the largest value in a row of numbers (LaTeX). None stays '--'."""
    valid = [v for v in values if v is not None]
    if not valid:
        return [fmt_num(v, digits) for v in values]
    mx = max(valid)
    out = []
    for v in values:
        s = fmt_num(v, digits)
        if v is not None and abs(v - mx) < 1e-9:
            s = r"\textbf{" + s + "}"
        out.append(s)
    return out
