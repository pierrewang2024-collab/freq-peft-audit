# ============================================================================
# File: experiments/utils.py
# Purpose: shared experiment-orchestration utilities (YAML loading/inheritance, run_id, master_table.csv)
# Upstream dependencies: optionally PyYAML
# Downstream users: experiments/run.py, scripts/inspect_run.py
# Version: v2.0
# Last updated: 2026-06-05
# Authors: HeuFouFT team
# ============================================================================
"""Experiment orchestration utilities."""
from __future__ import annotations

import csv
import datetime
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def _try_pyyaml_load(path: Path) -> Optional[Dict]:
    try:
        import yaml  # type: ignore
        return yaml.safe_load(path.read_text())
    except Exception:
        return None


def _parse_scalar(s: str):
    s = s.strip()
    if s.startswith('"') and s.endswith('"'):
        return s[1:-1]
    if s == "null": return None
    if s == "true": return True
    if s == "false": return False
    try:
        if "." in s or "e" in s or "E" in s:
            return float(s)
        return int(s)
    except ValueError:
        return s


def _parse_block(lines: List[str], i: int, indent: int):
    data_dict: Dict[str, Any] = {}
    data_list: List[Any] = []
    is_list = None
    while i < len(lines):
        raw = lines[i]
        if raw.strip() == "" or raw.lstrip().startswith("#"):
            i += 1; continue
        cur = len(raw) - len(raw.lstrip(" "))
        if cur < indent: break
        if cur > indent: i += 1; continue
        line = raw[cur:]
        if line.startswith("- "):
            is_list = True
            v = line[2:].rstrip()
            if v == "":
                sub, i = _parse_block(lines, i + 1, cur + 2); data_list.append(sub)
            else:
                data_list.append(_parse_scalar(v)); i += 1
        else:
            is_list = False
            if ":" not in line: i += 1; continue
            k, _, v = line.partition(":"); k = k.strip(); v = v.strip()
            if v == "":
                sub, i = _parse_block(lines, i + 1, cur + 2); data_dict[k] = sub
            else:
                data_dict[k] = _parse_scalar(v); i += 1
    return (data_list if is_list else data_dict), i


def _fallback_yaml_load(path: Path) -> Dict:
    return _parse_block(path.read_text().splitlines(), 0, 0)[0]


def _deep_merge(base: Dict, override: Dict) -> Dict:
    out = dict(base or {})
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_yaml_with_inherit(path, _seen=None) -> Dict:
    """Resolve `_inherit` recursively and detect circular inheritance."""
    path = Path(path).resolve()
    _seen = set() if _seen is None else set(_seen)
    if path in _seen:
        chain = " -> ".join(str(p) for p in [*_seen, path])
        raise ValueError(f"circular config inheritance detected: {chain}")
    _seen.add(path)

    cfg = _try_pyyaml_load(path) or _fallback_yaml_load(path)
    if not isinstance(cfg, dict):
        raise ValueError(f"the YAML root must be a dict: {path}")
    inherit = cfg.get("_inherit")
    if not inherit:
        return cfg
    base_cfg = load_yaml_with_inherit(path.parent / inherit, _seen)
    return _deep_merge(base_cfg, {k: v for k, v in cfg.items() if k != "_inherit"})


def generate_run_id(cfg: Dict, seed: int) -> str:
    template = cfg.get("run_id_template", "run_{seed}")
    base = template.format(seed=seed)
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    h = hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:6]
    return f"{base}__{ts}__{h}"


def make_run_dir(results_root, run_id: str) -> Path:
    p = Path(results_root) / run_id
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_config_snapshot(run_dir: Path, cfg: Dict, seeds: List[int]):
    (run_dir / "config_snapshot.json").write_text(json.dumps(cfg, indent=2, default=str))
    (run_dir / "seeds.json").write_text(json.dumps({"seeds": seeds}, indent=2))


def save_metrics(run_dir: Path, metrics: Dict):
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))


MASTER_COLS = [
    "run_id", "model", "task", "method", "seed",
    "BLEU", "NIST", "METEOR", "ROUGE_L", "CIDEr", "TER",
    "accuracy", "f1",
    "trainable_params", "peak_mem_gb", "time_min",
]


def _migrate_master_table_if_needed(fp: Path) -> None:
    """If the header of master_table.csv differs from the current MASTER_COLS (e.g. an old csv lacks the TER column),
    rewrite it once, aligned by field name. Columns are only extended and existing data is kept; new columns are filled with empty strings.
    """
    if not fp.exists():
        return
    try:
        with fp.open("r", newline="") as f:
            reader = csv.DictReader(f)
            old_cols = list(reader.fieldnames or [])
            old_rows = list(reader)
    except Exception as e:
        print(f"[master_table/migrate] read failed: {e}; skip migration")
        return
    if old_cols == MASTER_COLS:
        return
    # Back up the old file so that a failed migration does not lose data
    bak = fp.with_suffix(".csv.bak")
    try:
        bak.write_bytes(fp.read_bytes())
    except Exception as e:
        print(f"[master_table/migrate] backup failed: {e}")
    print(f"[master_table/migrate] header changed: {old_cols} -> {MASTER_COLS}; "
          f"rewriting {fp} ({len(old_rows)} rows), backup at {bak}")
    with fp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MASTER_COLS, extrasaction="ignore")
        writer.writeheader()
        for r in old_rows:
            writer.writerow({c: r.get(c, "") for c in MASTER_COLS})


def append_master_table(results_root, row: Dict):
    fp = Path(results_root) / "master_table.csv"
    # Automatic migration: reorder existing rows by field name when the column definition changes (backward compatible with old data)
    _migrate_master_table_if_needed(fp)
    new = not fp.exists()
    with fp.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MASTER_COLS, extrasaction="ignore")
        if new: writer.writeheader()
        writer.writerow({c: row.get(c, "") for c in MASTER_COLS})
