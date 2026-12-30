# ============================================================================
# File: scripts/prefetch_nltk.py
# Purpose: download the NLTK resources into the in-project .nltk_data/ once, so that METEOR can be computed in offline runs
# Usage:
# # Only the first run needs internet access:
#     python3 scripts/prefetch_nltk.py
# # Afterwards every run.py loads them offline from .nltk_data
# Note:
# - METEOR only needs wordnet + omw-1.4
# - eval_runner.py already tokenizes with .split(), so punkt is not needed
# - if the training machine has no internet access, run this script on a machine that does and copy the whole .nltk_data directory
# to the project root on the training machine
# Version: v1.0
# Last updated: 2026-06-06
# ============================================================================
"""Prefetch the NLTK resources into the in-project .nltk_data/ once."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NLTK_DIR = ROOT / ".nltk_data"
NLTK_DIR.mkdir(parents=True, exist_ok=True)

# Required for METEOR plus a few optional ones (to be safe)
RESOURCES = [
    "wordnet",      # required for METEOR
    "omw-1.4",      # required for METEOR (multilingual wordnet)
    # "punkt",      # not needed here (.split() is used); uncomment to use nltk.word_tokenize
]

def main():
    try:
        import nltk
    except ImportError:
        print("[prefetch_nltk] ERROR: nltk is not installed; run pip install nltk first")
        sys.exit(1)

    print(f"[prefetch_nltk] target directory: {NLTK_DIR}")
    nltk.data.path.insert(0, str(NLTK_DIR))
    failed = []
    for r in RESOURCES:
        # Skip if it already exists
        try:
            search_key = "corpora/" + r if r in ("wordnet", "omw-1.4") else "tokenizers/" + r
            nltk.data.find(search_key)
            print(f"  [skip]  {r}  (already in {NLTK_DIR})")
            continue
        except LookupError:
            pass
        # Download
        print(f"  [download] {r} ...")
        ok = nltk.download(r, download_dir=str(NLTK_DIR), quiet=False)
        if not ok:
            failed.append(r)
            continue
        # Force the unzip (some nltk versions do not unpack the zip after downloading)
        sub = "corpora" if r in ("wordnet", "omw-1.4") else "tokenizers"
        zip_path = NLTK_DIR / sub / f"{r}.zip"
        ext_dir = NLTK_DIR / sub / r
        if zip_path.exists() and not ext_dir.exists():
            import zipfile
            print(f"  [unzip]    {zip_path.name} -> {sub}/")
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(NLTK_DIR / sub)
    if failed:
        print(f"[prefetch_nltk] FAILED: {failed}")
        sys.exit(2)
    print(f"[prefetch_nltk] DONE. Verification:")
    for r in RESOURCES:
        try:
            search_key = "corpora/" + r if r in ("wordnet", "omw-1.4") else "tokenizers/" + r
            p = nltk.data.find(search_key)
            print(f"  ✅ {r}  ->  {p}")
        except LookupError:
            print(f"  ❌ {r}")

if __name__ == "__main__":
    main()
