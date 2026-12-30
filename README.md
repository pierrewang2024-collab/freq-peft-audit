# freq-peft-audit

Code, configurations, and run archives for the paper

> **When Does Frequency-Domain Fine-Tuning Actually Work? A Parameter- and Protocol-Fair Audit**
> Ruiheng Wang, Yubo Hou, Tao Wan, Zengchang Qin. Findings of COLING 2027.

The paper audits five frequency-domain adapters (Vanilla FourierFT, Fisher top-$K$ FourierFT,
HeuFouFT, LoCA, WaveFT) against low-rank adapters (LoRA, DoRA, VeRA) on GPT-2-Medium,
Llama-3-8B, and RoBERTa-base, isolating one evaluation variable at a time: parameter
accounting, decoding, target-projection coverage, learning-rate search, and serving form.

## Repository layout

```
code/                         Training, evaluation, and adapter implementations
  fourier_ft/                 FourierFT layer (derived from Hugging Face PEFT, Apache-2.0)
  baselines/                  LoRA, DoRA, VeRA, Vanilla FourierFT, LoCA, WaveFT, HeuFouFT adapters
  heuristics/                 Fisher heatmap, GA-SA / PSO / CS search, Gaussian evolution search
  analysis/                   Fisher probe-window ablation, probe-index export
experiments/
  run.py                      Unified entry point: python experiments/run.py --config <yaml> --seed 42
  configs/                    YAML configs (generation, classification, matched controls)
scripts/
  controlled_experiments/     Launchers for the matched-coverage / budget-matched controls
  launch_*.sh, eval_*.sh      Launchers of the main-table runs and re-scoring runs
  figs/                       Figure scripts; setup/env helpers; prefetch scripts
analysis/                     Table/figure generation and statistical tests (numpy/matplotlib only)
results/                      Per-run metrics.json and config_snapshot.json (656 runs)
  rebuttal_runs.csv           Flat archive of the controlled experiments (one row per run)
  probe_indices/              Selected frequency indices of the probed layers (for the heatmap figure)
docs/                         Figure used in this README
```

## Setup

```bash
conda create -n freq-peft-audit python=3.11 -y && conda activate freq-peft-audit
pip install -r requirements.txt          # peft==0.13.2 is the environment of all runs except WaveFT
python scripts/prefetch_models_and_datasets.py --models all --datasets all
python scripts/prefetch_nltk.py          # METEOR resources (offline machines: copy .nltk_data over)
bash scripts/setup_waveft_env.sh         # optional: isolated venv with peft==0.18.1 for WaveFT
export WAVEFT_PYTHON=<that venv>/bin/python
```

Model paths in the YAML files are relative (`local_models/<name>`); download the checkpoints
with the prefetch script or edit `model.name`. Llama-3-8B is gated and needs `HF_TOKEN`.
All experiments were run in FP32 on single Ascend 910B2C accelerators; the code selects
NPU / CUDA / CPU automatically through `code/utils_device.py`.

## Reproducing a run

```bash
# main-table run (one seed)
python experiments/run.py --config experiments/configs/gpt2_medium_webnlg_lora.yaml --seed 42

# matched-coverage control on WebNLG (all methods adapt the same 24 c_attn matrices)
bash scripts/controlled_experiments/run_rebuttal.sh webnlg-grid
python scripts/controlled_experiments/collect_rebuttal.py

# evaluation-only re-score of a saved adapter under another decoding setting
python experiments/run.py --config <yaml> --eval_only --load_adapter_path results/<run>/final_adapter.pt \
    --num_beams 1 --no_repeat_ngram_size 0
```

Every run writes `metrics.json`, `config_snapshot.json`, and (with `--save_adapter`)
`final_adapter.pt` to `results/<run_id>/`. `scripts/controlled_experiments/verify_archive.py`
re-checks the protocol of the archived runs.

## Regenerating tables and figures

```bash
python analysis/aggregate_results.py      # results/ -> analysis/all_results.json
python analysis/stat_tests.py             # Welch's t-tests with Holm correction
python analysis/make_tables.py            # -> LaTeX tables
python analysis/make_figures.py           # -> main figures (requires the spectral analysis output)
python analysis/spectral_energy_analysis.py   # effective rank / spectral entropy of trained adapters
```

The figure scripts read `analysis/all_results.json` and `analysis/spectral_energy.json`;
the numbers hard-coded in `analysis/make_tables.py` are annotated with their source.

![Training time versus BLEU](docs/pareto_training_time_vs_bleu.pdf)

## Notes and limitations

- The HeuFouFT searchers (GA-SA, PSO, CS) and the Gaussian evolution search are faithful
  re-implementations of the algorithms described in the HeuFouFT paper; numbers may differ
  slightly from the original implementation.
- `code/baselines/loca.py` is a self-contained, line-by-line re-implementation of the official
  LoCA layer (TL-UESTC/LoCA) so that it runs on production PEFT; see the original repository
  for its license.
- WaveFT uses the official PEFT 0.18.1 implementation; LoRA, DoRA, and VeRA use PEFT 0.13.2.
- Datasets are not redistributed: WebNLG, E2E, and GLUE (SST-2, RTE) are downloaded from the
  Hugging Face Hub under their respective licenses.

## License

Apache License 2.0 (see `LICENSE`). The `code/fourier_ft` package is derived from the
FourierFT implementation of Hugging Face PEFT, which is also Apache-2.0.
