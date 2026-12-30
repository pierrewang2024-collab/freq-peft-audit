"""Parallel candidate fitness evaluator over multiple NPU cards.

The candidates of one search generation are distributed to worker processes, one per card,
shortening a single Gaussian-ES search from hours to tens of minutes.

Design notes:
- worker processes are spawned (fork is forbidden in the NPU environment);
- one worker per card: at initialization each worker takes its card from a queue and sets
  ASCEND_RT_VISIBLE_DEVICES, so that the logical card index inside that process is always npu:0;
- each worker loads the base model once at initialization and reuses it, avoiding a deepcopy per candidate;
- the train/val subsets and the candidate frequencies are all picklable CPU tensors.

Note: this module needs to be validated in a real NPU environment; before first use, run
scripts/parallel_fitness_selftest.py。
"""
from __future__ import annotations

import multiprocessing as mp
from typing import Dict, List, Optional, Sequence

import torch

_WORKER_STATE: Dict = {}


def _worker_init(card_queue, report_queue, model_path, train_subset, val_subset, scaling, lr,
                 max_steps_cap, seeds, uncertainty_penalty):
    import os

    card = card_queue.get()  # Each worker takes a unique card index
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(card)
    # Report the card index before loading the model, so that the main process can verify the binding without waiting for the slow model load.
    report_queue.put(card)
    import torch_npu  # noqa: F401  must be imported after the card visibility is set
    from transformers import AutoModelForCausalLM

    device = torch.device("npu:0")

    def model_factory():
        return AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32)

    from .ce_fitness import CEFitnessEvaluator

    _WORKER_STATE["evaluator"] = CEFitnessEvaluator(
        model_factory=model_factory,
        train_subset=train_subset,
        val_subset=val_subset,
        scaling=scaling,
        max_steps=max_steps_cap,
        lr=lr,
        device=device,
        deterministic_seed=True,
        seeds=seeds,
        uncertainty_penalty=uncertainty_penalty,
    )
    _WORKER_STATE["card"] = card


def _worker_eval(args):
    solution, max_steps, seeds = args
    evaluator = _WORKER_STATE["evaluator"]
    return evaluator.evaluate(solution, max_steps=max_steps, seeds=seeds)


class ParallelCEFitnessEvaluator:
    """Interface-compatible with CEFitnessEvaluator; additionally provides evaluate_batch for parallel evaluation."""

    def __init__(
        self,
        model_path: str,
        train_subset: List,
        val_subset: List,
        cards: Sequence[int],
        scaling: float = 0.1,
        lr: float = 2e-4,
        max_steps_cap: int = 200,
        seeds: Sequence[int] = (42,),
        uncertainty_penalty: float = 0.0,
    ):
        if not cards:
            raise ValueError("cards must not be empty")
        self.cards = [int(c) for c in cards]
        self.model_path = str(model_path)
        ctx = mp.get_context("spawn")
        card_queue = ctx.Queue()
        for card in self.cards:
            card_queue.put(card)
        report_queue = ctx.Queue()
        self._pool = ctx.Pool(
            processes=len(self.cards),
            initializer=_worker_init,
            initargs=(
                card_queue,
                report_queue,
                self.model_path,
                train_subset,
                val_subset,
                float(scaling),
                float(lr),
                int(max_steps_cap),
                tuple(int(s) for s in seeds),
                float(uncertainty_penalty),
            ),
        )
        self._card_queue = card_queue
        self._report_queue = report_queue
        self._collected_cards: Optional[List[int]] = None

    def worker_cards(self, timeout: float = 120.0) -> List[int]:
        """Collect the card index actually bound by each worker from the report queue (idempotent; may be called repeatedly).

        Pool.map must not be used for the query: map dispatches preemptively, several query tasks may be executed by the same
        worker, and duplicate card indices would be returned and mistaken for a binding failure.
        The report queue is single-use; the result is cached after the first collection and later calls return the cache directly.
        """
        if self._collected_cards is not None:
            return self._collected_cards
        import queue as _queue
        import time as _time

        cards: List[int] = []
        deadline = _time.time() + timeout
        while len(cards) < len(self.cards) and _time.time() < deadline:
            try:
                cards.append(self._report_queue.get(timeout=max(0.5, deadline - _time.time())))
            except _queue.Empty:
                break
        self._collected_cards = sorted(cards)
        return self._collected_cards

    def evaluate_batch(
        self, solutions: List, max_steps: int, seeds: Optional[Sequence[int]] = None
    ) -> List[dict]:
        if not solutions:
            return []
        args = [(s, int(max_steps), tuple(seeds) if seeds else None) for s in solutions]
        try:
            return self._pool.map(_worker_eval, args)
        except Exception as exc:
            raise RuntimeError(f"parallel fitness evaluation failed: {exc}") from exc

    def evaluate(self, solution, max_steps=None, seeds=None) -> dict:
        return self.evaluate_batch([solution], max_steps, seeds)[0]

    def close(self):
        if getattr(self, "_pool", None) is not None:
            self._pool.terminate()
            self._pool = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
