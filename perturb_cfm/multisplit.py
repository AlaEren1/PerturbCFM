"""Repeat the benchmark over several random OOD splits and report the spread (plan: "one split, one seed" was the open limit).

``run_multisplit`` rebuilds the data module for every seed in ``seeds`` with ``data.split.seed = seed`` (only the split
changes: the experiment seed, which drives the graph SVD and the evaluation subsamples, stays fixed), runs one
``PerturbationBenchmarkSuite`` per split, keeps the per-subgroup means and frees the data before the next split (the Norman
matrix is 2.9 GB on a 7.8 GB machine). Results are collected in long format and aggregated by ``MultiSplitReport``.

How to read the spread (be honest about it)
-------------------------------------------
* The SD across splits mixes two things: WHICH perturbations ended up in each subgroup (a different 16 held-out genes per
  split) and, for a trained model, training noise. It is descriptive, not a confidence interval: test sets of different
  splits overlap, so the splits are not independent draws.
* A subgroup can be small in one split (``combo_seen0`` is ~5 perturbations): read ``n_per_split`` next to every mean.
* Paired differences (``paired``) cancel most of the split-to-split variation, because both predictors are scored on the
  same perturbations of the same split. Use them, not the overlap of two "mean +/- SD" cells, to compare predictors.
* A trained checkpoint is tied to ONE split by the data fingerprint (train.py refuses a mismatch). Multi-split for the model
  therefore means one training run per split; pass ``predictors_factory`` to plug that in. Without it, only baselines run.
"""

from __future__ import annotations

import copy
import gc
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .baselines import AdditiveGeneBaseline, BasePerturbationBaseline, ControlMeanBaseline, GraphRidgeBaseline, Predictor, TrainMeanBaseline
from .dataset import PerturbSeqDataModule
from .metrics import BenchmarkReport, EvalConfig, PerturbationBenchmarkSuite, metric_direction
from .utils import ExperimentConfig

__all__ = ["default_baselines", "MultiSplitReport", "run_multisplit"]

logger = logging.getLogger(__name__)

_DEFAULT_METRICS = ("pearson_all", "lfc_spearman", "pds", "deg_auprc", "gain_add", "beats_add", "sinkhorn_skill")


def default_baselines(dm: PerturbSeqDataModule, pca_dims: Sequence[int] = (10,)) -> List[BasePerturbationBaseline]:
    """ControlMean, TrainMean, Additive, GraphRidge and one GraphRidge+PCA<k> per entry of ``pca_dims`` (the set used on Norman)."""
    out: List[BasePerturbationBaseline] = [
        ControlMeanBaseline(),
        TrainMeanBaseline(),
        AdditiveGeneBaseline(),
        GraphRidgeBaseline.from_graph(dm.graph, dm.n_contexts),
    ]
    out += [GraphRidgeBaseline.from_graph(dm.graph, dm.n_contexts, pca_dim=k) for k in pca_dims if k > 0]
    return out


@dataclass
class MultiSplitReport:
    """Per-split, per-subgroup means of every metric for every predictor (long format) plus aggregation helpers."""

    long: pd.DataFrame  # split_seed, predictor, subgroup, metric, value, n_defined, n_perturbations
    seeds: List[int]
    split: str
    meta: Dict[str, Any] = field(default_factory=dict)

    # ---- bookkeeping ---------------------------------------------------------------------------
    @property
    def predictors(self) -> List[str]:
        return list(dict.fromkeys(self.long["predictor"]))

    def n_per_split(self) -> pd.DataFrame:
        """Perturbations per subgroup in every split (rows = split seed); 0 where a split has no perturbation of that subgroup."""
        df = self.long.drop_duplicates(["split_seed", "subgroup"])
        return df.pivot(index="split_seed", columns="subgroup", values="n_perturbations").fillna(0).astype(int)

    def _cell(self, metric: str) -> pd.DataFrame:
        return self.long[self.long["metric"] == metric]

    # ---- aggregation ----------------------------------------------------------------------------
    def aggregate(self, metric: str) -> Dict[str, pd.DataFrame]:
        """``mean`` / ``sd`` / ``n_splits`` over splits; rows = predictors, columns = subgroups (+ 'all')."""
        df = self._cell(metric)
        if df.empty:
            raise KeyError(f"metric '{metric}' not in the report")
        g = df.groupby(["predictor", "subgroup"])["value"]
        mean, sd, n = g.mean().unstack(), g.std(ddof=1).unstack(), g.count().unstack()
        order = [p for p in self.predictors if p in mean.index]
        return {"mean": mean.loc[order], "sd": sd.loc[order], "n_splits": n.loc[order]}

    def table(self, metric: str, decimals: int = 3) -> pd.DataFrame:
        """Strings ``mean +/- sd`` across splits (``mean`` only when a single split defines the cell)."""
        agg = self.aggregate(metric)
        out = agg["mean"].copy().astype(object)
        for p in out.index:
            for c in out.columns:
                m, s, k = agg["mean"].loc[p, c], agg["sd"].loc[p, c], agg["n_splits"].loc[p, c]
                if not np.isfinite(m):
                    out.loc[p, c] = "—"
                    continue
                txt = f"{m:.{decimals}f}" + (f" ± {s:.{decimals}f}" if np.isfinite(s) else "")
                out.loc[p, c] = txt + (f" (k={int(k)})" if k < len(self.seeds) else "")
        return out

    def paired(self, a: str, b: str, metric: str, subgroup: str = "all") -> Dict[str, float]:
        """Per-split difference ``a - b`` of the subgroup mean, oriented so positive = ``a`` better.

        Returns the mean, SD (ddof=1) and the number of splits in which ``a`` was better. Descriptive, see the module docstring.
        """
        df = self._cell(metric)
        df = df[df["subgroup"] == subgroup].pivot(index="split_seed", columns="predictor", values="value")
        if a not in df or b not in df:
            raise KeyError(f"predictor '{a if a not in df else b}' not in the report")
        diff = (df[a] - df[b]).dropna()
        diff = diff if metric_direction(metric) == "max" else -diff
        return {
            "n_splits": int(diff.size),
            "mean_diff": float(diff.mean()) if diff.size else float("nan"),
            "sd_diff": float(diff.std(ddof=1)) if diff.size > 1 else float("nan"),
            "n_splits_a_better": int((diff > 0).sum()),
        }

    def format(self, metrics: Sequence[str] = _DEFAULT_METRICS) -> str:
        lines = [
            f"Multi-split benchmark: split={self.split}, split seeds={self.seeds} (only data.split.seed varies; experiment seed {self.meta.get('experiment_seed')} fixed)",
            "Cells = mean ± SD over splits of the per-split subgroup mean (k = splits where the cell is defined). The SD is descriptive, not a CI: test sets overlap.",
            f"Tier 3 cells per side: {self.meta.get('tier3_max_cells')}",
            "\nperturbations per subgroup in each split:",
            self.n_per_split().to_string(),
        ]
        for m in metrics:
            if (self.long["metric"] == m).any():
                lines.append(f"\n[{m}] ({'lower' if metric_direction(m) == 'min' else 'higher'} is better)")
                lines.append(self.table(m).to_string())
        return "\n".join(lines)

    def save(self, directory: Union[str, Path]) -> Path:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        self.long.to_csv(out / "multisplit_long.csv", index=False)
        self.n_per_split().to_csv(out / "n_per_split.csv")
        for m in self.long["metric"].unique():
            agg = self.aggregate(m)
            pd.concat({k: v for k, v in agg.items()}, axis=1).to_csv(out / f"aggregate_{m}.csv")
        (out / "multisplit_meta.json").write_text(json.dumps({"seeds": self.seeds, "split": self.split, **self.meta}, indent=1, default=str), encoding="utf-8")
        (out / "multisplit_report.txt").write_text(self.format(), encoding="utf-8")
        return out


def _collect(report: BenchmarkReport, seed: int) -> List[Dict[str, Any]]:
    """Subgroup means per predictor for one split, with the number of perturbations for which the metric is defined."""
    rows: List[Dict[str, Any]] = []
    for name, res in report.results.items():
        pp = res.per_perturbation()
        cols = res.metric_columns
        mean = pp.groupby("subgroup")[cols].mean()
        count = pp.groupby("subgroup")[cols].count()
        size = pp.groupby("subgroup").size()
        mean.loc["all"], count.loc["all"], size.loc["all"] = pp[cols].mean(), pp[cols].count(), len(pp)
        for sg in mean.index:
            for m in cols:
                rows.append(
                    {"split_seed": seed, "predictor": name, "subgroup": sg, "metric": m, "value": float(mean.loc[sg, m]), "n_defined": int(count.loc[sg, m]), "n_perturbations": int(size.loc[sg])}
                )
    return rows


def run_multisplit(
    cfg: ExperimentConfig,
    seeds: Sequence[int],
    eval_cfg: Optional[EvalConfig] = None,
    *,
    split: str = "test",
    baselines_factory: Optional[Callable[[PerturbSeqDataModule], Sequence[BasePerturbationBaseline]]] = None,
    predictors_factory: Optional[Callable[[PerturbSeqDataModule, int], Mapping[str, Predictor]]] = None,
    datamodule_factory: Optional[Callable[[ExperimentConfig], PerturbSeqDataModule]] = None,
    noise_ceiling: bool = True,
    output_dir: Optional[Union[str, Path]] = None,
) -> MultiSplitReport:
    """Run the benchmark on one split per seed and aggregate. ``output_dir`` also gets each split's per-condition tables.

    ``baselines_factory(dm)`` defaults to `default_baselines`; ``predictors_factory(dm, seed)`` returns extra predictors
    (e.g. a model trained on THAT split); ``datamodule_factory(cfg)`` exists for tests.
    """
    seeds = [int(s) for s in seeds]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be a non-empty list of distinct integers")
    eval_cfg = eval_cfg or EvalConfig()
    rows: List[Dict[str, Any]] = []
    meta: Dict[str, Any] = {"experiment_seed": cfg.seed, "tier3_max_cells": eval_cfg.tier3_max_cells if eval_cfg.tier3 else None, "eval_config": eval_cfg.__dict__.copy(), "per_split": {}}
    out = Path(output_dir) if output_dir is not None else None
    for i, seed in enumerate(seeds, 1):
        logger.info("=== split %d/%d (data.split.seed = %d) ===", i, len(seeds), seed)
        c = copy.deepcopy(cfg)
        c.data.split.seed = seed
        dm = datamodule_factory(c) if datamodule_factory is not None else PerturbSeqDataModule(c.data, seed=c.seed).setup()
        baselines = list(baselines_factory(dm)) if baselines_factory is not None else default_baselines(dm)
        suite = PerturbationBenchmarkSuite(dm, eval_cfg, baselines)
        extra = dict(predictors_factory(dm, seed)) if predictors_factory is not None else None
        report = suite.run(extra, split=split, noise_ceiling=noise_ceiling)
        rows += _collect(report, seed)
        first = next(iter(report.results.values()))
        meta["per_split"][seed] = {"tau0_sq": first.meta.get("tau0_sq"), "tier1_warning": first.meta.get("tier1_warning"), "n_train_conditions": first.meta.get("n_train_conditions"), "n_conditions": first.meta.get("n_conditions")}
        if out is not None:
            report.save(out / f"split_seed{seed}")
        del suite, report, dm, baselines  # release the count matrix before the next split (7.8 GB machine)
        gc.collect()
    result = MultiSplitReport(pd.DataFrame(rows), seeds, split, meta)
    if out is not None:
        result.save(out)
    return result
