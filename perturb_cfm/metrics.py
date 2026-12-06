"""Evaluation of perturbation-effect predictors (plan section 3): three tiers, one facade, one benchmark suite.

Tier 1  ``PseudobulkNoiseScaler``      noise-scaled fold-change error (NS-RMSE) and weighted LFC correlations.
Tier 2  ``PIEEvaluator``               DEG AUPRC, top-K Jaccard, sign concordance, LFC Spearman, PDS.
Tier 3  ``OptimalTransportMetrics``    debiased Sinkhorn divergence in PCA space, gene-wise exact W1/W2, Fano error.
Facade  ``PerturbationEvaluator``      one predictor on one split -> ``EvaluationResult`` (per-condition table).
Suite   ``PerturbationBenchmarkSuite`` baselines + model + split-half noise ceiling -> ``BenchmarkReport``.

Conventions that make comparisons honest
----------------------------------------
* All shifts live in log-normalised expression: ``delta = mean(perturbed cells) - mean(same-split controls of the
  same context)``. A predictor's cells are NB-sampled counts re-normalised exactly like observed cells (see
  `PerturbCFMPredictor`), so predicted and observed means are the same estimator (no Jensen gap).
* Every number that is not a prediction (variance floor, PCA, DEG calls, Sinkhorn epsilon, subsamples, tie-breaks)
  comes from TRAIN data or from the observed condition itself, never from a predictor, and is identical for all
  predictors. Rows are therefore paired across predictors.
* Observed shifts are noisy. An oracle that knew the true expected shift would score NS-RMSE ~ 1, not 0; the
  ``*_ctrl`` columns (predict "no change") and the split-half ``noise ceiling`` are reported next to every model.
* By default the perturbed target genes are excluded from all gene-wise metrics: a knocked-down gene's own
  expression is the easiest thing to predict and dominates correlations and PDS.
* Conditions of one perturbation seen in several contexts are averaged first; summaries and bootstrap intervals
  treat PERTURBATIONS as the unit.
* ``gain_add`` (epistasis): 1 - SSE(prediction, observed) / SSE(additive, observed) over the non-target genes, for combinations
  whose EVERY target has a training singleton (``combo_seen2``); undefined (NaN) elsewhere, because with a missing single the
  additive reference is not additivity. Additive scores exactly 0; positive = closer to the data than the sum of the singles.
  Do NOT replace it by Pearson(pred - add, obs - add): both sides share the -add term, so a predictor that returns "no change"
  scores well on buffering combinations. ``gain_add_ceiling`` is the same score of an oracle that knows the true mean shift of
  the combination (error = its sampling noise only). It is an UPPER BOUND, not an attainable target: the additive reference is
  built from noisy training singletons, and no predictor trained on those same singletons can remove that noise. Where it is ~0
  or negative the combination has no measurable room beyond additivity at this cell number.
  ``gain_add`` is capped at 1 but unbounded below, so its MEAN over combinations is dominated by the few combinations where
  additivity is nearly perfect (per-combination minima of -3 to -11 on Norman, medians well above the means). Read it together
  with ``beats_add`` (1 if gain_add > 0 else 0): its mean over perturbations is the FRACTION of combinations a predictor
  predicts better than the sum of singles, a robust summary that needs no extra aggregation code.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import math
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import ot
import pandas as pd
import scipy.stats as st
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score

from .baselines import (
    AdditiveGeneBaseline,
    BasePerturbationBaseline,
    ConditionPrediction,
    ConditionSummary,
    ControlMeanBaseline,
    GraphRidgeBaseline,
    Predictor,
    PredictionRequest,
    TrainMeanBaseline,
    summarize_split,
)

__all__ = [
    "EvalConfig",
    "metric_direction",
    "PseudobulkNoiseScaler",
    "PIEEvaluator",
    "OptimalTransportMetrics",
    "EvaluationResult",
    "PerturbationEvaluator",
    "PerturbCFMPredictor",
    "BenchmarkReport",
    "PerturbationBenchmarkSuite",
]

logger = logging.getLogger(__name__)


# =========================================================================== #
# Configuration and small numerical helpers
# =========================================================================== #
@dataclass
class EvalConfig:
    """Evaluation settings (kept local to this module; they can move into the YAML schema with train.py)."""

    top_k: Tuple[int, ...] = (20, 50)  # top-DEG sets for LFC Pearson and Jaccard
    fdr: float = 0.05  # Benjamini-Hochberg level defining the ground-truth DEGs
    exclude_targets: bool = True  # drop the perturbed genes from all gene-wise metrics
    variance_floor: Optional[float] = None  # tau_0^2; None -> estimated from TRAIN conditions
    floor_quantile: float = 0.25  # quantile of the pooled train squared errors used as the floor
    tier3: bool = True
    max_cells: int = 500  # control cells per condition every predictor sees (sets the Tier 1-2 shifts; do not lower casually)
    tier3_max_cells: int = 200  # cells per side in Tier 3 only: seeded subsample, identical for every predictor (Sinkhorn is O(n^2) and its log-domain fallback is slow)
    progress_every: int = 10  # log "k/N conditions" every this many conditions (INFO); 0 = silent
    n_pca: int = 30
    pca_cells: int = 5000  # train cells used to fit the PCA
    sinkhorn_reg: float = 0.05  # epsilon relative to the mean squared distance inside the observed cloud
    top_w_genes: int = 50  # genes (top observed |z|) for the gene-wise W1 / W2
    fano_min_mean: float = 0.05
    seed: int = 0

    def __post_init__(self) -> None:
        if not 0 < self.fdr < 1 or self.max_cells < 10 or self.sinkhorn_reg <= 0 or not 0 <= self.floor_quantile < 1:
            raise ValueError("invalid EvalConfig")
        if self.tier3_max_cells < 10 or self.progress_every < 0:
            raise ValueError("invalid EvalConfig: tier3_max_cells must be >= 10 and progress_every >= 0")


def tier1_reliability_note(train: Sequence[ConditionSummary], tau0_sq: Optional[float], low_mean: float = 0.01, max_low_fraction: float = 0.5, min_tau0_sq: float = 1e-6) -> Optional[str]:
    """A warning when the variance-weighted Tier-1 metrics cannot be trusted, else ``None``.

    On a sparse gene panel (most genes barely expressed) the per-gene standard errors, and therefore the variance floor
    ``tau0^2``, collapse towards zero, so a handful of nearly-unexpressed genes receive enormous z-scores / weights. Seen on
    Norman et al. (2000 'HVGs', 72% of them with control mean log-norm expression < 0.01): ``tau0^2 = 1e-7`` and NS-skill of -1600.
    ``pearson_all``, ``lfc_spearman``, ``deg_auprc`` and ``pds`` do not use sigma_hat and stay meaningful.
    """
    if not train:
        return None
    low = float(np.mean(train[0].ctrl_mean < low_mean))
    if low > max_low_fraction or (tau0_sq is not None and tau0_sq < min_tau0_sq):
        return (
            f"{low:.0%} of the genes have control mean log-norm expression < {low_mean} and tau0^2 = {tau0_sq:.2g}: the variance-weighted metrics "
            "(ns_rmse, ns_skill, pearson_w, pearson_top*) are dominated by near-unexpressed genes and are NOT reliable on this panel. "
            "Rely on pearson_all, lfc_spearman, deg_auprc and pds, or restrict the panel to expressed genes / raise EvalConfig.variance_floor."
        )
    return None


_SINKHORN_ACCEPT = 1e-3  # relative marginal error (to 1/n) below which a Sinkhorn plan is accepted without a retry

_MIN_METRICS = ("ns_rmse", "sinkhorn", "w1_top", "w2_top", "fano_err")


def metric_direction(name: str) -> str:
    """'min' if lower is better, else 'max'. ``*_ctrl`` reference columns follow the metric they reference."""
    base = name[: -len("_ctrl")] if name.endswith("_ctrl") else name
    return "min" if base in _MIN_METRICS else "max"


def _pearson(a: np.ndarray, b: np.ndarray, w: Optional[np.ndarray] = None) -> float:
    """(Weighted) Pearson r; a constant input carries no information and gives 0 by convention."""
    if a.size < 3:
        return float("nan")
    w = np.ones_like(a, dtype=np.float64) if w is None else w.astype(np.float64)
    sw = w.sum()
    if sw <= 0:
        return float("nan")
    ma, mb = (w * a).sum() / sw, (w * b).sum() / sw
    va, vb = (w * (a - ma) ** 2).sum(), (w * (b - mb) ** 2).sum()
    if va < 1e-18 or vb < 1e-18:
        return 0.0
    return float((w * (a - ma) * (b - mb)).sum() / math.sqrt(va * vb))


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3:
        return float("nan")
    return _pearson(st.rankdata(a), st.rankdata(b))


def _topk(score: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of the k largest scores; ties broken by a seeded random key (a constant predictor must NOT get an
    index-order advantage)."""
    k = min(k, score.size)
    return np.lexsort((rng.random(score.size), -score))[:k]


# =========================================================================== #
# Tier 1: noise-scaled pseudobulk fold change
# =========================================================================== #
class PseudobulkNoiseScaler:
    """sigma_hat_{p,g} = sqrt(s_p^2 / N_p + s_0^2 / N_0 + tau_0^2) and the metrics built on it.

    ``tau_0^2`` is a variance floor that stops near-constant genes from receiving enormous z-scores. It is
    estimated from TRAIN conditions as a low quantile of the pooled per-gene squared errors (a pragmatic,
    data-driven floor; it is not Smyth/limma shrinkage of the gene variances). Pass ``variance_floor`` to fix it.

    Reading NS-RMSE: the observed shift contains noise of size sigma_hat, so a predictor that knows the true
    expected shift scores about 1. ``ns_rmse_ctrl`` is the score of "no change"; ``ns_skill = 1 - MSE/MSE_ctrl``.
    """

    def __init__(self, variance_floor: Optional[float] = None, floor_quantile: float = 0.25) -> None:
        self.variance_floor = variance_floor
        self.floor_quantile = floor_quantile
        self.tau0_sq: Optional[float] = variance_floor

    def fit(self, train: Sequence[ConditionSummary]) -> "PseudobulkNoiseScaler":
        if self.variance_floor is None:
            pooled = np.concatenate([s.squared_error() for s in train])
            pooled = pooled[pooled > 0]
            if pooled.size == 0:
                raise ValueError("no positive per-gene variances in the training conditions")
            self.tau0_sq = float(np.quantile(pooled, self.floor_quantile))
        return self

    def sigma(self, s: ConditionSummary) -> np.ndarray:
        if self.tau0_sq is None:
            raise RuntimeError("call fit() or pass variance_floor")
        return np.sqrt(s.squared_error() + self.tau0_sq)

    def score(self, s: ConditionSummary, delta_hat: np.ndarray, sigma: np.ndarray, gene_mask: np.ndarray, top_k: Sequence[int]) -> Dict[str, float]:
        delta = s.delta
        idx = np.flatnonzero(gene_mask)
        if idx.size < 3:
            return {}
        z_err = (delta_hat[idx] - delta[idx]) / sigma[idx]
        z_null = delta[idx] / sigma[idx]
        mse, mse0 = float(np.mean(z_err**2)), float(np.mean(z_null**2))
        out = {
            "ns_rmse": math.sqrt(mse),
            "ns_rmse_ctrl": math.sqrt(mse0),
            "ns_skill": 1.0 - mse / mse0 if mse0 > 0 else float("nan"),
            "pearson_all": _pearson(delta_hat[idx], delta[idx]),
            "pearson_w": _pearson(delta_hat[idx], delta[idx], 1.0 / sigma[idx] ** 2),  # inverse-variance weights
        }
        order = idx[np.argsort(-np.abs(delta[idx] / sigma[idx]), kind="stable")]
        for k in top_k:
            sel = order[:k]
            out[f"pearson_top{k}"] = _pearson(delta_hat[sel], delta[sel])
        return out


# =========================================================================== #
# Tier 2: PIE-style population metrics
# =========================================================================== #
class PIEEvaluator:
    """Ground-truth DEGs = Welch t-test from the stored moments + Benjamini-Hochberg; predicted ranking =
    |delta_hat| / sigma_hat. Constant predictions get 0 correlation and a random (seeded) top-K, so "no change"
    reports the chance level instead of an index-order artefact."""

    def __init__(self, fdr: float = 0.05, top_k: Sequence[int] = (20, 50), seed: int = 0) -> None:
        self.fdr = fdr
        self.top_k = tuple(top_k)
        self.seed = seed

    @staticmethod
    def welch_pvalues(s: ConditionSummary) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            _, p = st.ttest_ind_from_stats(
                s.mean, np.sqrt(s.var), s.n_cells, s.ctrl_mean, np.sqrt(s.ctrl_var), s.n_ctrl, equal_var=False
            )
        return np.where(np.isfinite(p), p, 1.0)  # zero variance on both sides: no evidence

    def deg_calls(self, s: ConditionSummary, gene_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(q-values, is_deg) over all genes; BH runs on the masked genes only, unmasked genes are never DEGs."""
        p = self.welch_pvalues(s)
        q = np.ones_like(p)
        idx = np.flatnonzero(gene_mask)
        q[idx] = st.false_discovery_control(np.clip(p[idx], 0.0, 1.0), method="bh")
        return q, (q < self.fdr) & gene_mask

    def score(self, s: ConditionSummary, delta_hat: np.ndarray, sigma: np.ndarray, gene_mask: np.ndarray, is_deg: np.ndarray) -> Dict[str, float]:
        idx = np.flatnonzero(gene_mask)
        delta = s.delta
        rng = np.random.default_rng([self.seed, s.context, s.pert_id])
        pred_score = np.abs(delta_hat) / sigma
        z_obs = np.abs(delta) / sigma
        n_deg = int(is_deg.sum())
        prevalence = n_deg / idx.size if idx.size else float("nan")
        out: Dict[str, float] = {
            "n_deg": float(n_deg),
            "deg_prevalence": prevalence,
            "lfc_spearman": _spearman(delta_hat[idx], delta[idx]),
        }
        nan = float("nan")
        if n_deg == 0 or n_deg == idx.size:
            out.update({"deg_auprc": nan, "deg_auprc_lift": nan, "sign_concordance": nan, **{f"jaccard_top{k}": nan for k in self.top_k}})
            return out
        ap = float(average_precision_score(is_deg[idx], pred_score[idx]))  # all-tied scores -> AP = prevalence
        deg_idx = np.flatnonzero(is_deg)
        out["deg_auprc"] = ap
        out["deg_auprc_lift"] = ap / prevalence
        out["sign_concordance"] = float(np.mean(np.sign(delta_hat[deg_idx]) == np.sign(delta[deg_idx])))  # 0 counts as wrong
        for k in self.top_k:
            truth = deg_idx[np.argsort(-z_obs[deg_idx], kind="stable")[:k]]
            kk = truth.size
            pred = idx[_topk(pred_score[idx], kk, rng)]
            inter = len(set(truth.tolist()) & set(pred.tolist()))
            out[f"jaccard_top{k}"] = inter / (2 * kk - inter)
        return out

    @staticmethod
    def pds(delta_hat: np.ndarray, delta: np.ndarray, include: np.ndarray) -> np.ndarray:
        """Perturbation Discrimination Score per row (plan 3.2).

        PDS(p) = 1 - mean_{p' != p} 1[ ||dhat_p - d_p'||_1 <= ||dhat_p - d_p||_1 ], L1 over the genes ``include[p]``.
        1 = the prediction is closer to its own truth than to every other perturbation's; a predictor with no
        perturbation-specific information (constant, or "no change") averages 0.5 over a context.

        ``include[p]`` marks the genes allowed for perturbation p (targets excluded). The two distances compared for
        a pair (p, p') use the SAME genes: those allowed for both p and p'. Masking only p's targets would leave the
        target spikes of every p' in the "other" distances but not in the "own" one, so any near-zero prediction
        would look closer to its own truth and PDS would be inflated without any real signal.
        """
        n = delta_hat.shape[0]
        out = np.full(n, np.nan)
        if n < 2:
            return out
        for i in range(n):
            pair_genes = include[i][None, :] & include  # (n, G): genes valid for both i and each p'
            own = np.abs(delta_hat[i] - delta[i])[None, :]
            d_own = (own * pair_genes).sum(axis=1)
            d_other = (np.abs(delta_hat[i][None, :] - delta) * pair_genes).sum(axis=1)
            closer = np.delete(d_other <= d_own, i)
            out[i] = 1.0 - float(closer.mean())
        return out


# =========================================================================== #
# Tier 3: distributional transport metrics
# =========================================================================== #
@dataclass
class ObservedReference:
    """Predictor-independent quantities of one observed condition (computed once, shared by all predictors)."""

    cells: np.ndarray  # (<= tier3_max_cells, G) observed log-normalised cells
    proj: np.ndarray  # PCA projection of ``cells``
    eps: float
    f_yy: float  # entropic OT cost of the observed cloud with itself
    gene_cols: np.ndarray  # genes for the gene-wise W1/W2 (top observed |z|)
    control_scores: Dict[str, float]  # the same metrics for the "no change" cloud
    sub_seed: Tuple[int, ...] = (0,)  # seeds the predicted-cloud subsample, so every predictor is cut with the same row indices


class OptimalTransportMetrics:
    """Debiased entropic Sinkhorn divergence (PCA space), exact gene-wise W1/W2 and Fano error, via POT.

    ``S_eps(x, y) = OT_eps(x, y) - 0.5 OT_eps(x, x) - 0.5 OT_eps(y, y)`` with the KL-regularised cost
    ``OT_eps = <P, M> + eps * KL(P || a (x) b)``. NOTE: ``ot.sinkhorn2`` returns only ``<P, M>`` (verified), which
    would not be debiased, so the entropic term is added here. ``eps`` is fixed per condition from the OBSERVED
    cloud (``reg`` x its mean squared pairwise distance), identical for every predictor.
    """

    def __init__(self, n_components: int = 30, reg: float = 0.05, max_cells: int = 500, top_w_genes: int = 50, fano_min_mean: float = 0.05, seed: int = 0) -> None:
        self.n_components, self.reg, self.max_cells = n_components, reg, max_cells
        self.top_w_genes, self.fano_min_mean, self.seed = top_w_genes, fano_min_mean, seed
        self._mean: Optional[np.ndarray] = None
        self._components: Optional[np.ndarray] = None

    # ---- PCA (train cells only) -----------------------------------------------------
    def fit(self, train_cells: np.ndarray) -> "OptimalTransportMetrics":
        x = np.asarray(train_cells, dtype=np.float64)
        k = min(self.n_components, min(x.shape) - 1)
        pca = PCA(n_components=k, svd_solver="randomized", random_state=self.seed).fit(x)
        self._mean, self._components = pca.mean_, pca.components_
        return self

    def project(self, x: np.ndarray) -> np.ndarray:
        if self._components is None:
            raise RuntimeError("call fit() first")
        return (np.asarray(x, dtype=np.float64) - self._mean) @ self._components.T

    # ---- Sinkhorn divergence ----------------------------------------------------------
    @staticmethod
    def entropic_cost(x: np.ndarray, y: np.ndarray, eps: float) -> float:
        """<P, M> + eps KL(P || a (x) b) for uniform marginals and squared Euclidean cost."""
        n, m = x.shape[0], y.shape[0]
        a, b = np.full(n, 1.0 / n), np.full(m, 1.0 / m)
        cost = ot.dist(x, y)
        scale = min(a[0], b[0])
        plan, err = None, np.inf
        for method in ("sinkhorn", "sinkhorn_log"):  # scaling form is ~50x faster; log-domain is the safe fallback
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cand = ot.sinkhorn(a, b, cost, eps, method=method, numItermax=2000, stopThr=1e-7)
            if not np.isfinite(cand).all():
                continue
            cand_err = max(np.abs(cand.sum(1) - a).max(), np.abs(cand.sum(0) - b).max())
            if cand_err < err:  # keep the better plan; a worse retry must never replace a good one
                plan, err = cand, cand_err
            # Stop at the tolerance this method reports as "approximate" anyway. The old 1e-4 bar sent plans with a
            # 2e-4 marginal error into a 30 s log-domain run (n=500) that ended at the SAME error (measured on Norman).
            if err <= _SINKHORN_ACCEPT * scale:
                break
        if plan is None:
            raise FloatingPointError("Sinkhorn produced non-finite values; increase `sinkhorn_reg`")
        if err > _SINKHORN_ACCEPT * scale:
            logger.warning("Sinkhorn marginal error %.2e (eps=%.3g): result is approximate", err, eps)
        with np.errstate(divide="ignore", invalid="ignore"):
            plogp = np.where(plan > 0, plan * np.log(plan), 0.0).sum()
        kl = plogp + math.log(n) + math.log(m)  # sum P log(P / (a_i b_j)) with uniform a, b
        return float((plan * cost).sum() + eps * kl)

    @staticmethod
    def self_entropic_cost(x: np.ndarray, eps: float, tol: float = 1e-8, max_iter: int = 5000) -> float:
        """OT_eps(x, x) with the SYMMETRIC iteration u <- sqrt(u * a / (K u)).

        The usual alternating Sinkhorn update can oscillate forever on a symmetric problem with identical
        marginals (it burned its iteration cap, then 8 s of log-domain fallback, on every self term). The
        averaged update converges in tens of iterations.
        """
        n = x.shape[0]
        cost = ot.dist(x, x)
        kernel = np.exp(-cost / eps)
        a = np.full(n, 1.0 / n)
        u = np.ones(n)
        for _ in range(max_iter):
            u = np.sqrt(u * a / (kernel @ u))
            if np.abs(u * (kernel @ u) - a).sum() < tol:
                break
        else:
            logger.warning("symmetric Sinkhorn did not reach tol=%.0e in %d iterations (eps=%.3g)", tol, max_iter, eps)
        plan = u[:, None] * kernel * u[None, :]
        if not np.isfinite(plan).all():
            raise FloatingPointError("symmetric Sinkhorn produced non-finite values; increase `sinkhorn_reg`")
        with np.errstate(divide="ignore", invalid="ignore"):
            plogp = np.where(plan > 0, plan * np.log(plan), 0.0).sum()
        return float((plan * cost).sum() + eps * (plogp + 2.0 * math.log(n)))

    def sinkhorn_divergence(self, x: np.ndarray, y: np.ndarray, eps: float, f_yy: Optional[float] = None) -> float:
        f_yy = self.self_entropic_cost(y, eps) if f_yy is None else f_yy
        return self.entropic_cost(x, y, eps) - 0.5 * self.self_entropic_cost(x, eps) - 0.5 * f_yy

    # ---- gene-wise distances and dispersion ---------------------------------------------
    @staticmethod
    def gene_wasserstein(pred: np.ndarray, obs: np.ndarray, cols: np.ndarray) -> Tuple[float, float]:
        """Mean exact 1-D W1 and W2 over ``cols`` (``ot.wasserstein_1d`` returns W_p^p, so W2 takes a root)."""
        w1 = ot.wasserstein_1d(pred[:, cols], obs[:, cols], p=1)
        w2 = np.sqrt(np.maximum(ot.wasserstein_1d(pred[:, cols], obs[:, cols], p=2), 0.0))
        return float(np.mean(w1)), float(np.mean(w2))

    def fano_error(self, pred: np.ndarray, obs: np.ndarray, genes: np.ndarray) -> float:
        """Mean |log((F_hat + e) / (F + e))| over expressed genes, F = var / mean of the LOG-NORMALISED values."""
        e = 1e-3
        mo, mp = obs.mean(axis=0), pred.mean(axis=0)
        fo, fp = obs.var(axis=0, ddof=1) / (mo + e), pred.var(axis=0, ddof=1) / (mp + e)
        keep = genes[mo[genes] > self.fano_min_mean]
        if keep.size == 0:
            return float("nan")
        return float(np.mean(np.abs(np.log((fp[keep] + e) / (fo[keep] + e)))))

    # ---- one condition ---------------------------------------------------------------------
    def _cloud_scores(self, cloud: np.ndarray, ref: ObservedReference, gene_mask: np.ndarray) -> Dict[str, float]:
        if cloud.shape[0] > self.max_cells:
            # Seeded by the CONDITION, not by the predictor: every predictor (same cloud length) keeps the same rows, so
            # rows stay paired. The first max_cells rows would be batch-biased, the control subsample is in file order.
            keep = np.random.default_rng(ref.sub_seed).permutation(cloud.shape[0])[: self.max_cells]
            cloud = cloud[keep]
        s = self.sinkhorn_divergence(self.project(cloud), ref.proj, ref.eps, ref.f_yy)
        w1, w2 = self.gene_wasserstein(cloud, ref.cells, ref.gene_cols)
        return {"sinkhorn": s, "w1_top": w1, "w2_top": w2, "fano_err": self.fano_error(cloud, ref.cells, np.flatnonzero(gene_mask))}

    def reference(self, obs_cells: np.ndarray, ctrl_cells: np.ndarray, gene_mask: np.ndarray, z_abs: np.ndarray, rng: np.random.Generator, sub_seed: Tuple[int, ...] = (0,)) -> ObservedReference:
        if obs_cells.shape[0] > self.max_cells:
            obs_cells = obs_cells[rng.choice(obs_cells.shape[0], self.max_cells, replace=False)]
        proj = self.project(obs_cells)
        cost = ot.dist(proj, proj)
        eps = self.reg * float(cost.mean())
        order = np.flatnonzero(gene_mask)
        gene_cols = order[np.argsort(-z_abs[order], kind="stable")[: self.top_w_genes]]
        ref = ObservedReference(obs_cells, proj, eps, self.self_entropic_cost(proj, eps), gene_cols, {}, sub_seed)
        ref.control_scores = self._cloud_scores(ctrl_cells, ref, gene_mask)
        return ref

    def score(self, pred_cells: np.ndarray, ref: ObservedReference, gene_mask: np.ndarray) -> Dict[str, float]:
        out = self._cloud_scores(pred_cells, ref, gene_mask)
        ctrl = ref.control_scores
        out.update({f"{k}_ctrl": v for k, v in ctrl.items()})
        out["sinkhorn_skill"] = 1.0 - out["sinkhorn"] / ctrl["sinkhorn"] if ctrl["sinkhorn"] > 0 else float("nan")
        return out


# =========================================================================== #
# Results containers
# =========================================================================== #
_ID_COLUMNS = ("context", "perturbation", "subgroup", "n_cells", "n_targets")


@dataclass
class EvaluationResult:
    """Per-condition metric table of one predictor on one split, plus aggregation helpers."""

    name: str
    split: str
    per_condition: pd.DataFrame
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def metric_columns(self) -> List[str]:
        return [c for c in self.per_condition.columns if c not in _ID_COLUMNS]

    def per_perturbation(self) -> pd.DataFrame:
        """Mean over contexts of each perturbation (the unit for summaries and bootstrap)."""
        df = self.per_condition
        agg = df.groupby(["perturbation", "subgroup"], sort=True)[self.metric_columns].mean()
        agg["n_contexts"] = df.groupby(["perturbation", "subgroup"], sort=True).size()
        return agg.reset_index()

    def summary(self) -> pd.DataFrame:
        """Mean over perturbations per subgroup (+ 'all'), with ``n_perturbations``. SEMs: `summary_sem`."""
        pp = self.per_perturbation()
        cols = self.metric_columns
        by = pp.groupby("subgroup")[cols].mean()
        by.loc["all"] = pp[cols].mean()
        n = pp.groupby("subgroup").size()
        n.loc["all"] = len(pp)
        by["n_perturbations"] = n
        return by

    def summary_sem(self) -> pd.DataFrame:
        pp = self.per_perturbation()
        cols = self.metric_columns
        sem = pp.groupby("subgroup")[cols].sem()
        sem.loc["all"] = pp[cols].sem()
        return sem

    def save(self, directory: Union[str, Path]) -> Path:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        safe = "".join(c if c.isalnum() or c in "-_+" else "_" for c in self.name)
        self.per_condition.to_csv(out / f"{safe}_{self.split}_per_condition.csv", index=False)
        (out / f"{safe}_{self.split}_summary.json").write_text(
            json.dumps({"meta": self.meta, "summary": json.loads(self.summary().to_json(orient="index"))}, indent=1, default=str), encoding="utf-8"
        )
        return out


# =========================================================================== #
# Facade: one predictor, one split
# =========================================================================== #
class PerturbationEvaluator:
    """Scores any `Predictor` on the conditions of one split (default: test).

    Construction is the only place train data is read: the noise floor, the PCA, the control subsamples and the
    DEG calls are computed once and reused for every predictor, so predictors are scored on identical inputs.
    """

    def __init__(self, datamodule: Any, split: str = "test", cfg: Optional[EvalConfig] = None, additive: Optional[AdditiveGeneBaseline] = None) -> None:
        if split == "train":
            logger.warning("Evaluating on the TRAIN split measures fit, not generalisation.")
        self.dm, self.split, self.cfg = datamodule, split, cfg or EvalConfig()
        self.dataset = datamodule.datasets[split]
        train_ds = datamodule.datasets["train"]
        self.train_summaries = summarize_split(train_ds)
        self.summaries = summarize_split(self.dataset)
        if not self.summaries:
            raise ValueError(f"split '{split}' has no usable conditions")
        c = self.cfg
        self.noise = PseudobulkNoiseScaler(c.variance_floor, c.floor_quantile).fit(self.train_summaries)
        self.tier1_warning = tier1_reliability_note(self.train_summaries, self.noise.tau0_sq)
        if self.tier1_warning:
            logger.warning("TIER-1 RELIABILITY: %s", self.tier1_warning)
        self.pie = PIEEvaluator(c.fdr, c.top_k, c.seed)
        self.ot = OptimalTransportMetrics(c.n_pca, c.sinkhorn_reg, c.tier3_max_cells, c.top_w_genes, c.fano_min_mean, c.seed)
        if c.tier3:
            rng = np.random.default_rng([c.seed, 7])
            take = rng.permutation(len(train_ds))[: c.pca_cells]
            self.ot.fit(train_ds.get_cells(np.sort(take))["lognorm"].numpy())
        self.additive = additive  # FITTED AdditiveGeneBaseline: enables gain_add; None -> the column is simply absent
        self._additive_delta: Dict[Tuple[int, int], Optional[np.ndarray]] = {}
        self._ctrl: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self._static: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._refs: Dict[Tuple[int, int], ObservedReference] = {}

    # ---- cached, predictor-independent inputs -----------------------------------------------
    def controls(self, context: int) -> Tuple[np.ndarray, np.ndarray]:
        """Seeded subsample (<= max_cells) of the split's control cells in ``context``; shared by all predictors."""
        if context not in self._ctrl:
            cells = self.dataset.get_controls(context)
            n = cells["lognorm"].shape[0]
            keep = np.sort(np.random.default_rng([self.cfg.seed, 11, context]).permutation(n)[: self.cfg.max_cells])
            self._ctrl[context] = (cells["lognorm"].numpy()[keep], cells["libsize"].numpy()[keep])
        return self._ctrl[context]

    def request(self, s: ConditionSummary) -> PredictionRequest:
        lognorm, libsize = self.controls(s.context)
        return PredictionRequest.from_summary(s, lognorm, libsize, need_cells=self.cfg.tier3)

    def _compute_static(self, s: ConditionSummary) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        mask = np.ones(s.n_genes, dtype=bool)
        if self.cfg.exclude_targets:
            mask[s.columns] = False
        sigma = self.noise.sigma(s)
        _, is_deg = self.pie.deg_calls(s, mask)
        return sigma, mask, is_deg

    def _static_for(self, s: ConditionSummary) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = (s.context, s.pert_id)
        if key not in self._static:
            self._static[key] = self._compute_static(s)
        return self._static[key]

    def _observed_cells(self, s: ConditionSummary) -> np.ndarray:
        return self.dataset.get_condition(s.pert_id, s.context)["lognorm"].numpy()

    # ---- scoring ---------------------------------------------------------------------------------
    def _score_condition(self, s: ConditionSummary, pred: ConditionPrediction, static: Tuple, obs_cells: Optional[np.ndarray] = None, ref_cache: bool = True) -> Dict[str, float]:
        sigma, mask, is_deg = static
        out = self.noise.score(s, pred.delta, sigma, mask, self.cfg.top_k)
        out.update(self.pie.score(s, pred.delta, sigma, mask, is_deg))
        if self.cfg.tier3 and pred.cells is not None:
            key = (s.context, s.pert_id)
            ref = self._refs.get(key) if ref_cache else None
            if ref is None:
                obs = self._observed_cells(s) if obs_cells is None else obs_cells
                rng = np.random.default_rng([self.cfg.seed, 13, s.context, s.pert_id])
                ref = self.ot.reference(obs, self.controls(s.context)[0], mask, np.abs(s.delta) / sigma, rng, (self.cfg.seed, 19, s.context, s.pert_id))
                if ref_cache:
                    self._refs[key] = ref
            out.update(self.ot.score(pred.cells, ref, mask))
        return out

    # ---- epistasis: gain over the additive reference --------------------------------------------
    def _additive_for(self, s: ConditionSummary) -> Optional[np.ndarray]:
        """Sum of the training singletons of a combination, or ``None`` unless EVERY target has one (and there are >= 2 targets)."""
        key = (s.context, s.pert_id)
        if key not in self._additive_delta:
            ref = None
            if self.additive is not None and s.n_targets >= 2:
                lognorm, libsize = self.controls(s.context)
                request = PredictionRequest.from_summary(s, lognorm, libsize, need_cells=False)
                known, total = self.additive.coverage(request)
                if known == total:
                    ref = self.additive.predict(request).delta
            self._additive_delta[key] = ref
        return self._additive_delta[key]

    def _epistasis_scores(self, s: ConditionSummary, delta_hat: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        undefined = {"gain_add": float("nan"), "gain_add_ceiling": float("nan"), "beats_add": float("nan")}
        add = self._additive_for(s)
        if add is None:
            return undefined
        sse_add = float(np.sum((add[mask] - s.delta[mask]) ** 2))
        if sse_add <= 0:
            return undefined
        sse_pred = float(np.sum((delta_hat[mask] - s.delta[mask]) ** 2))
        # E||observed - true mean||^2 = sum of the sampling variances: what an oracle predictor still pays
        sse_oracle = float(np.sum(s.squared_error()[mask]))
        gain = 1.0 - sse_pred / sse_add
        return {"gain_add": gain, "gain_add_ceiling": 1.0 - sse_oracle / sse_add, "beats_add": float(gain > 0)}

    def _progress(self, name: str, done: int, total: int, started: float) -> None:
        every = self.cfg.progress_every
        if every and (done % every == 0 or done == total):
            logger.info("[%s] %d/%d conditions scored (%.0f s)", name, done, total, time.perf_counter() - started)

    def _finish(self, name: str, rows: List[Dict[str, Any]], dhat: List[np.ndarray], dtrue: List[np.ndarray], summaries: Sequence[ConditionSummary], statics: Sequence[Tuple]) -> EvaluationResult:
        df = pd.DataFrame(rows)
        pds = np.full(len(rows), np.nan)
        pds_all = np.full(len(rows), np.nan)
        contexts = np.array([s.context for s in summaries])
        for ctx in np.unique(contexts):
            idx = np.flatnonzero(contexts == ctx)
            dh, dt = np.stack([dhat[i] for i in idx]), np.stack([dtrue[i] for i in idx])
            include = np.stack([statics[i][1] for i in idx])
            pds[idx] = self.pie.pds(dh, dt, include)
            pds_all[idx] = self.pie.pds(dh, dt, np.ones_like(include))
        df["pds"], df["pds_with_targets"] = pds, pds_all
        meta = {
            "tau0_sq": self.noise.tau0_sq,
            "tier1_warning": self.tier1_warning,
            "exclude_targets": self.cfg.exclude_targets,
            "n_conditions": len(rows),
            "n_train_conditions": len(self.train_summaries),
            "synthetic_data": bool(getattr(self.dm, "is_synthetic", False)),
            "eval_config": dataclasses.asdict(self.cfg),
            "tier3_max_cells": self.cfg.tier3_max_cells if self.cfg.tier3 else None,  # cells per side behind sinkhorn / w1 / fano (their bias depends on it)
            "gain_add_defined": self.additive is not None,
        }
        return EvaluationResult(name, self.split, df, meta)

    def _row(self, s: ConditionSummary) -> Dict[str, Any]:
        return {
            "context": s.context,
            "perturbation": s.key,
            "subgroup": s.subgroup,
            "n_cells": s.n_cells,
            "n_targets": s.n_targets,
        }

    def evaluate(self, predictor: Predictor, name: Optional[str] = None) -> EvaluationResult:
        label = name or getattr(predictor, "name", type(predictor).__name__)
        rows, dhat, dtrue, statics = [], [], [], []
        started = time.perf_counter()
        for i, s in enumerate(self.summaries, 1):
            pred = predictor.predict(self.request(s))
            static = self._static_for(s)
            row = {**self._row(s), **self._score_condition(s, pred, static)}
            if self.additive is not None:
                row.update(self._epistasis_scores(s, pred.delta, static[1]))
            rows.append(row)
            dhat.append(pred.delta)
            dtrue.append(s.delta)
            statics.append(static)
            self._progress(label, i, len(self.summaries), started)
        return self._finish(label, rows, dhat, dtrue, self.summaries, statics)

    def noise_ceiling(self) -> EvaluationResult:
        """Split-half reliability: predict the shift from a random half A of the observed cells and score it against
        the other half B. It uses observed perturbed cells and is a REFERENCE for how much of the metric is
        attainable at this noise level, never a competitor. Each half has N/2 cells, so it is slightly pessimistic
        (no Spearman-Brown correction). Tier 1-2 only: with N/2 cells per side the Tier-3 estimates are dominated by
        finite-sample bias."""
        rows, dhat, dtrue, statics, summaries = [], [], [], [], []
        for s in self.summaries:
            cells = self._observed_cells(s)
            if cells.shape[0] < 4:
                continue
            perm = np.random.default_rng([self.cfg.seed, 17, s.context, s.pert_id]).permutation(cells.shape[0])
            half = cells.shape[0] // 2
            a, b = cells[perm[:half]], cells[perm[half : 2 * half]]
            s_b = dataclasses.replace(s, mean=b.mean(0).astype(np.float64), var=b.var(0, ddof=1).astype(np.float64), n_cells=b.shape[0])
            static = self._compute_static(s_b)
            pred = ConditionPrediction(a.mean(0).astype(np.float64) - s.ctrl_mean, None)  # Tier 3 is meaningless at N/2 cells
            rows.append({**self._row(s_b), **self._score_condition(s_b, pred, static, obs_cells=b, ref_cache=False)})
            dhat.append(pred.delta)
            dtrue.append(s_b.delta)
            statics.append(static)
            summaries.append(s_b)
        res = self._finish("NoiseCeiling(split-half)", rows, dhat, dtrue, summaries, statics)
        # A noisy half-sample prediction carries its own noise as error (NS-RMSE ~ sqrt(2) on noise-only genes), so
        # error-type columns are NOT a ceiling; only correlation/rank-type columns are interpretable.
        for col in ("ns_rmse", "ns_rmse_ctrl", "ns_skill"):
            res.per_condition[col] = np.nan
        res.meta["note"] = "split-half reliability; ns_* columns intentionally blank; halves have N/2 cells, so correlations are attenuated"
        return res


# =========================================================================== #
# PerturbCFM adapter
# =========================================================================== #
class PerturbCFMPredictor:
    """Wraps a trained `PerturbCFM` as a `Predictor`.

    For a condition the model pushes the split's control cells through the flow of the perturbation, decodes, and
    draws NB counts ``n_count_samples`` times per cell; cells are re-normalised with the control library size
    exactly like observed cells. ``delta`` is the mean of those cells minus the mean of the model's OWN decoded
    (NB-sampled, no flow) controls when ``subtract_reconstruction`` (default), so decoder bias common to all
    perturbations cancels and only the flow's effect is scored; otherwise minus the observed control mean.
    The first replicate forms the cell cloud used by Tier 3. Seeds are derived from (seed, context, perturbation)
    so results do not depend on evaluation order.

    ``flow=False`` skips the ODE and decodes the encoded controls directly: the model's own "no change" reference.
    Tier-3 clouds of a generator are decoder samples while the shifted-control baselines reuse REAL control cells,
    so compare the model with its ``flow=False`` variant (same sampling noise, no flow) to isolate what the flow adds.
    """

    def __init__(self, model: Any, *, ema: Any = None, guidance_weight: Optional[float] = None, n_count_samples: int = 4, subtract_reconstruction: bool = True, flow: bool = True, seed: int = 0, name: str = "PerturbCFM") -> None:
        self.model, self.ema, self.flow = model, ema, flow
        self.guidance_weight = guidance_weight
        self.k = n_count_samples
        self.subtract_reconstruction = subtract_reconstruction
        self.seed = seed
        self.name = name

    @torch.no_grad()
    def predict(self, request: PredictionRequest) -> ConditionPrediction:
        model = self.model
        device = next(model.parameters()).device
        n, g = request.ctrl_lognorm.shape
        ctrl = torch.from_numpy(request.ctrl_lognorm).to(device).unsqueeze(0)
        lib = torch.from_numpy(request.ctrl_libsize).to(device).unsqueeze(0)
        ctx = torch.tensor([request.context], device=device)
        nodes = torch.from_numpy(request.node_index).long().to(device).unsqueeze(0)
        modality = torch.from_numpy(request.modality).long().to(device).unsqueeze(0)
        mask = torch.from_numpy(request.mask).bool().to(device).unsqueeze(0)
        scale = float(model.target_sum)
        lib_c = lib.reshape(n, 1).clamp_min(1.0)

        ema_ctx = self.ema.average_parameters(model) if self.ema is not None else contextlib.nullcontext()
        with ema_ctx, model._eval_mode(), torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(int(np.random.default_rng([self.seed, request.context, request.pert_id]).integers(2**31 - 1)))
            ctx_cells = ctx.repeat(n)
            if self.flow:
                out = model.generate(ctrl, lib, ctx, nodes, modality, mask, guidance_weight=self.guidance_weight)
                z0, pert_mean = out["z0"].reshape(n, -1), out["mean_counts"].reshape(n, g)
            else:
                z0 = model.encode_latent(ctrl, ctx.expand(1, n)).reshape(n, -1)
                pert_mean = None
            theta = model.vae.log_inverse_dispersion(ctx_cells).exp()
            recon_mean = lib_c * model.vae.decode_log_rho(z0, ctx_cells).exp()

            def lognorm_draws(mean_counts: torch.Tensor) -> torch.Tensor:  # (k, n, G)
                counts = model.vae.sample_counts(mean_counts.unsqueeze(0).expand(self.k, n, g), theta)
                return torch.log1p(scale * counts / lib_c.unsqueeze(0))

            pert = lognorm_draws(recon_mean if pert_mean is None else pert_mean)
            if not self.flow and self.subtract_reconstruction:
                reference = pert.mean(dim=(0, 1))  # identical by construction: the no-flow model predicts "no change"
            elif self.subtract_reconstruction:
                reference = lognorm_draws(recon_mean).mean(dim=(0, 1))
            else:
                reference = ctrl.reshape(n, g).mean(dim=0)
        delta = (pert.mean(dim=(0, 1)) - reference).double().cpu().numpy()
        cells = pert[0].cpu().numpy() if request.need_cells else None
        return ConditionPrediction(delta, cells)


# =========================================================================== #
# Suite: baselines + model + ceiling
# =========================================================================== #
@dataclass
class BenchmarkReport:
    results: Dict[str, EvaluationResult]
    split: str
    synthetic: bool = False

    def table(self, metric: str, include_all: bool = True) -> pd.DataFrame:
        """Rows = predictors, columns = subgroups (mean over perturbations), plus n per subgroup in ``n``."""
        rows = {}
        for name, res in self.results.items():
            summ = res.summary()
            rows[name] = summ[metric] if metric in summ.columns else pd.Series(np.nan, index=summ.index)
        out = pd.DataFrame(rows).T
        if not include_all and "all" in out.columns:
            out = out.drop(columns="all")
        n = next(iter(self.results.values())).summary()["n_perturbations"]
        out.loc["n_perturbations"] = n
        return out

    def paired(self, a: str, b: str, metric: str, n_boot: int = 2000, seed: int = 0, subgroup: Optional[str] = None) -> Dict[str, float]:
        """Paired bootstrap OVER PERTURBATIONS of (a - b), oriented so that positive means ``a`` is better."""
        pa, pb = (self.results[x].per_perturbation().set_index("perturbation") for x in (a, b))
        common = pa.index.intersection(pb.index)
        if subgroup is not None:
            common = common[pa.loc[common, "subgroup"] == subgroup]
        diff = (pa.loc[common, metric] - pb.loc[common, metric]).dropna().to_numpy()
        diff = diff if metric_direction(metric) == "max" else -diff
        if diff.size == 0:
            return {"n_perturbations": 0, "mean_diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "frac_a_better": float("nan")}
        rng = np.random.default_rng(seed)
        boots = rng.choice(diff, size=(n_boot, diff.size), replace=True).mean(axis=1)
        lo, hi = np.quantile(boots, [0.025, 0.975])
        return {"n_perturbations": int(diff.size), "mean_diff": float(diff.mean()), "ci_low": float(lo), "ci_high": float(hi), "frac_a_better": float(np.mean(diff > 0))}

    def format(self, metrics: Sequence[str] = ("ns_rmse", "ns_skill", "pearson_w", "deg_auprc", "jaccard_top20", "pds", "sinkhorn_skill")) -> str:
        lines = []
        if self.synthetic:
            lines.append("*** SYNTHETIC DATA: smoke test only, these numbers say nothing about biology. ***")
        warning = next((r.meta["tier1_warning"] for r in self.results.values() if r.meta.get("tier1_warning")), None)
        if warning:
            lines.append(f"*** TIER-1 WARNING: {warning} ***")
        for m in metrics:
            if any(m in r.per_condition.columns for r in self.results.values()):
                lines.append(f"\n[{m}] ({'lower' if metric_direction(m) == 'min' else 'higher'} is better), split={self.split}")
                lines.append(self.table(m).round(3).to_string())
        return "\n".join(lines)

    def save(self, directory: Union[str, Path]) -> Path:
        out = Path(directory)
        for res in self.results.values():
            res.save(out)
        return out


class PerturbationBenchmarkSuite:
    """Fits the baselines on TRAIN (ridge penalty on VAL), scores them, any extra predictors and the noise
    ceiling on one split, with identical inputs for everyone."""

    def __init__(self, datamodule: Any, cfg: Optional[EvalConfig] = None, baselines: Optional[Sequence[BasePerturbationBaseline]] = None) -> None:
        self.dm = datamodule
        self.cfg = cfg or EvalConfig()
        self.baselines: List[BasePerturbationBaseline] = list(baselines) if baselines is not None else [
            ControlMeanBaseline(),
            TrainMeanBaseline(),
            AdditiveGeneBaseline(),
            GraphRidgeBaseline.from_graph(datamodule.graph, datamodule.n_contexts),
        ]
        self._fitted = False

    def fit_baselines(self) -> "PerturbationBenchmarkSuite":
        train = summarize_split(self.dm.datasets["train"])
        val = summarize_split(self.dm.datasets["val"])
        for b in self.baselines:
            b.fit(train, val or None)
            logger.info("fitted %s%s", b.name, f" (alpha={b.alpha_:g}, chosen by {b.alpha_source_})" if hasattr(b, "alpha_") else "")
        self._fitted = True
        return self

    def run(self, predictors: Optional[Mapping[str, Predictor]] = None, split: str = "test", noise_ceiling: bool = True) -> BenchmarkReport:
        if not self._fitted:
            self.fit_baselines()
        additive = next((b for b in self.baselines if isinstance(b, AdditiveGeneBaseline)), None)
        evaluator = PerturbationEvaluator(self.dm, split, self.cfg, additive=additive)
        results: Dict[str, EvaluationResult] = {}
        for b in self.baselines:
            results[b.name] = evaluator.evaluate(b)
        for name, p in (predictors or {}).items():
            results[name] = evaluator.evaluate(p, name)
            if isinstance(p, PerturbCFMPredictor) and p.flow:
                ref = PerturbCFMPredictor(p.model, ema=p.ema, n_count_samples=p.k, subtract_reconstruction=p.subtract_reconstruction, flow=False, seed=p.seed)
                results[f"{name}[no flow]"] = evaluator.evaluate(ref, f"{name}[no flow]")
        if noise_ceiling:
            results["NoiseCeiling(split-half)"] = evaluator.noise_ceiling()
        return BenchmarkReport(results, split, bool(getattr(self.dm, "is_synthetic", False)))
