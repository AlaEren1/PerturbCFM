"""Reference predictors that PerturbCFM has to beat (plan 3.4), plus the shared evaluation data structures.

Everything is expressed in *log-normalised expression* (``log1p(target_sum * counts / libsize)``), the space of
``dataset.ConditionStat``. A predictor outputs the pseudobulk shift ``delta_hat = mu_hat_p - mu_0`` of one
(context, perturbation) condition; ``mu_0`` is the mean of the control cells of the SAME split and context,
so predicted and observed shifts share one reference.

Baselines
---------
``ControlMeanBaseline``   delta_hat = 0. Null model: "perturbation changes nothing".
``TrainMeanBaseline``     delta_hat = mean of the training shifts (per context). NOT in the plan; added because for
                          unseen perturbations this, not zero, is the bar to clear (Ahlmann-Eltze et al., Nat Methods
                          2025 report deep models doing no better than the training-perturbation mean on unseen
                          perturbations). It is also exactly the "mode collapse" predictor behind PDS = 0.5.
``AdditiveGeneBaseline``  delta_hat({A,B}) = delta(A) + delta(B) from training singletons. It degenerates to the
                          fallback (zero by default) whenever no singleton is known, i.e. for ``unseen_single`` and
                          ``combo_seen0``; read its numbers there as "no information", not as additivity failing.
``GraphRidgeBaseline``    ridge regression from summed target-gene prior-graph features (plus context, modality and
                          an optional train-expression PCA block) to the full shift vector. One member of the
                          linear-baseline family of the same paper; it is NOT their exact model.

Leak-free by construction
-------------------------
``fit`` receives only training `ConditionSummary` objects (the ridge penalty may additionally use validation
conditions, never test). ``predict`` receives a `PredictionRequest`, which has no field for observed perturbed
expression: only identity, context and the control cells of the evaluation split.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from .dataset import PerturbSeqDataset, PriorGraph

__all__ = [
    "ConditionSummary",
    "PredictionRequest",
    "ConditionPrediction",
    "Predictor",
    "summarize_split",
    "target_columns",
    "BasePerturbationBaseline",
    "ControlMeanBaseline",
    "TrainMeanBaseline",
    "AdditiveGeneBaseline",
    "GraphRidgeBaseline",
]

logger = logging.getLogger(__name__)


# =========================================================================== #
# Shared data structures
# =========================================================================== #
def target_columns(node_index: np.ndarray, mask: np.ndarray, n_genes: int) -> np.ndarray:
    """Expression columns of a perturbation's targets (graph node ``i < n_genes`` is expression column ``i``).

    Targets that are not measured (node index >= n_genes) have no column and are dropped.
    """
    nodes = np.asarray(node_index)[np.asarray(mask, dtype=bool)]
    return nodes[nodes < n_genes].astype(np.int64)


@dataclass(frozen=True, eq=False)
class ConditionSummary:
    """Observed moments of one (context, perturbation) condition and of its same-split controls."""

    context: int
    pert_id: int
    key: str
    subgroup: str
    split: str
    targets: Tuple[Tuple[str, int], ...]  # (gene, modality id)
    node_index: np.ndarray  # (K,) graph node per target, 0-padded
    modality: np.ndarray  # (K,)
    mask: np.ndarray  # (K,) True for real targets
    n_cells: int
    mean: np.ndarray  # (G,) mean log-normalised expression of the perturbed cells
    var: np.ndarray  # (G,) sample variance (ddof = 1)
    ctrl_mean: np.ndarray
    ctrl_var: np.ndarray
    n_ctrl: int

    @property
    def delta(self) -> np.ndarray:
        return self.mean - self.ctrl_mean

    @property
    def n_targets(self) -> int:
        return len(self.targets)

    @property
    def n_genes(self) -> int:
        return int(self.mean.shape[0])

    @property
    def columns(self) -> np.ndarray:
        return target_columns(self.node_index, self.mask, self.n_genes)

    def squared_error(self) -> np.ndarray:
        """Per-gene sampling variance of the observed shift: s_p^2 / N_p + s_0^2 / N_0."""
        return self.var / max(self.n_cells, 1) + self.ctrl_var / max(self.n_ctrl, 1)


@dataclass(frozen=True, eq=False)
class PredictionRequest:
    """Everything a predictor may know at evaluation time. Deliberately has no observed-perturbed fields."""

    context: int
    pert_id: int
    key: str
    targets: Tuple[Tuple[str, int], ...]
    node_index: np.ndarray
    modality: np.ndarray
    mask: np.ndarray
    ctrl_lognorm: np.ndarray  # (n, G) a fixed, seeded subsample of the split's controls in this context
    ctrl_libsize: np.ndarray  # (n,)
    need_cells: bool = True

    @property
    def n_genes(self) -> int:
        return int(self.ctrl_lognorm.shape[1])

    @property
    def columns(self) -> np.ndarray:
        return target_columns(self.node_index, self.mask, self.n_genes)

    @classmethod
    def from_summary(cls, summary: ConditionSummary, ctrl_lognorm: np.ndarray, ctrl_libsize: np.ndarray, need_cells: bool = True) -> "PredictionRequest":
        return cls(
            summary.context,
            summary.pert_id,
            summary.key,
            summary.targets,
            summary.node_index,
            summary.modality,
            summary.mask,
            ctrl_lognorm,
            ctrl_libsize,
            need_cells,
        )

    @classmethod
    def field_names(cls) -> Tuple[str, ...]:
        return tuple(f.name for f in fields(cls))


@dataclass
class ConditionPrediction:
    """``delta``: predicted pseudobulk shift (G,). ``cells``: optional predicted cell cloud (m, G), log-normalised."""

    delta: np.ndarray
    cells: Optional[np.ndarray] = None


class Predictor:
    """Structural interface: anything with ``name`` and ``predict(PredictionRequest) -> ConditionPrediction``."""

    name: str

    def predict(self, request: PredictionRequest) -> ConditionPrediction:  # pragma: no cover - interface
        raise NotImplementedError


def summarize_split(dataset: PerturbSeqDataset) -> List[ConditionSummary]:
    """Moments of every (context, perturbation) condition of a split (needs >= 2 cells and >= 2 controls)."""
    stats = dataset.condition_stats()
    table = dataset.table
    out: List[ConditionSummary] = []
    skipped = 0
    for (ctx, pid), stat in sorted(stats.items()):
        if pid < 0:
            continue
        ctrl = stats.get((ctx, -1))
        if ctrl is None or ctrl.n < 2 or stat.n < 2:
            skipped += 1
            continue
        pert = table.perturbations[pid]
        out.append(
            ConditionSummary(
                context=int(ctx),
                pert_id=int(pid),
                key=pert.key,
                subgroup=table.subgroup[pid],
                split=dataset.split_name,
                targets=tuple(pert.targets),
                node_index=table.node_index[pid].numpy().copy(),
                modality=table.modality[pid].numpy().copy(),
                mask=table.mask[pid].numpy().copy(),
                n_cells=int(stat.n),
                mean=stat.mean.astype(np.float64),
                var=stat.var.astype(np.float64),
                ctrl_mean=ctrl.mean.astype(np.float64),
                ctrl_var=ctrl.var.astype(np.float64),
                n_ctrl=int(ctrl.n),
            )
        )
    if skipped:
        logger.warning("[%s] %d conditions skipped (no control cells of that split in their context, or < 2 cells)", dataset.split_name, skipped)
    return out


# =========================================================================== #
# Baselines
# =========================================================================== #
class BasePerturbationBaseline(ABC):
    """``fit(train[, val])`` then ``predict(request)``; satisfies the `Predictor` interface."""

    name: str = "baseline"

    def __init__(self) -> None:
        self._fitted = False
        self.n_genes: int = 0

    def fit(self, train: Sequence[ConditionSummary], val: Optional[Sequence[ConditionSummary]] = None) -> "BasePerturbationBaseline":
        if not train:
            raise ValueError(f"{self.name}: no training conditions")
        if any(s.split != "train" for s in train):
            raise ValueError(f"{self.name}.fit expects TRAIN summaries only (got splits {sorted({s.split for s in train})})")
        if val is not None and any(s.split == "test" for s in val):
            raise ValueError(f"{self.name}.fit must never see test conditions")
        self.n_genes = train[0].n_genes
        self._fit(list(train), list(val) if val is not None else None)
        self._fitted = True
        return self

    def _fit(self, train: List[ConditionSummary], val: Optional[List[ConditionSummary]]) -> None:
        """Default: nothing to learn."""

    @abstractmethod
    def _predict_delta(self, request: PredictionRequest) -> np.ndarray:
        """Predicted shift (G,) of one condition."""

    def predict(self, request: PredictionRequest) -> ConditionPrediction:
        if not self._fitted:
            raise RuntimeError(f"{self.name}: call fit() first")
        delta = np.asarray(self._predict_delta(request), dtype=np.float64)
        if delta.shape != (self.n_genes,) or not np.isfinite(delta).all():
            raise ValueError(f"{self.name}: invalid shift of shape {delta.shape} for '{request.key}'")
        cells = np.clip(request.ctrl_lognorm + delta[None, :], 0.0, None) if request.need_cells else None
        return ConditionPrediction(delta, cells)


def _mean_delta_by_context(train: Sequence[ConditionSummary]) -> Tuple[Dict[int, np.ndarray], np.ndarray]:
    per_ctx: Dict[int, List[np.ndarray]] = {}
    for s in train:
        per_ctx.setdefault(s.context, []).append(s.delta)
    by_ctx = {c: np.mean(v, axis=0) for c, v in per_ctx.items()}
    return by_ctx, np.mean([s.delta for s in train], axis=0)


class ControlMeanBaseline(BasePerturbationBaseline):
    """delta_hat = 0. Predicted cells are the control cells themselves."""

    name = "ControlMean"

    def _predict_delta(self, request: PredictionRequest) -> np.ndarray:
        return np.zeros(self.n_genes)


class TrainMeanBaseline(BasePerturbationBaseline):
    """delta_hat = average training shift of the request's context (global average for an unseen context)."""

    name = "TrainMean"

    def _fit(self, train: List[ConditionSummary], val: Optional[List[ConditionSummary]]) -> None:
        self._by_ctx, self._global = _mean_delta_by_context(train)

    def _predict_delta(self, request: PredictionRequest) -> np.ndarray:
        return self._by_ctx.get(request.context, self._global)


class AdditiveGeneBaseline(BasePerturbationBaseline):
    """Superposition of training singletons: delta_hat({u_1, ..., u_k}) = sum_j delta(u_j).

    A singleton is identified by (gene, modality). Its shift is taken from the request's context when observed
    there, else averaged over the contexts where it was observed (``cross_context``). Targets without a training
    singleton contribute 0, or ``fallback`` mean-shift if no target is known at all and ``fallback="train_mean"``.
    ``coverage(request)`` returns (known targets, total targets) so reports can show how often the baseline had
    any information.
    """

    name = "Additive"

    def __init__(self, fallback: str = "zero", cross_context: bool = True) -> None:
        super().__init__()
        if fallback not in ("zero", "train_mean"):
            raise ValueError("fallback must be 'zero' or 'train_mean'")
        self.fallback = fallback
        self.cross_context = cross_context

    def _fit(self, train: List[ConditionSummary], val: Optional[List[ConditionSummary]]) -> None:
        self._singles: Dict[Tuple[str, int], Dict[int, np.ndarray]] = {}
        for s in train:
            if s.n_targets == 1:
                self._singles.setdefault(s.targets[0], {})[s.context] = s.delta
        self._by_ctx, self._global = _mean_delta_by_context(train)

    def _lookup(self, target: Tuple[str, int], context: int) -> Optional[np.ndarray]:
        per_ctx = self._singles.get(target)
        if not per_ctx:
            return None
        if context in per_ctx:
            return per_ctx[context]
        return np.mean(list(per_ctx.values()), axis=0) if self.cross_context else None

    def coverage(self, request: PredictionRequest) -> Tuple[int, int]:
        known = sum(self._lookup(t, request.context) is not None for t in request.targets)
        return known, len(request.targets)

    def _predict_delta(self, request: PredictionRequest) -> np.ndarray:
        found = [d for d in (self._lookup(t, request.context) for t in request.targets) if d is not None]
        if found:
            return np.sum(found, axis=0)
        if self.fallback == "train_mean":
            return self._by_ctx.get(request.context, self._global)
        return np.zeros(self.n_genes)


class GraphRidgeBaseline(BasePerturbationBaseline):
    """Ridge regression  features(perturbation) -> shift vector (G,).

    Features of a perturbation (all train-derived; nothing from validation/test expression):
      * the SUM of the prior-graph node features of its targets (additive in feature space),
      * per-modality target counts and a context one-hot,
      * optionally ``pca_dim`` loadings of its measured targets in a PCA of the training shift matrix
        (the "embeddings of the training data" variant of the linear-baseline family).
    Columns are standardised with training statistics. The penalty is chosen on the validation conditions when
    given (they are held-out perturbations, the right data for a hyper-parameter), otherwise by grouped CV over
    training conditions with group = first target gene. The final model is refit on TRAIN only.

    On the synthetic data the graph priors are derived from the planted truth, so this baseline looks strong for
    the wrong reason there. Real GO/STRING priors are much weaker.
    """

    name = "GraphRidge"

    def __init__(
        self,
        node_features: np.ndarray,
        n_contexts: int,
        n_modalities: int = 3,
        alphas: Optional[Sequence[float]] = None,
        pca_dim: int = 0,
        n_cv_splits: int = 5,
    ) -> None:
        super().__init__()
        self.node_features = np.asarray(node_features, dtype=np.float64)
        self.n_contexts = n_contexts
        self.n_modalities = n_modalities
        self.alphas = np.asarray(alphas if alphas is not None else np.logspace(-2, 4, 13), dtype=np.float64)
        self.pca_dim = pca_dim
        self.n_cv_splits = n_cv_splits
        if pca_dim > 0:
            self.name = f"GraphRidge+PCA{pca_dim}"

    @classmethod
    def from_graph(cls, graph: PriorGraph, n_contexts: int, **kwargs) -> "GraphRidgeBaseline":
        return cls(graph.node_features.numpy(), n_contexts, **kwargs)

    # ---- features -----------------------------------------------------------------
    def _features(self, node_index: np.ndarray, modality: np.ndarray, mask: np.ndarray, context: int, columns: np.ndarray) -> np.ndarray:
        mask = np.asarray(mask, dtype=bool)
        parts = [self.node_features[np.asarray(node_index)[mask]].sum(axis=0)]
        parts.append(np.bincount(np.asarray(modality)[mask], minlength=self.n_modalities).astype(np.float64))
        onehot = np.zeros(self.n_contexts)
        onehot[context] = 1.0
        parts.append(onehot)
        if self.pca_dim > 0:
            block = self._gene_loadings[columns].sum(axis=0) if columns.size else np.zeros(self._gene_loadings.shape[1])
            parts.append(block)
        return np.concatenate(parts)

    def _matrix(self, summaries: Sequence[ConditionSummary]) -> np.ndarray:
        return np.stack([self._features(s.node_index, s.modality, s.mask, s.context, s.columns) for s in summaries])

    # ---- fitting ---------------------------------------------------------------------
    def _fit(self, train: List[ConditionSummary], val: Optional[List[ConditionSummary]]) -> None:
        y = np.stack([s.delta for s in train])
        if self.pca_dim > 0:
            rank = min(self.pca_dim, min(y.shape) - 1)
            if rank < 1:
                raise ValueError("too few training conditions for the PCA feature block")
            _, _, vt = np.linalg.svd(y - y.mean(axis=0), full_matrices=False)
            self._gene_loadings = np.zeros((self.n_genes, self.pca_dim))
            self._gene_loadings[:, :rank] = vt[:rank].T
        x = self._matrix(train)
        self._mu, self._sd = x.mean(axis=0), x.std(axis=0)
        self._sd[self._sd < 1e-8] = 1.0
        xs = (x - self._mu) / self._sd

        if val:
            xv = (self._matrix(val) - self._mu) / self._sd
            yv = np.stack([s.delta for s in val])
            scores = [float(np.mean((Ridge(alpha=a).fit(xs, y).predict(xv) - yv) ** 2)) for a in self.alphas]
            self.alpha_source_ = f"validation ({len(val)} conditions)"
        else:
            groups = np.array([sorted(g for g, _ in s.targets)[0] for s in train])
            n_splits = min(self.n_cv_splits, len(set(groups.tolist())))
            if n_splits < 2:
                logger.warning("%s: too few gene groups for CV; using the middle alpha", self.name)
                scores = [abs(np.log(a) - np.log(self.alphas[len(self.alphas) // 2])) for a in self.alphas]
                self.alpha_source_ = "fallback (no CV possible)"
            else:
                scores = np.zeros(len(self.alphas))
                for tr, te in GroupKFold(n_splits=n_splits).split(xs, y, groups):
                    for i, a in enumerate(self.alphas):
                        scores[i] += float(np.mean((Ridge(alpha=a).fit(xs[tr], y[tr]).predict(xs[te]) - y[te]) ** 2))
                self.alpha_source_ = f"{n_splits}-fold grouped CV on train"
        best = int(np.argmin(scores))
        self.alpha_ = float(self.alphas[best])
        if best in (0, len(self.alphas) - 1):
            logger.warning("%s: selected alpha=%g lies on the edge of the grid; widen `alphas`.", self.name, self.alpha_)
        self._model = Ridge(alpha=self.alpha_).fit(xs, y)  # TRAIN only

    def _predict_delta(self, request: PredictionRequest) -> np.ndarray:
        x = self._features(request.node_index, request.modality, request.mask, request.context, request.columns)
        return self._model.predict(((x - self._mu) / self._sd)[None, :])[0]
