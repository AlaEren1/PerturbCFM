"""Data pipeline for PerturbCFM: Perturb-seq loading, leak-free priors, OOD splits, batching.

Pipeline (``PerturbSeqDataModule.setup``), in this order on purpose
--------------------------------------------------------------------
1. Read the ``.h5ad`` and **require raw integer UMI counts** (the Negative Binomial
   likelihood is undefined on log-normalised data; many public Norman builds ship only
   log-normalised ``X`` and must be rebuilt from raw counts).
2. Parse CRISPR labels (``"ctrl"``, ``"KLF1"``, ``"CEBPB+KLF1"``, GEARS-style ``"KLF1+ctrl"``).
3. Filter perturbations with too few cells (guide cell recovery ``N_p`` drives noise).
4. **Split** perturbations (gene-level OOD) and control cells *before looking at any expression*.
5. Select highly variable genes from **training cells only** (+ always keep perturbation targets).
6. Build the prior graph: GO + STRING (user-supplied files) + co-expression from **training
   control cells only**.
7. Wrap everything in map-style datasets, a context-stratified sampler and a collator.

Leakage policy (what is and is not computed from held-out data)
---------------------------------------------------------------
* HVGs, basal expression, co-expression edges: training cells / training controls only.
* Perturbation *names* of val/test conditions are known to the pipeline (they are the query,
  not the response): target genes are therefore graph nodes and are force-kept as features.
* GO / STRING are external knowledge. They are not trained on this dataset, but they can still
  encode information about well-studied genes: that is a property of any prior-knowledge model.
* Library-size normalisation is per cell, so it cannot leak across cells.

Memory model: counts stay in a sparse CSR matrix; only the rows of a batch are densified.
Datasets are plain picklable objects (no lambdas, no open file handles), so DataLoader
workers under Windows ``spawn`` work; ``num_workers`` defaults to 0 because spawn copies the
matrix into every worker.

The synthetic generator at the bottom is SMOKE-TEST DATA ONLY. Its priors are derived from
the ground-truth modules, so a prior-graph model is *advantaged by construction* on it.
Never report numbers from it as evidence of biological performance.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import itertools
import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from scipy.sparse.linalg import ArpackError, eigsh
from sklearn.decomposition import TruncatedSVD
from torch.utils.data import DataLoader, Dataset, Sampler

from .utils import (
    MODALITIES,
    DataConfig,
    GraphConfig,
    SplitConfig,
    SyntheticConfig,
    make_generator,
    seed_worker,
)

__all__ = [
    "SPLIT_NAMES",
    "RawCountsError",
    "validate_raw_counts",
    "Perturbation",
    "PerturbationParser",
    "select_highly_variable_genes",
    "PriorGraph",
    "GenePriorGraphBuilder",
    "SplitResult",
    "PerturbSplitManager",
    "PerturbationTable",
    "CellStore",
    "ConditionStat",
    "PerturbSeqDataset",
    "ContextStratifiedSampler",
    "FlowBatchCollator",
    "PerturbSeqDataModule",
    "make_synthetic_perturbseq",
]

logger = logging.getLogger(__name__)

SPLIT_NAMES: Tuple[str, str, str] = ("train", "val", "test")
_MODALITY_SHORT = {"CRISPRi": "i", "CRISPRa": "a", "CRISPRko": "ko"}
_MODALITY_ALIASES = {
    "crispri": "CRISPRi",
    "cri": "CRISPRi",
    "crispra": "CRISPRa",
    "cra": "CRISPRa",
    "crisprko": "CRISPRko",
    "ko": "CRISPRko",
}


# =========================================================================== #
# 1. Raw-count gate
# =========================================================================== #
class RawCountsError(ValueError):
    """The supplied expression matrix is not raw integer UMI counts."""


_VALIDATE_CHUNK = 1 << 24  # stored values checked per block by `validate_raw_counts` (bounds the temporary memory)


def validate_raw_counts(matrix: Any, source: str = "matrix") -> sp.csr_matrix:
    """Return ``matrix`` as float32 CSR after checking it holds non-negative integers.

    Why this gate exists: the decoder models counts with a Negative Binomial. Feeding it
    log-normalised values would not crash - it would silently train a meaningless model.
    A matrix passes only if every stored value is a finite non-negative integer.
    """
    csr = matrix.tocsr() if sp.issparse(matrix) else sp.csr_matrix(np.asarray(matrix))
    csr = csr.astype(np.float32, copy=False)
    csr.sum_duplicates()
    csr.eliminate_zeros()
    data = csr.data
    if data.size == 0:
        raise RawCountsError(f"{source}: the matrix has no non-zero entries")
    # Checked in chunks: a full-size ``np.abs(data - np.rint(data))`` is two extra copies of the matrix, which does not fit
    # in memory for a 100k-cell dataset (361M stored values = 1.4 GB of data alone).
    data_min, worst, n_bad, examples = np.inf, 0.0, 0, []
    for start in range(0, data.size, _VALIDATE_CHUNK):
        block = data[start : start + _VALIDATE_CHUNK]
        if not np.isfinite(block).all():
            raise RawCountsError(f"{source}: contains NaN/inf")
        data_min = min(data_min, float(block.min()))
        deviation = np.abs(block - np.rint(block))
        worst = max(worst, float(deviation.max()))
        bad = deviation > 1e-3
        n_bad += int(bad.sum())
        if len(examples) < 3 and bad.any():
            examples.extend(block[bad][: 3 - len(examples)].tolist())
    if data_min < 0:
        raise RawCountsError(f"{source}: contains negative values (min={data_min:.3g}); not raw counts")
    if worst > 1e-3:
        frac = n_bad / data.size
        raise RawCountsError(
            f"{source}: {frac:.1%} of non-zero entries are non-integer (e.g. {np.round(examples, 4).tolist()}), "
            "so this looks log-normalised or scaled. PerturbCFM needs RAW UMI counts (the Negative Binomial "
            "likelihood is invalid otherwise). Point `data.counts_layer` at a raw-count layer, or rebuild the "
            "dataset from raw counts; do not fall back to log-normalised `.X`."
        )
    return csr


def _lognorm(counts: Union[sp.spmatrix, np.ndarray], libsize: np.ndarray, target_sum: float) -> Union[sp.csr_matrix, np.ndarray]:
    """``log1p(target_sum * x / library_size)``; sparsity-preserving because ``log1p(0) = 0``."""
    scale = (target_sum / np.maximum(libsize, 1.0)).astype(np.float32)
    if sp.issparse(counts):
        out = sp.diags(scale) @ counts.tocsr()
        out = sp.csr_matrix(out)
        out.data = np.log1p(out.data)
        return out
    return np.log1p(counts * scale[:, None]).astype(np.float32)


# =========================================================================== #
# 2. Perturbation labels
# =========================================================================== #
@dataclass(frozen=True)
class Perturbation:
    """A canonical (order-independent) set of ``(gene, modality_id)`` targets.

    ``key`` is unique per (gene set, modalities): ``"CEBPB+KLF1"``. A modality different from
    the dataset default is suffixed, e.g. ``"KLF1[i]"``.
    """

    targets: Tuple[Tuple[str, int], ...]
    key: str

    @property
    def genes(self) -> Tuple[str, ...]:
        return tuple(g for g, _ in self.targets)

    @property
    def n_targets(self) -> int:
        return len(self.targets)


class PerturbationParser:
    """Parse obs labels into `Perturbation` objects (``None`` means control)."""

    def __init__(
        self,
        control_labels: Sequence[str],
        separator: str = "+",
        default_modality: str = "CRISPRa",
        uppercase: bool = True,
    ) -> None:
        if default_modality not in MODALITIES:
            raise ValueError(f"default_modality must be one of {MODALITIES}")
        self.controls = {c.strip().lower() for c in control_labels}
        self.separator = separator
        self.default_modality = default_modality
        self.uppercase = uppercase

    def _modality(self, text: str) -> str:
        norm = text.strip().lower().replace("-", "").replace("_", "").replace(" ", "")
        if norm not in _MODALITY_ALIASES:
            raise ValueError(f"Unrecognised modality '{text}'. Use one of {MODALITIES}")
        return _MODALITY_ALIASES[norm]

    def parse(self, label: str, modality_label: Optional[str] = None) -> Optional[Perturbation]:
        tokens = [t.strip() for t in str(label).split(self.separator)]
        tokens = [t for t in tokens if t]
        mods: List[str]
        if modality_label is None or str(modality_label).strip().lower() in ("", "nan", "none"):
            mods = [self.default_modality] * len(tokens)
        else:
            parts = [self._modality(m) for m in str(modality_label).split(self.separator) if m.strip()]
            if len(parts) == 1:
                mods = parts * len(tokens)
            elif len(parts) == len(tokens):
                mods = parts
            else:
                raise ValueError(f"Modality '{modality_label}' does not align with perturbation '{label}'")
        chosen: Dict[str, str] = {}
        for tok, mod in zip(tokens, mods):
            if tok.lower() in self.controls:
                continue
            gene = tok.upper() if self.uppercase else tok
            chosen.setdefault(gene, mod)  # a gene named twice is kept once
        if not chosen:
            return None
        ordered = sorted(chosen.items())
        key = self.separator.join(g if m == self.default_modality else f"{g}[{_MODALITY_SHORT[m]}]" for g, m in ordered)
        return Perturbation(targets=tuple((g, MODALITIES.index(m)) for g, m in ordered), key=key)


# =========================================================================== #
# 3. Highly variable genes (train cells only)
# =========================================================================== #
def select_highly_variable_genes(
    counts: sp.csr_matrix,
    n_top: int,
    target_sum: float = 1e4,
    forced: Optional[Iterable[int]] = None,
    n_bins: int = 20,
    rows: Optional[np.ndarray] = None,
    chunk_rows: int = 4096,
    min_mean: float = 0.0,
) -> np.ndarray:
    """Seurat-style HVGs: bin genes by mean, z-score log-dispersion within each bin.

    Mirrors ``scanpy.pp.highly_variable_genes(flavor="seurat")`` without depending on scanpy
    (``seurat_v3`` would additionally need ``scikit-misc``). Only the cells you are allowed to look at
    (training cells) may enter: pass a matrix that contains only them, or pass the full matrix together
    with ``rows`` (the allowed row indices), which avoids copying the matrix. Statistics are accumulated over row
    chunks, so memory stays bounded for 100k-cell data. Returns sorted column indices: the top ``n_top`` genes
    united with ``forced`` (so the result may exceed ``n_top``).

    ``min_mean`` is the Seurat-style minimum-expression filter: only genes whose mean RAW UMI count per allowed cell is at
    least ``min_mean`` enter the ranking (and the mean-bins are formed among them). Without it, dispersion ranking on a
    33k-gene matrix is filled by barely-expressed genes whose dispersion is spuriously high (on Norman et al. 72% of a
    2000-gene panel had a control mean log-norm expression below 0.01). ``forced`` genes (perturbation targets) are always kept.
    """
    n_genes = counts.shape[1]
    row_index = np.arange(counts.shape[0], dtype=np.int64) if rows is None else np.asarray(rows, dtype=np.int64)
    n_cells = int(row_index.size)
    if n_cells == 0:
        raise ValueError("select_highly_variable_genes: no cells to estimate gene variability from")
    total = np.zeros(n_genes, dtype=np.float64)
    total_sq = np.zeros(n_genes, dtype=np.float64)
    raw_total = np.zeros(n_genes, dtype=np.float64)
    for start in range(0, n_cells, chunk_rows):
        block = counts[row_index[start : start + chunk_rows]]
        lib = np.asarray(block.sum(axis=1)).ravel()
        raw_total += np.asarray(block.sum(axis=0)).ravel()
        norm = sp.csr_matrix(sp.diags(target_sum / np.maximum(lib, 1.0)) @ block)
        total += np.asarray(norm.sum(axis=0)).ravel()
        total_sq += np.asarray(norm.multiply(norm).sum(axis=0)).ravel()
    mean = total / n_cells
    mean_sq = total_sq / n_cells
    var = np.maximum(mean_sq - mean**2, 0.0) * n_cells / max(n_cells - 1, 1)
    mean = np.where(mean == 0, 1e-12, mean)
    with np.errstate(divide="ignore", invalid="ignore"):
        disp = var / mean
        disp = np.where(disp == 0, np.nan, disp)
        log_disp = np.log(disp)
    eligible = (raw_total / n_cells) >= min_mean
    if min_mean > 0 and int(eligible.sum()) < n_top:
        logger.warning("only %d genes have mean raw count >= %g in the allowed cells (n_top_genes = %d): the panel will be smaller than requested", int(eligible.sum()), min_mean, n_top)
    frame = pd.DataFrame({"m": np.log1p(mean), "d": log_disp}).iloc[np.flatnonzero(eligible)].copy()
    frame["bin"] = pd.cut(frame["m"], n_bins)
    grouped = frame.groupby("bin", observed=True)["d"]
    z_eligible = ((frame["d"] - grouped.transform("mean")) / grouped.transform("std")).to_numpy()
    z = np.full(n_genes, -np.inf)
    z[np.flatnonzero(eligible)] = np.where(np.isfinite(z_eligible), z_eligible, -np.inf)
    top = np.argsort(-z, kind="stable")[: min(n_top, n_genes)]
    top = top[eligible[top]]  # an under-expressed gene may never fill a shortfall
    selected = set(top.tolist()) | set(int(i) for i in (forced or []))
    return np.array(sorted(selected), dtype=np.int64)


# =========================================================================== #
# 4. Leak-free multiplex prior graph
# =========================================================================== #
@dataclass
class PriorGraph:
    """Gene graph as plain tensors (no PyG dependency; PyG consumes ``edge_index`` directly).

    Node order: the ``n_measured`` expression genes first (node ``i`` == expression column ``i``),
    then perturbation targets that are not measured, then (optionally) prior-only genes.
    Edges are stored in both directions. ``edge_weight`` is the fused weight in [0, 1];
    ``edge_attr[:, s]`` is source ``source_names[s]``'s own weight (0 where that source has no edge).
    """

    genes: List[str]
    n_measured: int
    edge_index: torch.Tensor
    edge_weight: torch.Tensor
    edge_attr: torch.Tensor
    source_names: List[str]
    node_features: torch.Tensor
    basal_expr: torch.Tensor
    measured_mask: torch.Tensor
    stats: Dict[str, Any] = field(default_factory=dict)
    gene_to_idx: Dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.gene_to_idx = {g: i for i, g in enumerate(self.genes)}

    @property
    def n_nodes(self) -> int:
        return len(self.genes)

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "genes": self.genes,
                "n_measured": self.n_measured,
                "edge_index": self.edge_index,
                "edge_weight": self.edge_weight,
                "edge_attr": self.edge_attr,
                "source_names": self.source_names,
                "node_features": self.node_features,
                "basal_expr": self.basal_expr,
                "measured_mask": self.measured_mask,
                "stats": self.stats,
            },
            path,
        )

    @classmethod
    def load(cls, path: Union[str, Path]) -> "PriorGraph":
        return cls(**torch.load(path, map_location="cpu", weights_only=True))


def _open_text(path: Union[str, Path]):
    import gzip

    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def _topk_rows(matrix: np.ndarray, k: int, row_offset: int, min_value: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-row top-k entries of a dense block with value >= min_value (> 0)."""
    n_rows, n_cols = matrix.shape
    k = min(k, n_cols)
    if k <= 0:
        return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float32)
    if k < n_cols:
        idx = np.argpartition(-matrix, k - 1, axis=1)[:, :k]
    else:
        idx = np.tile(np.arange(n_cols), (n_rows, 1))
    vals = np.take_along_axis(matrix, idx, axis=1)
    rows = np.repeat(np.arange(n_rows, dtype=np.int64) + row_offset, k).reshape(n_rows, k)
    keep = (vals >= min_value) & (vals > 0)
    return rows[keep], idx[keep].astype(np.int64), vals[keep].astype(np.float32)


def _symmetric_csr(rows: np.ndarray, cols: np.ndarray, vals: np.ndarray, n: int) -> sp.csr_matrix:
    """Undirected csr from directed triples: duplicates -> max, mirrored, diagonal removed."""
    if rows.size == 0:
        return sp.csr_matrix((n, n), dtype=np.float32)
    frame = pd.DataFrame({"r": rows, "c": cols, "v": vals})
    frame = frame[frame["r"] != frame["c"]].groupby(["r", "c"], as_index=False)["v"].max()
    mat = sp.csr_matrix((frame["v"].to_numpy(np.float32), (frame["r"], frame["c"])), shape=(n, n))
    return mat.maximum(mat.T).tocsr()


class GenePriorGraphBuilder:
    """Fuse GO, STRING and training-control co-expression into one multiplex graph.

    Sources (each optional):
      * ``go``     - Jaccard similarity of GO-term sets (top-k per gene).
      * ``string`` - STRING combined score / 1000 above a confidence threshold.
      * ``coexpr`` - |correlation| of log-normalised expression across the TRAIN CONTROL cells
                     handed to :meth:`build` (the caller is responsible for passing only those;
                     correlation sign is discarded in the edge weight).
    """

    def __init__(self, cfg: GraphConfig, seed: int = 0, uppercase: bool = True) -> None:
        self.cfg = cfg
        self.seed = seed
        self.uppercase = uppercase

    def _norm(self, gene: str) -> str:
        gene = str(gene).strip()
        return gene.upper() if self.uppercase else gene

    # ---- loaders ---------------------------------------------------------
    def _load_go(self) -> Dict[str, set]:
        path = self.cfg.go_annotations_path
        if path is None:
            return {}
        gene_terms: Dict[str, set] = {}
        pairs: List[Tuple[str, str]] = []
        with _open_text(path) as fh:
            if str(path).replace(".gz", "").endswith(".gmt"):
                for line in fh:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 3:
                        continue
                    pairs.extend((self._norm(g), parts[0]) for g in parts[2:] if g.strip())
            else:
                first_data_line = True
                for line in fh:
                    if line.startswith("!"):
                        continue  # GAF comment / header
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 15:  # GAF 2.x: symbol=col 3, qualifier=col 4, GO id=col 5, aspect=col 9
                        if parts[8] == "P" and "NOT" not in parts[3]:  # biological process only, no negated annotations
                            pairs.append((self._norm(parts[2]), parts[4].strip()))
                        continue
                    if len(parts) < 2:
                        continue
                    if first_data_line:
                        first_data_line = False
                        if not parts[1].upper().startswith("GO"):
                            continue  # two-column TSV header
                    pairs.append((self._norm(parts[0]), parts[1].strip()))
        term_size: Dict[str, int] = {}
        for _, term in set(pairs):
            term_size[term] = term_size.get(term, 0) + 1
        lo, hi = self.cfg.go_term_min_genes, self.cfg.go_term_max_genes
        for gene, term in pairs:
            if lo <= term_size[term] <= hi:
                gene_terms.setdefault(gene, set()).add(term)
        return gene_terms

    def _load_string(self) -> Optional[pd.DataFrame]:
        links_path = self.cfg.string_links_path
        if links_path is None:
            return None
        # STRING's ".detailed"/".full" files carry 'combined_score' as the LAST column, so select by name.
        cols = list(pd.read_csv(links_path, sep=r"\s+", nrows=0).columns)
        if "combined_score" in cols:
            score_col = "combined_score"
        elif len(cols) == 3:
            score_col = cols[2]
        else:
            raise ValueError(f"{links_path}: {len(cols)} columns and none named 'combined_score'; cannot tell which is the score")
        frame = pd.read_csv(links_path, sep=r"\s+", usecols=[cols[0], cols[1], score_col], dtype={cols[0]: str, cols[1]: str})
        frame = frame.rename(columns={cols[0]: "a", cols[1]: "b", score_col: "score"})
        frame["score"] = pd.to_numeric(frame["score"], errors="coerce")
        frame = frame.dropna()
        scale = 1000.0 if frame["score"].max() > 1.0 else 1.0
        frame = frame[frame["score"] >= self.cfg.string_min_score / 1000.0 * scale]
        frame["w"] = (frame["score"] / scale).clip(0.0, 1.0)
        if self.cfg.string_info_path is not None:
            info = pd.read_csv(self.cfg.string_info_path, sep="\t", usecols=[0, 1], header=0, names=["pid", "name"], dtype=str)
            mapping = dict(zip(info["pid"], info["name"]))
            frame["a"] = frame["a"].map(mapping)
            frame["b"] = frame["b"].map(mapping)
            frame = frame.dropna(subset=["a", "b"])
        frame["a"] = frame["a"].map(self._norm)
        frame["b"] = frame["b"].map(self._norm)
        return frame[["a", "b", "w"]]

    # ---- per-source edge builders -----------------------------------------
    def _go_edges(self, vocab: Dict[str, int], gene_terms: Dict[str, set]) -> Tuple[sp.csr_matrix, Optional[sp.csr_matrix]]:
        n = len(vocab)
        terms = sorted({t for g in vocab if g in gene_terms for t in gene_terms[g]})
        if not terms:
            return sp.csr_matrix((n, n), dtype=np.float32), None
        t_idx = {t: i for i, t in enumerate(terms)}
        rows, cols = [], []
        for gene, i in vocab.items():
            for t in gene_terms.get(gene, ()):
                rows.append(i)
                cols.append(t_idx[t])
        membership = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n, len(terms)))
        size = np.asarray(membership.sum(axis=1)).ravel().astype(np.float32)
        membership_t = membership.T.tocsr()
        all_r, all_c, all_v = [], [], []
        chunk = 512
        for start in range(0, n, chunk):
            stop = min(n, start + chunk)
            inter = (membership[start:stop] @ membership_t).toarray()
            union = size[start:stop, None] + size[None, :] - inter
            jac = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
            jac[np.arange(stop - start), np.arange(start, stop)] = 0.0
            r, c, v = _topk_rows(jac, self.cfg.go_top_k, start, self.cfg.go_min_jaccard)
            all_r.append(r), all_c.append(c), all_v.append(v)
        mat = _symmetric_csr(np.concatenate(all_r), np.concatenate(all_c), np.concatenate(all_v), n)
        return mat, membership

    def _string_edges(self, vocab: Dict[str, int], frame: pd.DataFrame) -> sp.csr_matrix:
        n = len(vocab)
        ia = frame["a"].map(vocab)
        ib = frame["b"].map(vocab)
        ok = ia.notna() & ib.notna()
        return _symmetric_csr(
            ia[ok].to_numpy(np.int64), ib[ok].to_numpy(np.int64), frame.loc[ok, "w"].to_numpy(np.float32), n
        )

    def _coexpr_edges(self, ctrl_lognorm: sp.csr_matrix, n_nodes: int) -> Tuple[sp.csr_matrix, int]:
        n_cells, n_meas = ctrl_lognorm.shape
        rng = np.random.default_rng(self.seed)
        if n_cells > self.cfg.coexpr_max_cells:
            ctrl_lognorm = ctrl_lognorm[np.sort(rng.choice(n_cells, self.cfg.coexpr_max_cells, replace=False))]
            n_cells = ctrl_lognorm.shape[0]
        x = ctrl_lognorm.toarray().astype(np.float32)
        if self.cfg.coexpr_method == "spearman":
            from scipy.stats import rankdata

            x = rankdata(x, axis=0).astype(np.float32)
        x -= x.mean(axis=0, keepdims=True)
        std = x.std(axis=0, keepdims=True)
        z = np.divide(x, std, out=np.zeros_like(x), where=std > 1e-8)
        all_r, all_c, all_v = [], [], []
        chunk = 512
        for start in range(0, n_meas, chunk):
            stop = min(n_meas, start + chunk)
            corr = np.abs(z[:, start:stop].T @ z) / n_cells
            corr[np.arange(stop - start), np.arange(start, stop)] = 0.0
            r, c, v = _topk_rows(np.clip(corr, 0.0, 1.0), self.cfg.coexpr_top_k, start, self.cfg.coexpr_min_abs_corr)
            all_r.append(r), all_c.append(c), all_v.append(v)
        mat = _symmetric_csr(np.concatenate(all_r), np.concatenate(all_c), np.concatenate(all_v), n_nodes)
        return mat, n_cells

    # ---- node features -------------------------------------------------------
    @staticmethod
    def _standardise(block: np.ndarray) -> np.ndarray:
        mu = block.mean(axis=0, keepdims=True)
        sd = block.std(axis=0, keepdims=True)
        return np.divide(block - mu, sd, out=np.zeros_like(block), where=sd > 1e-12).astype(np.float32)

    def _spectral_features(self, weights: sp.csr_matrix, k: int) -> np.ndarray:
        """Smallest non-trivial eigenvectors of the normalised Laplacian (graph positional encoding).

        Eigenvector signs are arbitrary, so each column is flipped to make its largest-magnitude
        entry positive (deterministic, but still only defined up to the usual sign/rotation
        ambiguity for repeated eigenvalues).
        """
        n = weights.shape[0]
        out = np.zeros((n, k), dtype=np.float32)
        k_eff = min(k, n - 2)
        if k_eff <= 0 or weights.nnz == 0:
            return out
        deg = np.asarray(weights.sum(axis=1)).ravel()
        dinv = np.divide(1.0, np.sqrt(deg), out=np.zeros_like(deg, dtype=np.float64), where=deg > 0)
        d_mat = sp.diags(dinv)
        lap = (sp.eye(n, format="csr") - d_mat @ weights.astype(np.float64) @ d_mat).tocsc()
        try:
            if n <= 2500:
                vals, vecs = np.linalg.eigh(lap.toarray())
                vecs = vecs[:, 1 : k_eff + 1]
            else:
                v0 = np.random.default_rng(self.seed).standard_normal(n)
                vals, vecs = eigsh(lap, k=k_eff + 1, sigma=-1e-3, which="LM", v0=v0)
                vecs = vecs[:, np.argsort(vals)][:, 1:]
        except (ArpackError, np.linalg.LinAlgError) as exc:  # pragma: no cover - numerical edge case
            logger.warning("Spectral features skipped (%s)", exc)
            return out
        flip = np.sign(vecs[np.abs(vecs).argmax(axis=0), np.arange(vecs.shape[1])])
        flip[flip == 0] = 1.0
        out[:, : vecs.shape[1]] = self._standardise((vecs * flip).astype(np.float32))
        return out

    def _pathway_features(self, membership: Optional[sp.csr_matrix], k: int, n: int) -> np.ndarray:
        out = np.zeros((n, k), dtype=np.float32)
        if membership is None or k == 0 or min(membership.shape) < 2:
            return out
        k_eff = min(k, membership.shape[1] - 1, n - 1)
        if k_eff < 1:
            return out
        emb = TruncatedSVD(n_components=k_eff, random_state=self.seed).fit_transform(membership)
        out[:, :k_eff] = self._standardise(emb.astype(np.float32))
        return out

    # ---- public --------------------------------------------------------------
    def build(
        self,
        measured_genes: Sequence[str],
        target_genes: Iterable[str],
        ctrl_lognorm: Optional[sp.csr_matrix],
    ) -> PriorGraph:
        """Build the graph.

        Args:
            measured_genes: expression columns, in column order (become nodes ``0..G-1``).
            target_genes: every perturbation target of the dataset (train, val AND test names:
                a gene must be embeddable to be predicted; this uses names only, never responses).
            ctrl_lognorm: (cells x G) log-normalised expression of **training control cells only**.
        """
        cfg = self.cfg
        measured = [self._norm(g) for g in measured_genes]
        go_terms = self._load_go()
        string_frame = self._load_string()

        extras = sorted({self._norm(g) for g in target_genes} - set(measured))
        if cfg.include_prior_only_genes:
            prior_genes = set(go_terms)
            if string_frame is not None:
                prior_genes |= set(string_frame["a"]) | set(string_frame["b"])
            extras += sorted(prior_genes - set(measured) - set(extras))
        genes = measured + extras
        vocab = {g: i for i, g in enumerate(genes)}
        n = len(genes)

        sources: Dict[str, sp.csr_matrix] = {}
        weights: Dict[str, float] = {}
        membership = None
        if cfg.go_annotations_path is not None:
            sources["go"], membership = self._go_edges(vocab, go_terms)
            weights["go"] = cfg.go_weight
        if string_frame is not None:
            sources["string"] = self._string_edges(vocab, string_frame)
            weights["string"] = cfg.string_weight
        n_coexpr_cells = 0
        if cfg.use_coexpression:
            if ctrl_lognorm is None or ctrl_lognorm.shape[1] != len(measured):
                raise ValueError("co-expression needs `ctrl_lognorm` with one column per measured gene")
            sources["coexpr"], n_coexpr_cells = self._coexpr_edges(ctrl_lognorm, n)
            weights["coexpr"] = cfg.coexpr_weight
        if not sources:
            logger.warning("Prior graph has no sources: the perturbation encoder will see an edgeless graph.")
        # Guard against silently empty layers (wrong gene namespace, GAF/STRING format mix-ups, stale paths).
        coverage: Dict[str, float] = {}
        for name, mat in sources.items():
            coverage[name] = float((np.diff(mat.indptr) > 0).mean()) if mat.nnz else 0.0
            if mat.nnz == 0:
                raise ValueError(
                    f"Prior-graph source '{name}' is configured but produced 0 edges among the {n} graph genes. "
                    "Check gene-symbol namespace/case (data.uppercase_genes), file format and thresholds, and that the "
                    "paths do not point at files from a different dataset."
                )
            if coverage[name] < 0.2:
                logger.warning("Prior-graph source '%s' touches only %.0f%% of graph genes: check the gene namespace.", name, 100 * coverage[name])

        total_w = sum(weights.values())
        if sources and total_w <= 0:
            raise ValueError("graph source weights sum to zero")
        fused = sp.csr_matrix((n, n), dtype=np.float32)
        for name, mat in sources.items():
            fused = fused + mat * (weights[name] / total_w)
        fused.eliminate_zeros()
        coo = fused.tocoo()
        rows, cols = coo.row.astype(np.int64), coo.col.astype(np.int64)
        names = list(sources)
        attr = (
            np.stack([np.asarray(sources[s][rows, cols]).ravel() for s in names], axis=1).astype(np.float32)
            if names and rows.size
            else np.zeros((rows.size, len(names)), np.float32)
        )

        features = np.concatenate(
            [self._spectral_features(fused, cfg.spectral_dim), self._pathway_features(membership, cfg.pathway_dim, n)], axis=1
        )

        basal = np.zeros(n, dtype=np.float32)
        if ctrl_lognorm is not None:
            basal[: len(measured)] = np.asarray(ctrl_lognorm.mean(axis=0)).ravel()
        measured_mask = np.zeros(n, dtype=bool)
        measured_mask[: len(measured)] = True

        degree = np.bincount(rows, minlength=n)
        target_idx = np.array([vocab[self._norm(g)] for g in set(target_genes)], dtype=np.int64)
        stats = {
            "n_nodes": n,
            "n_measured": len(measured),
            "n_directed_edges": int(rows.size),
            "undirected_edges_per_source": {k: int(v.nnz // 2) for k, v in sources.items()},
            "gene_coverage_per_source": {k: round(v, 3) for k, v in coverage.items()},
            "n_isolated_nodes": int((degree == 0).sum()),
            "frac_targets_with_edge": float((degree[target_idx] > 0).mean()) if target_idx.size else float("nan"),
            "coexpr_n_cells": int(n_coexpr_cells),
        }
        return PriorGraph(
            genes=genes,
            n_measured=len(measured),
            edge_index=torch.from_numpy(np.stack([rows, cols])) if rows.size else torch.zeros((2, 0), dtype=torch.long),
            edge_weight=torch.from_numpy(np.asarray(coo.data, dtype=np.float32)),
            edge_attr=torch.from_numpy(attr),
            source_names=names,
            node_features=torch.from_numpy(features),
            basal_expr=torch.from_numpy(basal),
            measured_mask=torch.from_numpy(measured_mask),
            stats=stats,
        )


# =========================================================================== #
# 5. OOD splits
# =========================================================================== #
@dataclass
class SplitResult:
    """Perturbation-level split. ``subgroup`` is DERIVED from the final assignment, never drawn
    independently, so a combination can never be labelled ``combo_seen2`` while one of its
    singletons is held out."""

    assignment: Dict[str, str]  # perturbation key -> train | val | test
    subgroup: Dict[str, str]  # key -> train | unseen_single | combo_seen0/1/2 (| combo_seenN for k>2)
    test_genes: List[str]
    val_genes: List[str]

    def keys(self, split: str) -> List[str]:
        return sorted(k for k, s in self.assignment.items() if s == split)

    def counts(self) -> Dict[str, Dict[str, int]]:
        out: Dict[str, Dict[str, int]] = {s: {} for s in SPLIT_NAMES}
        for key, split in self.assignment.items():
            sub = self.subgroup[key]
            out[split][sub] = out[split].get(sub, 0) + 1
        return out

    def to_json(self, path: Union[str, Path]) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(
                {"assignment": self.assignment, "subgroup": self.subgroup, "test_genes": self.test_genes, "val_genes": self.val_genes},
                fh,
                indent=1,
                sort_keys=True,
            )

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "SplitResult":
        with open(path, "r", encoding="utf-8") as fh:
            return cls(**json.load(fh))


class PerturbSplitManager:
    """Gene-level OOD splitter (Replogle/Adamson ``unseen_single`` and Norman ``combo_seenN``).

    Algorithm
    ---------
    1. ``S`` = genes that have a singleton perturbation. Draw held-out test genes ``H`` and
       validation genes ``H_v`` (disjoint) from ``S``.
    2. Singletons of ``H`` -> test (``unseen_single``); singletons of ``H_v`` -> val.
    3. ``strict_unseen_genes``: every combination containing a gene of ``H`` goes to test (else, one
       of ``H_v`` goes to val). Otherwise the "unseen" gene would still be learnable from training
       combinations.
    4. Remaining combinations are "free": a random fraction goes to test / val, the rest trains.
    5. Subgroups are derived: ``combo_seenN`` where N = how many of the combination's genes have
       their singleton in TRAIN. Genes without any singleton count as unseen (N excludes them).

    Test is drawn first, so val is disjoint from test by construction.
    """

    def __init__(self, cfg: SplitConfig, seed: int) -> None:
        self.cfg = cfg
        self.seed = seed if cfg.seed is None else cfg.seed

    @staticmethod
    def _n_hold(n: int, frac: float) -> int:
        return 0 if frac <= 0 or n == 0 else max(1, int(round(frac * n)))

    def split(self, perturbations: Sequence[Perturbation]) -> SplitResult:
        cfg = self.cfg
        rng = np.random.default_rng(self.seed)
        perts = sorted(perturbations, key=lambda p: p.key)
        gene_singles: Dict[str, List[str]] = {}
        for p in perts:
            if p.n_targets == 1:
                gene_singles.setdefault(p.genes[0], []).append(p.key)
        singleton_genes = sorted(gene_singles)

        n_test = self._n_hold(len(singleton_genes), cfg.unseen_gene_frac)
        n_val = self._n_hold(len(singleton_genes), cfg.val_gene_frac)
        if n_test + n_val > max(len(singleton_genes) - 1, 0):
            raise ValueError(
                f"Only {len(singleton_genes)} singleton-perturbed genes: cannot hold out {n_test} (test) + {n_val} (val) "
                "and keep at least one for training. Lower split.unseen_gene_frac / val_gene_frac."
            )
        test_genes = set(rng.choice(singleton_genes, size=n_test, replace=False).tolist()) if n_test else set()
        rest = [g for g in singleton_genes if g not in test_genes]
        val_genes = set(rng.choice(rest, size=n_val, replace=False).tolist()) if n_val else set()

        assignment: Dict[str, str] = {}
        free_combos: List[str] = []
        for p in perts:
            genes = set(p.genes)
            if p.n_targets == 1:
                g = p.genes[0]
                assignment[p.key] = "test" if g in test_genes else "val" if g in val_genes else "train"
            elif cfg.strict_unseen_genes and genes & test_genes:
                assignment[p.key] = "test"
            elif cfg.strict_unseen_genes and genes & val_genes:
                assignment[p.key] = "val"
            else:
                free_combos.append(p.key)
        order = [free_combos[i] for i in rng.permutation(len(free_combos))]
        n_ct = int(round(cfg.test_combo_frac * len(order)))
        n_cv = int(round(cfg.val_combo_frac * len(order)))
        for i, key in enumerate(order):
            assignment[key] = "test" if i < n_ct else "val" if i < n_ct + n_cv else "train"

        train_singleton_genes = {g for g, keys in gene_singles.items() if any(assignment[k] == "train" for k in keys)}
        subgroup: Dict[str, str] = {}
        for p in perts:
            if assignment[p.key] == "train":
                subgroup[p.key] = "train"
            elif p.n_targets == 1:
                subgroup[p.key] = "unseen_single"
            else:
                subgroup[p.key] = f"combo_seen{sum(g in train_singleton_genes for g in p.genes)}"

        if not any(s == "train" for s in assignment.values()):
            raise ValueError("Split left no training perturbations; relax the split fractions.")
        return SplitResult(assignment, subgroup, sorted(test_genes), sorted(val_genes))

    def split_controls(self, context_codes: np.ndarray) -> np.ndarray:
        """Assign control cells to train(0)/val(1)/test(2), stratified by context."""
        rng = np.random.default_rng(self.seed + 1)
        out = np.zeros(context_codes.shape[0], dtype=np.int8)
        _, f_val, f_test = self.cfg.control_fractions
        for ctx in np.unique(context_codes):
            idx = np.flatnonzero(context_codes == ctx)
            idx = idx[rng.permutation(idx.size)]
            n_val = int(round(f_val * idx.size))
            n_test = int(round(f_test * idx.size))
            n_val, n_test = min(n_val, idx.size - 1), min(n_test, max(idx.size - 1 - n_val, 0))
            out[idx[:n_val]] = 1
            out[idx[n_val : n_val + n_test]] = 2
        return out


# =========================================================================== #
# 6. Storage, datasets, sampler, collator
# =========================================================================== #
@dataclass
class PerturbationTable:
    """Per-perturbation tensors the perturbation encoder consumes (indexed by ``pert_id``)."""

    perturbations: List[Perturbation]
    node_index: torch.Tensor  # (P, K) graph node of each target (0-padded)
    modality: torch.Tensor  # (P, K) modality id (0-padded)
    mask: torch.Tensor  # (P, K) bool, True where a real target exists
    split: List[str]
    subgroup: List[str]
    n_cells: np.ndarray
    key_to_id: Dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.key_to_id = {p.key: i for i, p in enumerate(self.perturbations)}

    @classmethod
    def build(
        cls,
        perturbations: Sequence[Perturbation],
        gene_to_node: Mapping[str, int],
        split: SplitResult,
        n_cells: np.ndarray,
    ) -> "PerturbationTable":
        k_max = max(p.n_targets for p in perturbations)
        node = torch.zeros(len(perturbations), k_max, dtype=torch.long)
        mod = torch.zeros_like(node)
        mask = torch.zeros(len(perturbations), k_max, dtype=torch.bool)
        for i, p in enumerate(perturbations):
            for j, (gene, m) in enumerate(p.targets):
                node[i, j], mod[i, j], mask[i, j] = gene_to_node[gene], m, True
        return cls(
            list(perturbations),
            node,
            mod,
            mask,
            [split.assignment[p.key] for p in perturbations],
            [split.subgroup[p.key] for p in perturbations],
            np.asarray(n_cells),
        )

    @property
    def keys(self) -> List[str]:
        return [p.key for p in self.perturbations]

    @property
    def max_targets(self) -> int:
        return int(self.node_index.shape[1])

    def lookup(self, pert_ids: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {
            "pert_id": pert_ids,
            "pert_nodes": self.node_index[pert_ids],
            "pert_modality": self.modality[pert_ids],
            "pert_mask": self.mask[pert_ids],
        }


@dataclass
class CellStore:
    """Immutable per-cell arrays shared by the three split datasets."""

    counts: sp.csr_matrix  # (N, G) float32 raw counts, selected genes
    libsize: np.ndarray  # (N,) float32, sum over the SAME G genes the decoder softmax spans
    context: np.ndarray  # (N,) int64
    pert_id: np.ndarray  # (N,) int64, -1 = control
    split: np.ndarray  # (N,) int8 index into SPLIT_NAMES
    target_sum: float


@dataclass
class ConditionStat:
    """Mean / variance (ddof=1) of log-normalised expression for one (context, perturbation)."""

    mean: np.ndarray
    var: np.ndarray
    n: int


def _moments(x: sp.csr_matrix) -> ConditionStat:
    n = x.shape[0]
    mean = np.asarray(x.mean(axis=0)).ravel().astype(np.float64)
    sq = np.asarray(x.multiply(x).mean(axis=0)).ravel().astype(np.float64)
    var = np.maximum(sq - mean**2, 0.0) * n / (n - 1) if n > 1 else np.zeros_like(mean)
    return ConditionStat(mean.astype(np.float32), var.astype(np.float32), int(n))


class PerturbSeqDataset(Dataset):
    """Map-style dataset over the cells of one split (controls and perturbed cells).

    ``__getitems__`` densifies a whole batch with one sparse row-slice (PyTorch's fetcher calls
    it when present), which is far faster than densifying cell by cell.
    """

    def __init__(self, store: CellStore, table: PerturbationTable, split_name: str, rows: np.ndarray) -> None:
        self.store = store
        self.table = table
        self.split_name = split_name
        self.rows = np.asarray(rows, dtype=np.int64)
        self.pert_id = store.pert_id[self.rows]
        self.context = store.context[self.rows]

    def __len__(self) -> int:
        return int(self.rows.size)

    @property
    def n_genes(self) -> int:
        return int(self.store.counts.shape[1])

    # ---- batch assembly ----------------------------------------------------
    def _dense(self, global_rows: np.ndarray) -> Dict[str, torch.Tensor]:
        counts = self.store.counts[global_rows].toarray()
        lib = self.store.libsize[global_rows]
        return {
            "counts": torch.from_numpy(counts),
            "lognorm": torch.from_numpy(_lognorm(counts, lib, self.store.target_sum)),
            "libsize": torch.from_numpy(lib.astype(np.float32)),
            "context": torch.from_numpy(self.store.context[global_rows]),
            "pert_id": torch.from_numpy(self.store.pert_id[global_rows]),
            "is_control": torch.from_numpy(self.store.pert_id[global_rows] < 0),
        }

    def get_cells(self, positions: Sequence[int]) -> Dict[str, torch.Tensor]:
        """Dense batch dict for dataset-local ``positions`` (use for evaluation)."""
        return self._dense(self.rows[np.asarray(positions, dtype=np.int64)])

    def __getitems__(self, positions: Sequence[int]) -> List[Dict[str, torch.Tensor]]:
        batch = self.get_cells(positions)
        return [{k: v[i] for k, v in batch.items()} for i in range(len(positions))]

    def __getitem__(self, position: int) -> Dict[str, torch.Tensor]:
        return self.__getitems__([position])[0]

    # ---- grouping ------------------------------------------------------------
    def group_indices(self) -> Dict[Tuple[int, int], np.ndarray]:
        """(context, pert_id) -> local positions of perturbed cells."""
        pert_pos = np.flatnonzero(self.pert_id >= 0)
        keys = np.stack([self.context[pert_pos], self.pert_id[pert_pos]], axis=1)
        out: Dict[Tuple[int, int], np.ndarray] = {}
        if keys.size == 0:
            return out
        uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
        inverse = inverse.ravel()
        for g, (ctx, pid) in enumerate(uniq):
            out[(int(ctx), int(pid))] = pert_pos[inverse == g]
        return out

    def control_indices(self) -> Dict[int, np.ndarray]:
        """context -> local positions of control cells."""
        ctrl_pos = np.flatnonzero(self.pert_id < 0)
        return {int(c): ctrl_pos[self.context[ctrl_pos] == c] for c in np.unique(self.context[ctrl_pos])}

    def get_condition(self, pert_id: int, context: Optional[int] = None) -> Dict[str, torch.Tensor]:
        mask = self.pert_id == pert_id
        if context is not None:
            mask &= self.context == context
        return self.get_cells(np.flatnonzero(mask))

    def get_controls(self, context: Optional[int] = None) -> Dict[str, torch.Tensor]:
        mask = self.pert_id < 0
        if context is not None:
            mask &= self.context == context
        return self.get_cells(np.flatnonzero(mask))

    def condition_table(self) -> pd.DataFrame:
        """One row per (context, perturbation) with cell counts and split/subgroup labels."""
        rows = []
        for (ctx, pid), pos in sorted(self.group_indices().items()):
            rows.append(
                {
                    "context": ctx,
                    "pert_id": pid,
                    "perturbation": self.table.perturbations[pid].key,
                    "split": self.split_name,
                    "subgroup": self.table.subgroup[pid],
                    "n_cells": int(pos.size),
                }
            )
        return pd.DataFrame(rows, columns=["context", "pert_id", "perturbation", "split", "subgroup", "n_cells"])

    def condition_stats(self) -> Dict[Tuple[int, int], ConditionStat]:
        """Log-normalised mean/variance per (context, pert_id); controls use ``pert_id = -1``.

        These are the ingredients of the noise-scaled fold-change metric (``s^2_{p,g}``, ``N_p``).
        """
        out: Dict[Tuple[int, int], ConditionStat] = {}
        groups: Dict[Tuple[int, int], np.ndarray] = dict(self.group_indices())
        for ctx, pos in self.control_indices().items():
            groups[(ctx, -1)] = pos
        for key, pos in groups.items():
            grows = self.rows[pos]
            out[key] = _moments(_lognorm(self.store.counts[grows], self.store.libsize[grows], self.store.target_sum))
        return out


class ContextStratifiedSampler(Sampler):
    """Yield index batches made of ``P`` groups; each group = ``B`` perturbed + ``B`` control cells
    of ONE perturbation in ONE context (controls come from the same context and the same split).

    Batch layout (flat list of dataset positions)::

        [pert_cells_g0 (B), ctrl_cells_g0 (B), pert_cells_g1 (B), ctrl_cells_g1 (B), ...]

    Groups are sampled uniformly per epoch (each perturbation counts once regardless of its
    cell number, matching per-perturbation evaluation). Cells are drawn without replacement
    when a group has >= B cells and with replacement otherwise (so tiny groups repeat cells).
    ``shuffle=False`` (validation) re-seeds identically every epoch -> identical batches.
    ``num_batches`` defines the epoch length explicitly (cycling reshuffled groups).
    """

    def __init__(
        self,
        dataset: PerturbSeqDataset,
        perts_per_batch: int,
        cells_per_pert: int,
        *,
        seed: int = 0,
        min_cells_per_group: int = 8,
        shuffle: bool = True,
        drop_last: bool = True,
        num_batches: Optional[int] = None,
    ) -> None:
        groups = dataset.group_indices()
        controls = dataset.control_indices()
        self.groups: List[Tuple[int, int, np.ndarray, np.ndarray]] = []
        skipped = 0
        for (ctx, pid), pos in sorted(groups.items()):
            ctrl = controls.get(ctx)
            if len(pos) >= min_cells_per_group and ctrl is not None and len(ctrl) >= 2:
                self.groups.append((ctx, pid, pos, ctrl))
            else:
                skipped += 1
        if skipped:
            logger.info("[%s] sampler skipped %d (context, perturbation) groups (too few cells or no controls)", dataset.split_name, skipped)
        if not self.groups:
            raise ValueError(f"No usable (context, perturbation) groups in split '{dataset.split_name}'")
        self.p = min(perts_per_batch, len(self.groups))
        self.b = cells_per_pert
        self.seed = seed
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.num_batches = num_batches
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        if self.num_batches is not None:
            return self.num_batches
        n = len(self.groups)
        return n // self.p if self.drop_last else math.ceil(n / self.p)

    def __iter__(self) -> Iterator[List[int]]:
        rng = np.random.default_rng([self.seed, self.epoch] if self.shuffle else [self.seed])
        n_groups = len(self.groups)
        n_batches = len(self)
        if self.num_batches is not None:
            total = n_batches * self.p
        else:
            total = (n_groups // self.p) * self.p if self.drop_last else n_groups
        order: List[int] = []
        while len(order) < total:
            order.extend((rng.permutation(n_groups) if self.shuffle else np.arange(n_groups)).tolist())
        order = order[:total]
        for b in range(n_batches):
            batch: List[int] = []
            for gi in order[b * self.p : (b + 1) * self.p]:
                _, _, pert_pos, ctrl_pos = self.groups[gi]
                batch.extend(rng.choice(pert_pos, self.b, replace=len(pert_pos) < self.b).tolist())
                batch.extend(rng.choice(ctrl_pos, self.b, replace=len(ctrl_pos) < self.b).tolist())
            yield batch


class FlowBatchCollator:
    """Turn the flat layout produced by `ContextStratifiedSampler` into group tensors.

    Output (P groups, B cells per side, G genes, K = max targets):
        ``{ctrl,pert}_{counts,lognorm}`` (P, B, G), ``{ctrl,pert}_libsize`` (P, B),
        ``context`` (P,), ``pert_id`` (P,), ``pert_nodes`` / ``pert_modality`` / ``pert_mask`` (P, K).
    A plain, picklable class (not a lambda) so it survives Windows ``spawn`` workers.
    """

    def __init__(self, cells_per_pert: int, table: PerturbationTable) -> None:
        self.b = cells_per_pert
        self.table = table

    def __call__(self, samples: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        b, n = self.b, len(samples)
        if n % (2 * b) != 0:
            raise ValueError(f"Batch of {n} cells is not a multiple of 2*cells_per_pert={2 * b}")
        p = n // (2 * b)
        stacked = {k: torch.stack([s[k] for s in samples]) for k in samples[0]}
        grouped = {k: v.reshape(p, 2, b, *v.shape[1:]) for k, v in stacked.items()}
        if grouped["is_control"][:, 0].any() or not grouped["is_control"][:, 1].all():
            raise RuntimeError("Collator layout violated: expected [perturbed(B), control(B)] per group")
        pid = grouped["pert_id"][:, 0]
        ctx = grouped["context"]
        if not (pid == pid[:, :1]).all() or not (ctx == ctx[:, :1, :1]).all():
            raise RuntimeError("Collator invariant violated: a group mixes perturbations or contexts")
        batch: Dict[str, torch.Tensor] = {"context": ctx[:, 0, 0]}
        for side, idx in (("pert", 0), ("ctrl", 1)):
            for name in ("counts", "lognorm", "libsize"):
                batch[f"{side}_{name}"] = grouped[name][:, idx]
        batch.update(self.table.lookup(pid[:, 0]))
        return batch


# =========================================================================== #
# 7. Data module
# =========================================================================== #
def _file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


class PerturbSeqDataModule:
    """Owns the whole pipeline; call :meth:`setup` once, then ask for loaders.

    After ``setup()``: ``gene_names``, ``n_genes``, ``context_names``, ``n_contexts``, ``graph``
    (`PriorGraph`), ``table`` (`PerturbationTable`), ``split_result`` (`SplitResult`) and
    ``datasets`` (``{"train","val","test"}`` -> `PerturbSeqDataset`).
    """

    def __init__(self, cfg: DataConfig, seed: int = 0) -> None:
        self.cfg = cfg
        self.seed = seed
        self._ready = False

    # ------------------------------------------------------------------ setup
    def setup(self) -> "PerturbSeqDataModule":
        cfg = self.cfg
        path = Path(cfg.h5ad_path)
        if not path.exists():
            # Only ever synthesise data under a name that says so: a typo in a REAL-data path must fail,
            # not silently train on simulated cells.
            if not cfg.synthetic.generate_if_missing or "synthetic" not in path.name.lower():
                raise FileNotFoundError(
                    f"{path} does not exist. (Synthetic data is only auto-generated when the file name contains "
                    "'synthetic' and data.synthetic.generate_if_missing is true.)"
                )
            if cfg.modality_key is None and cfg.synthetic.modality != cfg.default_modality:
                logger.warning("synthetic.modality (%s) != data.default_modality (%s)", cfg.synthetic.modality, cfg.default_modality)
            logger.warning("%s not found: generating SYNTHETIC smoke-test data (results are not biological).", path)
            make_synthetic_perturbseq(
                cfg.synthetic,
                self.seed,
                out_path=path,
                go_path=cfg.graph.go_annotations_path,
                string_links_path=cfg.graph.string_links_path,
                string_info_path=cfg.graph.string_info_path,
                perturbation_key=cfg.perturbation_key,
                context_key=cfg.context_key[0] if cfg.context_key else "cell_line",
                counts_layer=cfg.counts_layer or "counts",
                control_label=cfg.control_labels[0],
                separator=cfg.combo_separator,
                modality_key=cfg.modality_key,
            )
        self.h5ad_path = path

        # ---- 1. load + raw-count gate ---------------------------------------
        adata = ad.read_h5ad(path)
        self.is_synthetic = "synthetic" in adata.uns
        if self.is_synthetic:
            logger.warning("*** %s is SYNTHETIC smoke-test data: do not report any metric from this run as biology. ***", path.name)
        if cfg.counts_layer is not None and cfg.counts_layer not in adata.layers:
            raise KeyError(f"layer '{cfg.counts_layer}' not in {path.name}; available layers: {list(adata.layers.keys())}")
        raw = adata.layers[cfg.counts_layer] if cfg.counts_layer is not None else adata.X
        counts = validate_raw_counts(raw, f"{path.name}[{cfg.counts_layer or 'X'}]")
        symbols = adata.var[cfg.gene_name_key] if cfg.gene_name_key else adata.var_names
        names = [str(s).strip().upper() if cfg.uppercase_genes else str(s).strip() for s in symbols]
        first = ~pd.Index(names).duplicated()
        if not first.all():
            logger.warning("Dropping %d duplicated gene symbols (keeping first occurrence)", int((~first).sum()))
            counts = counts[:, np.flatnonzero(first)]
            names = [n for n, f in zip(names, first) if f]

        for col in [cfg.perturbation_key, *cfg.context_key, *([cfg.modality_key] if cfg.modality_key else [])]:
            if col not in adata.obs:
                raise KeyError(f"obs column '{col}' missing; available: {list(adata.obs.columns)}")
        obs = adata.obs
        labels = obs[cfg.perturbation_key]
        valid = labels.notna().to_numpy()
        if not valid.all():
            logger.warning("Dropping %d cells with missing perturbation labels", int((~valid).sum()))
        mod_series = obs[cfg.modality_key].astype(str) if cfg.modality_key else pd.Series("", index=obs.index)
        label_codes, uniq = pd.factorize(labels.astype(str) + "\x1f" + mod_series)
        context_text = (obs[cfg.context_key].astype(str).agg("|".join, axis=1) if cfg.context_key else pd.Series("all", index=obs.index))
        del adata

        # ---- 2. parse labels ----------------------------------------------------
        parser = PerturbationParser(cfg.control_labels, cfg.combo_separator, cfg.default_modality, cfg.uppercase_genes)
        parsed: List[Optional[Perturbation]] = []
        for text in uniq:
            label, mod = text.split("\x1f")
            parsed.append(parser.parse(label, mod or None))
        cell_pert = np.array([parsed[c] for c in label_codes], dtype=object)
        cell_key = np.array(["" if p is None else p.key for p in cell_pert], dtype=object)

        # ---- 3. min cells per perturbation -------------------------------------
        key_counts = pd.Series(cell_key[valid & (cell_key != "")]).value_counts()
        too_small = set(key_counts[key_counts < cfg.min_cells_per_perturbation].index)
        if too_small:
            logger.info("Dropping %d perturbations with < %d cells", len(too_small), cfg.min_cells_per_perturbation)
        keep = valid & ~np.isin(cell_key, list(too_small))
        total_umi = np.asarray(counts.sum(axis=1)).ravel()
        keep &= total_umi > 0
        if not keep.all():  # row-indexing copies the whole matrix: skip it when no cell is dropped
            counts = counts[np.flatnonzero(keep)]
        cell_pert, cell_key = cell_pert[keep], cell_key[keep]
        context_text = context_text[keep]

        kept_perts = {p.key: p for p in cell_pert if p is not None}
        pert_list = [kept_perts[k] for k in sorted(kept_perts)]
        key_to_id = {p.key: i for i, p in enumerate(pert_list)}
        pert_id = np.array([key_to_id.get(k, -1) for k in cell_key], dtype=np.int64)
        context_names = sorted(context_text.unique().tolist())
        context = pd.Categorical(context_text, categories=context_names).codes.astype(np.int64)
        n_cells = counts.shape[0]
        if (pert_id < 0).sum() == 0:
            raise ValueError("No control cells found; check data.control_labels / data.perturbation_key")

        # ---- 4. split (identities only; no expression is touched) --------------------
        manager = PerturbSplitManager(cfg.split, self.seed)
        split_result = manager.split(pert_list)
        split_codes = np.zeros(n_cells, dtype=np.int8)
        pert_split = np.array([SPLIT_NAMES.index(split_result.assignment[p.key]) for p in pert_list], dtype=np.int8)
        is_ctrl = pert_id < 0
        split_codes[~is_ctrl] = pert_split[pert_id[~is_ctrl]]
        split_codes[is_ctrl] = manager.split_controls(context[is_ctrl])

        used_contexts = np.unique(context[~is_ctrl])
        for ctx in used_contexts:
            n_train_ctrl = int(((context == ctx) & is_ctrl & (split_codes == 0)).sum())
            if n_train_ctrl < cfg.min_train_controls_per_context:
                raise ValueError(
                    f"Context '{context_names[ctx]}' has only {n_train_ctrl} training control cells "
                    f"(< data.min_train_controls_per_context={cfg.min_train_controls_per_context})"
                )

        # ---- 5. HVGs from TRAIN cells only; targets always kept ----------------------
        name_to_col = {n: i for i, n in enumerate(names)}
        all_targets = sorted({g for p in pert_list for g in p.genes})
        forced = [name_to_col[g] for g in all_targets if g in name_to_col]
        if cfg.n_top_genes is None:
            selected = np.arange(counts.shape[1])
        else:
            pool = (split_codes == 0) & (is_ctrl if cfg.hvg_cells == "train_controls" else True)
            selected = select_highly_variable_genes(counts, cfg.n_top_genes, cfg.target_sum, forced, rows=np.flatnonzero(pool), min_mean=cfg.hvg_min_mean)
        counts = counts[:, selected].tocsr()
        genes = [names[i] for i in selected]
        missing_targets = [g for g in all_targets if g not in set(genes)]
        if missing_targets:
            logger.info("%d perturbation targets are not measured (node-only in the graph): %s ...", len(missing_targets), missing_targets[:5])

        libsize = np.asarray(counts.sum(axis=1)).ravel().astype(np.float32)  # over the SAME G genes as the decoder softmax
        alive = libsize > 0
        if not alive.all():
            logger.warning("Dropping %d cells with zero counts over the selected genes", int((~alive).sum()))
            idx = np.flatnonzero(alive)
            counts, libsize, context, pert_id, split_codes = counts[idx], libsize[idx], context[idx], pert_id[idx], split_codes[idx]
            is_ctrl = pert_id < 0

        # ---- 6. prior graph (train controls only) ------------------------------------
        train_ctrl_rows = np.flatnonzero(is_ctrl & (split_codes == 0))
        ctrl_lognorm = _lognorm(counts[train_ctrl_rows], libsize[train_ctrl_rows], cfg.target_sum)
        builder = GenePriorGraphBuilder(cfg.graph, seed=self.seed, uppercase=cfg.uppercase_genes)
        graph = builder.build(genes, all_targets, ctrl_lognorm)

        # ---- 7. assemble --------------------------------------------------------------
        per_pert_cells = np.bincount(pert_id[pert_id >= 0], minlength=len(pert_list))
        table = PerturbationTable.build(pert_list, graph.gene_to_idx, split_result, per_pert_cells)
        store = CellStore(counts, libsize, context, pert_id, split_codes, cfg.target_sum)
        self.datasets = {name: PerturbSeqDataset(store, table, name, np.flatnonzero(split_codes == i)) for i, name in enumerate(SPLIT_NAMES)}
        self.store, self.table, self.graph, self.split_result = store, table, graph, split_result
        self.gene_names, self.context_names = genes, context_names
        self._ready = True
        self._log_summary()
        return self

    # ------------------------------------------------------------- properties
    def _check(self) -> None:
        if not self._ready:
            raise RuntimeError("call setup() first")

    @property
    def n_genes(self) -> int:
        self._check()
        return len(self.gene_names)

    @property
    def n_contexts(self) -> int:
        self._check()
        return len(self.context_names)

    @property
    def dims(self) -> Dict[str, int]:
        """Everything model.py needs to size its layers."""
        self._check()
        return {
            "n_genes": self.n_genes,
            "n_contexts": self.n_contexts,
            "n_nodes": self.graph.n_nodes,
            "node_feature_dim": int(self.graph.node_features.shape[1]),
            "edge_attr_dim": int(self.graph.edge_attr.shape[1]),
            "n_modalities": len(MODALITIES),
            "max_targets": self.table.max_targets,
        }

    def summary(self) -> Dict[str, Any]:
        self._check()
        info: Dict[str, Any] = {
            "is_synthetic": self.is_synthetic,
            "n_cells": {s: len(d) for s, d in self.datasets.items()},
            "n_genes": self.n_genes,
            "contexts": self.context_names,
            "perturbations": self.split_result.counts(),
            "test_genes": self.split_result.test_genes,
            "graph": self.graph.stats,
        }
        return info

    def _log_summary(self) -> None:
        s = self.summary()
        logger.info("cells per split: %s | genes: %d | contexts: %s", s["n_cells"], s["n_genes"], s["contexts"])
        logger.info("perturbations per split/subgroup: %s", json.dumps(s["perturbations"]))
        logger.info("prior graph: %s", json.dumps(s["graph"]))
        for sub, n in s["perturbations"]["test"].items():
            if n < 5:
                logger.warning("test subgroup '%s' has only %d perturbations: per-subgroup metrics will be very noisy.", sub, n)

    def save_metadata(self, out_dir: Union[str, Path]) -> Path:
        """Persist what is needed to reproduce this exact data setup later."""
        self._check()
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.split_result.to_json(out / "splits.json")
        (out / "genes.txt").write_text("\n".join(self.gene_names), encoding="utf-8")
        self.graph.save(out / "prior_graph.pt")
        meta = {
            "h5ad_path": str(self.h5ad_path),
            "h5ad_sha256": _file_sha256(self.h5ad_path),
            "anndata_version": importlib.metadata.version("anndata"),
            "seed": self.seed,
            "context_names": self.context_names,
            "summary": self.summary(),
        }
        (out / "data_summary.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
        return out

    # ---------------------------------------------------------------- loaders
    def _loader_common(self) -> Dict[str, Any]:
        lc = self.cfg.loader
        workers = lc.num_workers
        return {
            "num_workers": workers,
            "pin_memory": lc.pin_memory,
            "worker_init_fn": seed_worker if workers > 0 else None,
            "persistent_workers": workers > 0,
        }

    def flow_dataloader(self, split: str = "train", *, num_batches: Optional[int] = None, shuffle: Optional[bool] = None, seed: Optional[int] = None) -> DataLoader:
        """Grouped (context-matched control, perturbed) batches for OT-CFM. Call
        ``loader.batch_sampler.set_epoch(e)`` each epoch for fresh shuffles."""
        self._check()
        lc = self.cfg.loader
        training = split == "train"
        sampler = ContextStratifiedSampler(
            self.datasets[split],
            lc.perts_per_batch,
            lc.cells_per_pert,
            seed=self.seed if seed is None else seed,
            min_cells_per_group=lc.min_cells_per_group,
            shuffle=training if shuffle is None else shuffle,
            drop_last=training,
            num_batches=num_batches,
        )
        return DataLoader(self.datasets[split], batch_sampler=sampler, collate_fn=FlowBatchCollator(lc.cells_per_pert, self.table), **self._loader_common())

    def vae_dataloader(self, split: str = "train", *, batch_size: Optional[int] = None, shuffle: Optional[bool] = None) -> DataLoader:
        """Plain cell-level batches (controls and perturbed cells) for the VAE warm-up."""
        self._check()
        training = split == "train"
        return DataLoader(
            self.datasets[split],
            batch_size=batch_size or self.cfg.loader.vae_batch_size,
            shuffle=training if shuffle is None else shuffle,
            drop_last=training,
            generator=make_generator(self.seed) if (shuffle if shuffle is not None else training) else None,
            **self._loader_common(),
        )


# =========================================================================== #
# 8. Synthetic Perturb-seq generator (SMOKE TESTS ONLY)
# =========================================================================== #
def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    logits = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def _write_synthetic_priors(
    genes: List[str],
    module: np.ndarray,
    rng: np.random.Generator,
    go_path: Optional[str],
    links_path: Optional[str],
    info_path: Optional[str],
) -> None:
    """Write GO-like and STRING-like files derived from the TRUE modules (+ noise).

    Optimistic by construction: real priors are far less aligned with the real regulatory program.
    """
    n = len(genes)
    k = int(module.max()) + 1
    if go_path:
        Path(go_path).parent.mkdir(parents=True, exist_ok=True)
        lines = ["gene\tgo_term"]
        for m in range(k):
            for g in np.flatnonzero(module == m):
                if rng.random() < 0.9:
                    lines.append(f"{genes[g]}\tGO:{9000000 + m}")
        for b in range(3):  # broad terms ~ "biological_process"-like
            for g in np.flatnonzero(rng.random(n) < 0.4):
                lines.append(f"{genes[g]}\tGO:{9100000 + b}")
        for t in range(max(2, k // 2)):  # unrelated noise terms
            for g in rng.choice(n, size=8, replace=False):
                lines.append(f"{genes[g]}\tGO:{9200000 + t}")
        Path(go_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    if links_path:
        pid = [f"9606.ENSP{i:011d}" for i in range(n)]
        Path(links_path).parent.mkdir(parents=True, exist_ok=True)
        edges = []
        for m in range(k):
            members = np.flatnonzero(module == m)
            for a, b in itertools.combinations(members.tolist(), 2):
                if rng.random() < 0.35:
                    edges.append((a, b, int(rng.integers(550, 1000))))
        for _ in range(3 * n):
            a, b = rng.choice(n, size=2, replace=False)
            edges.append((int(a), int(b), int(rng.integers(150, 650))))
        rows = ["protein1 protein2 combined_score"]
        for a, b, s in edges:
            rows.append(f"{pid[a]} {pid[b]} {s}")
            rows.append(f"{pid[b]} {pid[a]} {s}")
        Path(links_path).write_text("\n".join(rows) + "\n", encoding="utf-8")
        if info_path:
            Path(info_path).parent.mkdir(parents=True, exist_ok=True)
            info = ["#string_protein_id\tpreferred_name\tprotein_size\tannotation"]
            info += [f"{pid[i]}\t{genes[i]}\t300\tsynthetic" for i in range(n)]
            Path(info_path).write_text("\n".join(info) + "\n", encoding="utf-8")


def make_synthetic_perturbseq(
    cfg: SyntheticConfig,
    seed: int,
    *,
    out_path: Optional[Union[str, Path]] = None,
    go_path: Optional[str] = None,
    string_links_path: Optional[str] = None,
    string_info_path: Optional[str] = None,
    perturbation_key: str = "perturbation",
    context_key: str = "cell_line",
    counts_layer: str = "counts",
    control_label: str = "ctrl",
    separator: str = "+",
    modality_key: Optional[str] = None,
) -> ad.AnnData:
    """Generate a Perturb-seq-like ``AnnData`` with KNOWN ground truth, for zero-download smoke runs.

    SMOKE-TEST DATA ONLY: nothing computed on it is evidence of biological performance.

    Generative model
    ----------------
    * Genes belong to co-regulated *modules* (70% of genes; the rest are "housekeeping").
    * Cell-to-cell variation: 3 latent states + a context (cell-line) shift on the log-composition.
    * A perturbation of gene ``u`` shifts the log-composition: a direct self effect (knockdown for
      CRISPRi/ko, activation for CRISPRa) plus the loading of the module ``u`` regulates.
      Only a fraction of cells respond (Beta-distributed penetrance) -> bimodal responder structure.
    * Combinations are NON-additive: same-module pairs saturate (``tanh`` buffering), cross-module
      pairs add a synergistic neomorphic program. Some genes occur only in combinations.
    * Counts ``x ~ NB(mean = library_size * softmax(logits), theta_g)`` via Gamma-Poisson, with
      log-normal library sizes. ``X`` holds log-normalised values (as GEARS-style files do) and
      raw counts sit in ``layers[counts_layer]`` - so the raw-count gate is exercised for real.
    * GO/STRING-like prior files derived from the true modules are written if paths are given.

    Ground truth is stored in ``uns["true_log_effect"]`` (perturbation label -> per-gene log-effect).
    """
    rng = np.random.default_rng(cfg.seed if cfg.seed is not None else seed)
    g_n, k_mod, c_n = cfg.n_genes, cfg.n_modules, cfg.n_contexts
    genes = [f"GENE{i:04d}" for i in range(g_n)]

    # --- modules and loadings
    module = np.full(g_n, -1, dtype=np.int64)
    members = rng.permutation(g_n)[: int(0.7 * g_n)]
    module[members] = np.arange(members.size) % k_mod
    loading = np.zeros((k_mod, g_n))
    for m in range(k_mod):
        idx = module == m
        loading[m, idx] = rng.uniform(0.4, 1.0, idx.sum()) * rng.choice([1.0, -1.0], idx.sum(), p=[0.8, 0.2])

    # --- baseline composition, cell states, contexts, dispersions
    log_rho0 = rng.normal(0.0, 1.3, g_n)
    state_load = rng.normal(0.0, 0.35, (g_n, 3)) * (rng.random((g_n, 3)) < 0.3)
    centres = rng.normal(0.0, 1.0, (3, 3))
    ctx_shift = rng.normal(0.0, 0.25, (c_n, g_n)) * (rng.random((c_n, g_n)) < 0.3)
    ctx_gain = rng.uniform(0.85, 1.15, c_n)
    theta = np.exp(rng.normal(np.log(8.0), 0.5, g_n))

    # --- perturbed genes: singles + a few combo-only genes
    n_extra = max(2, cfg.n_single_perts // 10)
    pool = rng.choice(g_n, size=cfg.n_single_perts + n_extra, replace=False)
    single_genes, extra_genes = pool[: cfg.n_single_perts], pool[cfg.n_single_perts :]
    direction = -1.0 if cfg.modality in ("CRISPRi", "CRISPRko") else 1.0
    self_strength = 2.5 if direction < 0 else 1.8
    reg_module, strength, penetrance = {}, {}, {}
    for u in pool.tolist():
        reg_module[u] = module[u] if module[u] >= 0 and rng.random() < 0.8 else int(rng.integers(k_mod))
        strength[u] = rng.uniform(0.6, 1.6)
        penetrance[u] = rng.beta(6.0, 2.0)

    def module_part(u: int) -> np.ndarray:
        return direction * strength[u] * loading[reg_module[u]]

    def self_part(u: int) -> np.ndarray:
        v = np.zeros(g_n)
        v[u] = direction * self_strength
        return v

    combo_universe = [tuple(sorted(c)) for c in itertools.combinations(pool.tolist(), 2)]
    chosen = rng.choice(len(combo_universe), size=min(cfg.n_combo_perts, len(combo_universe)), replace=False)
    combos = [combo_universe[i] for i in chosen]
    # make sure each combo-only gene appears in at least one combination
    for u in extra_genes.tolist():
        if not any(u in c for c in combos) and combos:
            combos[int(rng.integers(len(combos)))] = tuple(sorted((u, int(rng.choice(single_genes)))))
    combos = sorted(set(combos))

    effects: Dict[Tuple[int, ...], np.ndarray] = {(u,): module_part(u) + self_part(u) for u in single_genes.tolist()}
    pen: Dict[Tuple[int, ...], float] = {(u,): penetrance[u] for u in single_genes.tolist()}
    for a, b in combos:
        if reg_module[a] == reg_module[b]:
            mod_effect = 1.5 * np.tanh((module_part(a) + module_part(b)) / 1.5)  # buffering / saturation
        else:
            m3 = (7 * reg_module[a] + 13 * reg_module[b]) % k_mod
            mod_effect = module_part(a) + module_part(b) + rng.choice([-1.0, 1.0]) * 0.8 * loading[m3]  # synergy
        effects[(a, b)] = mod_effect + self_part(a) + self_part(b)
        pen[(a, b)] = float(min(penetrance[a], penetrance[b]))

    def label(genes_idx: Tuple[int, ...]) -> str:
        names = [genes[i] for i in genes_idx]
        if len(names) == 2 and rng.random() < 0.5:
            names = names[::-1]  # exercise order-independence of the parser
        if len(names) == 1 and cfg.label_style == "gears":
            return f"{names[0]}{separator}{control_label}"
        return separator.join(names)

    # --- cells
    blocks, obs_rows = [], []
    mean_umi = cfg.mean_umi_per_gene * g_n

    def simulate(n: int, ctx: int, eff: Optional[np.ndarray], p_resp: float) -> sp.csr_matrix:
        pick = rng.integers(0, 3, n)
        state = centres[pick] + 0.5 * rng.standard_normal((n, 3))
        logits = log_rho0[None, :] + state @ state_load.T + ctx_shift[ctx][None, :]
        if eff is not None:
            responds = rng.random(n) < p_resp
            magnitude = responds * rng.uniform(0.7, 1.0, n) * ctx_gain[ctx]
            logits = logits + magnitude[:, None] * eff[None, :]
        lib = np.exp(rng.normal(np.log(mean_umi), 0.35, n))
        mu = lib[:, None] * _softmax_rows(logits)
        lam = rng.gamma(shape=theta[None, :], scale=mu / theta[None, :])
        return sp.csr_matrix(rng.poisson(lam).astype(np.int32))

    for ctx in range(c_n):
        blocks.append(simulate(cfg.n_control_cells_per_context, ctx, None, 0.0))
        obs_rows += [(control_label, ctx)] * cfg.n_control_cells_per_context
    for key, eff in effects.items():
        n_total = int(rng.integers(cfg.cells_per_pert_min, cfg.cells_per_pert_max + 1))
        per_ctx = rng.multinomial(n_total, np.ones(c_n) / c_n)
        text = label(key)
        for ctx, n in enumerate(per_ctx):
            if n > 0:
                blocks.append(simulate(int(n), ctx, eff, pen[key]))
                obs_rows += [(text, ctx)] * int(n)

    counts = sp.vstack(blocks).tocsr()
    order = rng.permutation(counts.shape[0])
    counts = counts[order]
    obs_rows = [obs_rows[i] for i in order]
    lib = np.asarray(counts.sum(axis=1)).ravel().astype(np.float32)
    lognorm = _lognorm(counts.astype(np.float32), lib, 1e4)

    obs = pd.DataFrame(
        {
            perturbation_key: [r[0] for r in obs_rows],
            context_key: [f"line_{r[1]}" for r in obs_rows],
            "gem_group": rng.integers(1, 5, len(obs_rows)).astype(str),
        },
        index=[f"cell{i:06d}" for i in range(len(obs_rows))],
    )
    if modality_key:
        obs[modality_key] = cfg.modality
    adata = ad.AnnData(X=sp.csr_matrix(lognorm), obs=obs, var=pd.DataFrame({"module": module}, index=genes))
    adata.layers[counts_layer] = counts
    canon = lambda key: separator.join(sorted(genes[i] for i in key))  # noqa: E731
    adata.uns["synthetic"] = {
        "warning": "SYNTHETIC SMOKE-TEST DATA. Not biological. Priors are derived from the true modules.",
        "seed": int(seed),
        "modality": cfg.modality,
    }
    adata.uns["true_log_effect"] = {canon(k): v.astype(np.float32) for k, v in effects.items()}
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        adata.write_h5ad(out_path)
    _write_synthetic_priors(genes, module, rng, go_path, string_links_path, string_info_path)
    return adata
