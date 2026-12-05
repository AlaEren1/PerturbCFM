"""Configuration, reproducibility and training-state utilities for PerturbCFM.

Contents
--------
* **Typed configuration** (`GraphConfig`, `SplitConfig`, ..., `DataConfig`,
  `ModelConfig`, `TrainConfig`, `ExperimentConfig`): YAML -> frozen-shape
  dataclasses. Unknown keys raise (a typo such as ``learning_rat`` must fail
  loudly rather than silently fall back to a default), values are type-checked
  and range-validated, and every YAML key maps one-to-one onto a dataclass field.
* **Reproducibility** (`seed_everything`, `seed_worker`, `make_generator`).
* **EMA**: exponential moving average of model weights, used to evaluate the
  ODE vector field with smoother parameters.
* **CheckpointManager**: atomic checkpoints (temp file + ``os.replace``), keep-last-k
  pruning, best-metric tracking and RNG-state capture for exact resumption.

Two gotchas worth knowing
-------------------------
1. PyYAML implements YAML 1.1, where ``1e-4`` (no dot) is parsed as a *string*.
   The float coercion below accepts numeric strings so ``lr: 1e-4`` works, but
   ``1.0e-4`` is the safer spelling.
2. Checkpoints are loaded with ``torch.load(weights_only=True)``, which refuses
   arbitrary pickled objects. That is why RNG states are converted to plain
   tensors/lists on save. Never load checkpoints from untrusted sources anyway.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import hashlib
import json
import logging
import os
import random
import shutil
import time
import types
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import (
    Any,
    Dict,
    Iterable,
    Iterator,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    TypeVar,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

import numpy as np
import torch
import yaml
from torch import nn

__all__ = [
    "MODALITIES",
    "ConfigError",
    "GraphConfig",
    "SplitConfig",
    "SyntheticConfig",
    "LoaderConfig",
    "DataConfig",
    "VAEConfig",
    "PerturbEncoderConfig",
    "VectorFieldConfig",
    "OTConfig",
    "CFGConfig",
    "ODEConfig",
    "ModelConfig",
    "TrainConfig",
    "ExperimentConfig",
    "load_config",
    "apply_overrides",
    "seed_everything",
    "seed_worker",
    "make_generator",
    "get_device",
    "get_logger",
    "count_parameters",
    "EMA",
    "CheckpointManager",
]

MODALITIES = ("CRISPRi", "CRISPRa", "CRISPRko")
Modality = Literal["CRISPRi", "CRISPRa", "CRISPRko"]


# --------------------------------------------------------------------------- #
# Typed configuration machinery
# --------------------------------------------------------------------------- #
class ConfigError(ValueError):
    """Raised for unknown keys, wrong types or out-of-range values in a config."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _coerce(value: Any, hint: Any, path: str) -> Any:
    """Convert a raw YAML value to the annotated type, or raise `ConfigError`.

    Deliberately strict: ``bool`` never silently becomes ``int`` (or vice versa)
    and a string is never accepted where a number is expected, with the single
    exception of numeric strings for floats (see module docstring, gotcha 1).
    """
    origin = get_origin(hint)
    args = get_args(hint)

    if hint is Any:
        return value

    if origin in (Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        errors = []
        for arg in (a for a in args if a is not type(None)):
            try:
                return _coerce(value, arg, path)
            except ConfigError as exc:
                errors.append(str(exc))
        raise ConfigError(f"'{path}': no union member accepted {value!r} ({'; '.join(errors)})")

    if origin is Literal:
        if value not in args:
            raise ConfigError(f"'{path}': {value!r} is not one of {list(args)}")
        return value

    if origin in (list, List):
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"'{path}': expected a list, got {type(value).__name__}")
        item_hint = args[0] if args else Any
        return [_coerce(v, item_hint, f"{path}[{i}]") for i, v in enumerate(value)]

    if origin in (dict, Dict):
        if not isinstance(value, Mapping):
            raise ConfigError(f"'{path}': expected a mapping, got {type(value).__name__}")
        val_hint = args[1] if len(args) == 2 else Any
        return {str(k): _coerce(v, val_hint, f"{path}.{k}") for k, v in value.items()}

    if isinstance(hint, type) and issubclass(hint, _ConfigBase):
        if value is None:
            return hint()
        if not isinstance(value, Mapping):
            raise ConfigError(f"'{path}': expected a mapping, got {type(value).__name__}")
        return hint.from_dict(value, path)

    if hint is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"'{path}': expected true/false, got {value!r}")
        return value

    if hint is int:
        if isinstance(value, bool):
            raise ConfigError(f"'{path}': expected an integer, got {value!r}")
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        raise ConfigError(f"'{path}': expected an integer, got {value!r}")

    if hint is float:
        if isinstance(value, bool):
            raise ConfigError(f"'{path}': expected a number, got {value!r}")
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value)  # PyYAML parses '1e-4' as str
            except ValueError:
                pass
        raise ConfigError(f"'{path}': expected a number, got {value!r}")

    if hint is str:
        if not isinstance(value, str):
            raise ConfigError(f"'{path}': expected a string, got {value!r}")
        return value

    return value


T = TypeVar("T", bound="_ConfigBase")


@dataclass
class _ConfigBase:
    """Base class: strict ``from_dict`` and ``to_dict`` for nested dataclasses."""

    @classmethod
    def from_dict(cls: type[T], data: Optional[Mapping[str, Any]], path: str = "") -> T:
        where = path or cls.__name__
        data = {} if data is None else dict(data)
        valid = [f.name for f in fields(cls)]
        unknown = sorted(set(data) - set(valid))
        if unknown:
            raise ConfigError(f"Unknown key(s) {unknown} in '{where}'. Valid keys: {valid}")
        hints = get_type_hints(cls)
        kwargs = {
            f.name: _coerce(data[f.name], hints[f.name], f"{path}.{f.name}" if path else f.name)
            for f in fields(cls)
            if f.name in data
        }
        return cls(**kwargs)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


# --------------------------------------------------------------------------- #
# Data configuration
# --------------------------------------------------------------------------- #
@dataclass
class GraphConfig(_ConfigBase):
    """Leak-free multiplex gene prior graph (GO + STRING + train-control co-expression).

    GO and STRING come from user-supplied files; nothing is downloaded and nothing
    is invented. A source whose path is ``None`` is simply absent from the graph.
    """

    go_annotations_path: Optional[str] = None  # TSV "gene<TAB>GO:term" (header ok) or .gmt; .gz allowed
    go_term_min_genes: int = 5  # drop very specific terms ...
    go_term_max_genes: int = 500  # ... and very broad ones (a 5000-gene term links everything)
    go_top_k: int = 20  # keep each gene's k most Jaccard-similar partners
    go_min_jaccard: float = 0.1
    string_links_path: Optional[str] = None  # STRING links file: "protein1 protein2 combined_score"
    string_info_path: Optional[str] = None  # STRING protein.info (ENSP -> preferred_name); None = ids are symbols
    string_min_score: int = 700  # STRING 'high confidence' (0-1000)
    use_coexpression: bool = True
    coexpr_method: Literal["pearson", "spearman"] = "pearson"
    coexpr_top_k: int = 20
    coexpr_min_abs_corr: float = 0.1
    coexpr_max_cells: int = 20000  # subsample (seeded) train controls to bound memory/time
    go_weight: float = 1.0  # fusion weights of the multiplex layers
    string_weight: float = 1.0
    coexpr_weight: float = 1.0
    include_prior_only_genes: bool = False  # add GO/STRING genes that are neither measured nor perturbed
    spectral_dim: int = 16  # Laplacian-eigenvector positional features
    pathway_dim: int = 16  # truncated-SVD of the gene x GO-term matrix

    def __post_init__(self) -> None:
        _require(1 <= self.go_term_min_genes <= self.go_term_max_genes, "graph: invalid GO term size bounds")
        _require(self.go_top_k >= 1 and self.coexpr_top_k >= 1, "graph: top_k must be >= 1")
        _require(0.0 <= self.go_min_jaccard <= 1.0, "graph.go_min_jaccard must be in [0, 1]")
        _require(0.0 <= self.coexpr_min_abs_corr <= 1.0, "graph.coexpr_min_abs_corr must be in [0, 1]")
        _require(0 <= self.string_min_score <= 1000, "graph.string_min_score must be in [0, 1000]")
        _require(self.coexpr_max_cells >= 50, "graph.coexpr_max_cells must be >= 50")
        _require(min(self.go_weight, self.string_weight, self.coexpr_weight) >= 0.0, "graph weights must be >= 0")
        _require(self.spectral_dim >= 0 and self.pathway_dim >= 0, "graph feature dims must be >= 0")


@dataclass
class SplitConfig(_ConfigBase):
    """Gene-level OOD splits (Replogle/Adamson- and Norman-style).

    Held-out *genes* are chosen first. With ``strict_unseen_genes`` every
    perturbation containing a held-out gene leaves training, so an "unseen" gene
    cannot leak through a training combination. Combination subgroups
    (``combo_seen0/1/2``) are then *derived* from how many of the combination's
    genes have their singleton perturbation in the training set.
    """

    seed: Optional[int] = None  # None -> experiment seed
    unseen_gene_frac: float = 0.15  # fraction of singleton-perturbed genes held out for test
    val_gene_frac: float = 0.10  # same, for validation (disjoint from test)
    test_combo_frac: float = 0.30  # fraction of fully-seen combos moved to test (combo_seen2)
    val_combo_frac: float = 0.10
    strict_unseen_genes: bool = True
    control_fractions: List[float] = field(default_factory=lambda: [0.8, 0.1, 0.1])  # train/val/test control cells

    def __post_init__(self) -> None:
        for name in ("unseen_gene_frac", "val_gene_frac", "test_combo_frac", "val_combo_frac"):
            _require(0.0 <= getattr(self, name) < 1.0, f"split.{name} must be in [0, 1)")
        _require(self.unseen_gene_frac + self.val_gene_frac < 1.0, "split: unseen + val gene fractions must be < 1")
        _require(self.test_combo_frac + self.val_combo_frac < 1.0, "split: test + val combo fractions must be < 1")
        cf = self.control_fractions
        _require(len(cf) == 3 and all(x >= 0 for x in cf), "split.control_fractions must be 3 non-negative numbers")
        _require(abs(sum(cf) - 1.0) < 1e-6 and cf[0] > 0, "split.control_fractions must sum to 1 with train > 0")


@dataclass
class SyntheticConfig(_ConfigBase):
    """Synthetic Perturb-seq generator for zero-download smoke runs.

    SMOKE-TEST DATA ONLY: any number computed on it says nothing about biology.
    """

    generate_if_missing: bool = True
    n_genes: int = 500
    n_single_perts: int = 40
    n_combo_perts: int = 40
    n_contexts: int = 2
    n_modules: int = 12
    cells_per_pert_min: int = 60
    cells_per_pert_max: int = 160
    n_control_cells_per_context: int = 1500
    mean_umi_per_gene: float = 4.0
    modality: Modality = "CRISPRa"
    label_style: Literal["plain", "gears"] = "plain"  # 'gears' writes singletons as "A+ctrl"
    seed: Optional[int] = None  # None -> experiment seed

    def __post_init__(self) -> None:
        _require(self.n_genes >= 50, "synthetic.n_genes must be >= 50")
        _require(self.n_single_perts >= 2, "synthetic.n_single_perts must be >= 2")
        _require(self.n_combo_perts >= 0, "synthetic.n_combo_perts must be >= 0")
        _require(self.n_single_perts + 1 <= self.n_genes, "synthetic: more perturbed genes than genes")
        _require(self.n_contexts >= 1, "synthetic.n_contexts must be >= 1")
        _require(2 <= self.n_modules <= self.n_genes // 4, "synthetic.n_modules out of range")
        _require(1 <= self.cells_per_pert_min <= self.cells_per_pert_max, "synthetic: invalid cells_per_pert range")
        _require(self.n_control_cells_per_context >= 100, "synthetic.n_control_cells_per_context must be >= 100")
        _require(self.mean_umi_per_gene > 0, "synthetic.mean_umi_per_gene must be > 0")


@dataclass
class LoaderConfig(_ConfigBase):
    """Batch geometry. A flow batch = ``perts_per_batch`` groups x ``cells_per_pert`` cells."""

    perts_per_batch: int = 16
    cells_per_pert: int = 64  # B in the minibatch OT problem (B control + B perturbed cells per group)
    min_cells_per_group: int = 8  # (context, perturbation) groups with fewer cells are not sampled
    vae_batch_size: int = 256
    num_workers: int = 0  # Windows uses spawn; 0 avoids duplicating the matrix in every worker
    pin_memory: bool = False

    def __post_init__(self) -> None:
        _require(self.perts_per_batch >= 1 and self.cells_per_pert >= 2, "loader: batch sizes too small")
        _require(self.min_cells_per_group >= 2, "loader.min_cells_per_group must be >= 2")
        _require(self.vae_batch_size >= 2, "loader.vae_batch_size must be >= 2")
        _require(self.num_workers >= 0, "loader.num_workers must be >= 0")


@dataclass
class DataConfig(_ConfigBase):
    # --- source & dataset-specific column names (these differ between Norman/Replogle/Adamson builds)
    h5ad_path: str = "data/synthetic/synthetic_perturbseq.h5ad"
    counts_layer: Optional[str] = "counts"  # None reads .X; either way the matrix must be RAW integer UMI counts
    perturbation_key: str = "perturbation"  # obs column: "ctrl", "KLF1", "CEBPB+KLF1" (or GEARS "KLF1+ctrl")
    control_labels: List[str] = field(default_factory=lambda: ["ctrl", "control", "non-targeting", "nt"])
    combo_separator: str = "+"
    context_key: List[str] = field(default_factory=lambda: ["cell_line"])  # obs columns joined into one context; [] = single
    modality_key: Optional[str] = None  # optional obs column with CRISPRi/CRISPRa/CRISPRko per cell
    default_modality: Modality = "CRISPRa"  # Norman = CRISPRa, Replogle = CRISPRi
    gene_name_key: Optional[str] = None  # var column with symbols; None = var_names
    uppercase_genes: bool = True
    # --- filtering & normalisation
    min_cells_per_perturbation: int = 20
    min_train_controls_per_context: int = 100
    target_sum: float = 1.0e4
    # --- feature selection (computed on TRAIN cells only; targets are always kept)
    n_top_genes: Optional[int] = None  # None keeps every gene in the file
    hvg_cells: Literal["train", "train_controls"] = "train"
    hvg_min_mean: float = 0.0  # minimum mean RAW UMI count per training cell for a gene to enter the HVG ranking (0 = off; targets are always kept)
    # --- nested blocks
    loader: LoaderConfig = field(default_factory=LoaderConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    synthetic: SyntheticConfig = field(default_factory=SyntheticConfig)

    def __post_init__(self) -> None:
        _require(len(self.combo_separator) >= 1, "data.combo_separator must be non-empty")
        _require(len(self.control_labels) >= 1, "data.control_labels must be non-empty")
        _require(self.min_cells_per_perturbation >= 2, "data.min_cells_per_perturbation must be >= 2")
        _require(self.min_train_controls_per_context >= 2, "data.min_train_controls_per_context must be >= 2")
        _require(self.target_sum > 0, "data.target_sum must be > 0")
        _require(self.n_top_genes is None or self.n_top_genes >= 10, "data.n_top_genes must be null or >= 10")
        _require(self.hvg_min_mean >= 0.0, "data.hvg_min_mean must be >= 0")


# --------------------------------------------------------------------------- #
# Model configuration (contract for perturb_cfm/model.py)
# --------------------------------------------------------------------------- #
@dataclass
class VAEConfig(_ConfigBase):
    latent_dim: int = 64
    hidden_dims: List[int] = field(default_factory=lambda: [512, 256])
    context_embed_dim: int = 16
    dropout: float = 0.1
    beta_kl: float = 0.01  # beta = 1 collapsed the latent to 0 active dims on the synthetic data; tune and check active_units
    dispersion: Literal["gene", "gene-context"] = "gene"  # NB inverse dispersion theta_g (per context optionally)
    log1p_weight: float = 0.0  # weight of the optional log1p consistency head (0 = off; Eq. 2.3 is NB + KL only)
    flow_latent: Literal["mean", "sample"] = "mean"  # latents fed to OT-CFM: posterior mean or a posterior sample

    def __post_init__(self) -> None:
        _require(self.latent_dim >= 2, "vae.latent_dim must be >= 2")
        _require(len(self.hidden_dims) >= 1 and min(self.hidden_dims) >= 1, "vae.hidden_dims must be positive")
        _require(0.0 <= self.dropout < 1.0, "vae.dropout must be in [0, 1)")
        _require(self.beta_kl >= 0.0, "vae.beta_kl must be >= 0")
        _require(self.log1p_weight >= 0.0, "vae.log1p_weight must be >= 0")


@dataclass
class PerturbEncoderConfig(_ConfigBase):
    hidden_dim: int = 128  # d_p
    learnable_node_dim: int = 32  # learnable per-gene embedding concatenated to prior features
    n_gat_layers: int = 2
    gat_heads: int = 4
    n_set_layers: int = 2
    set_heads: int = 4
    dropout: float = 0.1
    use_edge_attr: bool = True  # feed the per-source multiplex edge weights to GATv2
    use_basal_expression: bool = True  # target-gene basal expression enters the token
    node_embed_dropout: float = 0.5  # drops the learnable per-gene embedding so unseen targets are not out-of-distribution
    use_hill: bool = True  # learnable Hill saturation for dosage (per token) and combination (pooled); False = ablation
    hill_k_init: float = 1.0  # half-saturation constant K (both Hill curves)
    hill_n_init: float = 1.5  # Hill coefficient n (>= 1 is enforced by construction)

    def __post_init__(self) -> None:
        _require(self.hidden_dim % self.gat_heads == 0, "perturb_encoder.hidden_dim must be divisible by gat_heads")
        _require(0.0 <= self.node_embed_dropout < 1.0, "perturb_encoder.node_embed_dropout must be in [0, 1)")
        _require(self.hill_k_init > 0.0, "perturb_encoder.hill_k_init must be > 0")
        _require(self.hill_n_init >= 1.0, "perturb_encoder.hill_n_init must be >= 1 (n < 1 has an infinite slope at 0)")
        _require(self.hidden_dim % self.set_heads == 0, "perturb_encoder.hidden_dim must be divisible by set_heads")
        _require(self.n_gat_layers >= 1 and self.n_set_layers >= 1, "perturb_encoder: need >= 1 layer")
        _require(0.0 <= self.dropout < 1.0, "perturb_encoder.dropout must be in [0, 1)")


@dataclass
class VectorFieldConfig(_ConfigBase):
    hidden_dim: int = 512
    depth: int = 6
    time_embed_dim: int = 128
    context_embed_dim: int = 16
    mlp_ratio: float = 4.0
    dropout: float = 0.0

    def __post_init__(self) -> None:
        _require(self.hidden_dim >= 8 and self.depth >= 1, "vector_field: hidden_dim/depth too small")
        _require(self.time_embed_dim >= 2 and self.time_embed_dim % 2 == 0, "vector_field.time_embed_dim must be even")
        _require(self.mlp_ratio > 0, "vector_field.mlp_ratio must be > 0")
        _require(0.0 <= self.dropout < 1.0, "vector_field.dropout must be in [0, 1)")


@dataclass
class OTConfig(_ConfigBase):
    method: Literal["exact", "sinkhorn"] = "exact"  # exact EMD (eps = 0) or entropic Sinkhorn-Knopp
    reg: float = 0.05  # Sinkhorn epsilon, relative to the mean squared cost of the batch
    sigma_min: float = 0.01  # sigma_min of the conditional path z_t = (1-t) z0 + t z1 + sigma_min * eps

    def __post_init__(self) -> None:
        _require(self.reg > 0, "ot.reg must be > 0")
        _require(self.sigma_min >= 0, "ot.sigma_min must be >= 0")


@dataclass
class CFGConfig(_ConfigBase):
    p_drop: float = 0.1  # probability of replacing e_p with the null token during training
    guidance_weight: float = 1.0  # w_cfg (1.0 = plain conditional field)

    def __post_init__(self) -> None:
        _require(0.0 <= self.p_drop < 1.0, "cfg.p_drop must be in [0, 1)")
        _require(self.guidance_weight >= 0.0, "cfg.guidance_weight must be >= 0")


@dataclass
class ODEConfig(_ConfigBase):
    solver: Literal["euler", "midpoint", "rk4", "dopri5"] = "dopri5"
    rtol: float = 1.0e-4
    atol: float = 1.0e-5
    n_steps: int = 20  # grid size for fixed-step solvers

    def __post_init__(self) -> None:
        _require(self.rtol > 0 and self.atol > 0, "ode: tolerances must be > 0")
        _require(self.n_steps >= 1, "ode.n_steps must be >= 1")


@dataclass
class ModelConfig(_ConfigBase):
    vae: VAEConfig = field(default_factory=VAEConfig)
    perturb_encoder: PerturbEncoderConfig = field(default_factory=PerturbEncoderConfig)
    vector_field: VectorFieldConfig = field(default_factory=VectorFieldConfig)
    ot: OTConfig = field(default_factory=OTConfig)
    cfg: CFGConfig = field(default_factory=CFGConfig)
    ode: ODEConfig = field(default_factory=ODEConfig)


# --------------------------------------------------------------------------- #
# Training configuration
# --------------------------------------------------------------------------- #
@dataclass
class TrainConfig(_ConfigBase):
    # Phase 1: NBManifoldVAE warm-up (cell-level batches)
    vae_steps: int = 3000
    vae_lr: float = 1.0e-3
    kl_warmup_steps: int = 1000
    # Phase 2: perturbation encoder + vector field (VAE frozen)
    flow_steps: int = 20000
    flow_lr: float = 3.0e-4
    freeze_vae_in_flow: bool = True
    lambda_nspb: float = 0.1  # weight of the noise-scaled pseudobulk moment loss
    nspb_variance_floor: float = 1.0e-3  # tau_0^2 empirical-Bayes floor
    # Shared optimisation
    weight_decay: float = 1.0e-4
    grad_clip: float = 1.0
    warmup_steps: int = 500
    min_lr_ratio: float = 0.01  # cosine schedule floor, as a fraction of the peak lr
    ema_decay: float = 0.999
    amp: Literal["none", "bf16", "fp16"] = "none"
    # Logging / evaluation / checkpoints
    log_every: int = 50
    eval_every: int = 500
    n_val_batches: int = 20
    checkpoint_every: int = 1000
    keep_last: int = 3
    monitor: str = "val/pds"  # validation metric that selects best.pt (any key logged by the trainer, e.g. val/flow_loss)
    monitor_mode: Literal["min", "max"] = "max"  # must agree with the metric's direction (checked at start-up)
    checkpoint_dir: Optional[str] = None  # None -> <output_dir>/<name>/checkpoints
    # Early stopping (Phase 2): stop when NONE of these improved by min_delta for `patience` consecutive evaluations
    early_stop_metrics: List[str] = field(default_factory=lambda: ["val/pds", "val/sinkhorn_skill"])
    patience: int = 10
    min_delta: float = 1.0e-3
    val_max_cells: int = 200  # control cells per condition used by the in-training validation evaluator
    min_active_frac: float = 0.25  # Phase 1 must end with at least this fraction of active latent dims

    def __post_init__(self) -> None:
        _require(self.vae_steps >= 0 and self.flow_steps >= 0, "train: step counts must be >= 0")
        _require(self.vae_lr > 0 and self.flow_lr > 0, "train: learning rates must be > 0")
        _require(self.weight_decay >= 0 and self.grad_clip > 0, "train: invalid weight_decay/grad_clip")
        _require(0.0 <= self.min_lr_ratio <= 1.0, "train.min_lr_ratio must be in [0, 1]")
        _require(0.0 <= self.ema_decay < 1.0, "train.ema_decay must be in [0, 1)")
        _require(self.lambda_nspb >= 0 and self.nspb_variance_floor > 0, "train: invalid NS-PB settings")
        _require(self.keep_last >= 1, "train.keep_last must be >= 1")
        _require(min(self.log_every, self.eval_every, self.checkpoint_every) >= 1, "train: intervals must be >= 1")
        _require(self.patience >= 1 and self.min_delta >= 0, "train: patience must be >= 1 and min_delta >= 0")
        _require(self.val_max_cells >= 10, "train.val_max_cells must be >= 10")
        _require(0.0 <= self.min_active_frac <= 1.0, "train.min_active_frac must be in [0, 1]")
        _require(all(m.startswith("val/") for m in [self.monitor, *self.early_stop_metrics]), "train: monitor / early_stop_metrics must be 'val/...' keys")


@dataclass
class ExperimentConfig(_ConfigBase):
    name: str = "perturbcfm_synthetic"
    seed: int = 42
    output_dir: str = "runs"
    device: str = "auto"  # auto | cpu | cuda | cuda:N | mps
    deterministic: bool = False  # True trades speed for reproducibility (see seed_everything)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def __post_init__(self) -> None:
        _require(len(self.name) > 0 and not any(c in self.name for c in '/\\:*?"<>|'), "name must be a valid folder name")

    # -- derived paths -----------------------------------------------------
    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.name

    @property
    def checkpoint_dir(self) -> Path:
        return Path(self.train.checkpoint_dir) if self.train.checkpoint_dir else self.run_dir / "checkpoints"

    def fingerprint(self) -> str:
        """Short hash of the full resolved config, for run naming / provenance."""
        blob = json.dumps(self.to_dict(), sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:10]

    # -- (de)serialisation ---------------------------------------------------
    @classmethod
    def from_yaml(cls, path: Union[str, Path], overrides: Optional[Sequence[str]] = None) -> "ExperimentConfig":
        return load_config(path, overrides)

    def save_yaml(self, path: Union[str, Path]) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False, default_flow_style=False)
        return path


def apply_overrides(raw: Dict[str, Any], overrides: Sequence[str]) -> Dict[str, Any]:
    """Apply ``["train.flow_lr=1e-3", "data.loader.cells_per_pert=32"]`` to a raw config dict."""
    out = copy.deepcopy(raw)
    for item in overrides:
        if "=" not in item:
            raise ConfigError(f"Override '{item}' must look like 'section.key=value'")
        dotted, text = item.split("=", 1)
        keys = dotted.strip().split(".")
        node = out
        for k in keys[:-1]:
            node = node.setdefault(k, {})
            if not isinstance(node, dict):
                raise ConfigError(f"Override '{item}': '{k}' is not a section")
        node[keys[-1]] = yaml.safe_load(text)
    return out


def load_config(path: Union[str, Path], overrides: Optional[Sequence[str]] = None) -> ExperimentConfig:
    """Load, override and validate an `ExperimentConfig`. Relative paths inside it
    are interpreted relative to the current working directory (run from the project root)."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    if overrides:
        raw = apply_overrides(raw, overrides)
    return ExperimentConfig.from_dict(raw)


# --------------------------------------------------------------------------- #
# Reproducibility, devices, logging
# --------------------------------------------------------------------------- #
def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed ``random``, NumPy and PyTorch (CPU and all CUDA devices).

    With ``deterministic=True`` we additionally disable cuDNN autotuning, request
    deterministic kernels (``warn_only`` so unsupported ops warn instead of crash)
    and set ``CUBLAS_WORKSPACE_CONFIG``. Call this once, at program start: that
    variable is read when the first cuBLAS handle is created.

    Limits you should know about:
    * ``PYTHONHASHSEED`` set here only affects *child* processes (e.g. DataLoader
      workers started by spawn); the running interpreter's hash seed is fixed at startup.
    * PyTorch-Geometric message passing uses ``scatter_reduce`` / ``index_add`` which
      are atomics-based and **not bit-reproducible on CUDA**, even in deterministic mode.
      Expect run-to-run differences at the 1e-5 level on GPU; CPU runs are reproducible.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id: int) -> None:
    """``worker_init_fn`` for DataLoader: derive NumPy/random seeds from torch's per-worker seed."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    gen = torch.Generator()
    gen.manual_seed(seed)
    return gen


def get_device(preference: str = "auto") -> torch.device:
    if preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(preference)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' requested but CUDA is not available")
    if device.type == "mps" and not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
        raise RuntimeError("device 'mps' requested but MPS is not available")
    return device


def get_logger(name: str = "perturb_cfm", level: int = logging.INFO, log_file: Optional[Union[str, Path]] = None) -> logging.Logger:
    """Idempotent logger: ``rich`` console handler when available, optional file handler."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not any(getattr(h, "_pcfm", False) for h in logger.handlers):
        try:
            from rich.logging import RichHandler

            console: logging.Handler = RichHandler(rich_tracebacks=True, show_path=False)
            console.setFormatter(logging.Formatter("%(message)s"))
        except ImportError:  # rich is optional here
            console = logging.StreamHandler()
            console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        console._pcfm = True  # type: ignore[attr-defined]
        logger.addHandler(console)
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        if not any(getattr(h, "_pcfm_file", None) == str(log_file) for h in logger.handlers):
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
            fh._pcfm_file = str(log_file)  # type: ignore[attr-defined]
            logger.addHandler(fh)
    logger.propagate = False
    return logger


def count_parameters(module: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)


# --------------------------------------------------------------------------- #
# Exponential moving average of weights
# --------------------------------------------------------------------------- #
class EMA:
    """Shadow copy of a module's trainable parameters, updated as an exponential moving average.

    Why: flow-matching vector fields are integrated over many function evaluations,
    so small parameter noise from the last SGD steps is amplified along the ODE
    trajectory. Evaluating with EMA weights is the standard remedy.

    The decay is warmed up as ``min(decay, (1 + n) / (10 + n))`` so early updates are
    not dominated by the random initialisation. Only parameters are averaged; buffers
    (e.g. BatchNorm statistics) are left untouched, and the current model's are used.

    Example
    -------
    >>> ema = EMA(model, decay=0.999)
    >>> ema.update(model)                      # after each optimizer step
    >>> with ema.average_parameters(model):    # evaluate with EMA weights, then restore
    ...     evaluate(model)
    """

    def __init__(self, model: nn.Module, decay: float = 0.999, use_warmup: bool = True) -> None:
        if not 0.0 <= decay < 1.0:
            raise ValueError("decay must be in [0, 1)")
        self.decay = decay
        self.use_warmup = use_warmup
        self.num_updates = 0
        self.shadow: Dict[str, torch.Tensor] = {
            name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad
        }
        self._backup: Dict[str, torch.Tensor] = {}

    def _current_decay(self) -> float:
        if not self.use_warmup:
            return self.decay
        return min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = self._current_decay()
        for name, p in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(d).add_(p.detach().to(self.shadow[name].dtype), alpha=1.0 - d)

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        for name, p in model.named_parameters():
            if name in self.shadow:
                p.copy_(self.shadow[name])

    @torch.no_grad()
    def store(self, model: nn.Module) -> None:
        self._backup = {name: p.detach().clone() for name, p in model.named_parameters() if name in self.shadow}

    @torch.no_grad()
    def restore(self, model: nn.Module) -> None:
        for name, p in model.named_parameters():
            if name in self._backup:
                p.copy_(self._backup[name])
        self._backup = {}

    @contextlib.contextmanager
    def average_parameters(self, model: nn.Module) -> Iterator[None]:
        self.store(model)
        self.copy_to(model)
        try:
            yield
        finally:
            self.restore(model)

    def to(self, device: Union[str, torch.device]) -> "EMA":
        self.shadow = {k: v.to(device) for k, v in self.shadow.items()}
        return self

    def state_dict(self) -> Dict[str, Any]:
        return {
            "decay": self.decay,
            "use_warmup": self.use_warmup,
            "num_updates": self.num_updates,
            "shadow": {k: v.detach().cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        missing = set(self.shadow) - set(state["shadow"])
        if missing:
            raise KeyError(f"EMA state is missing parameters: {sorted(missing)[:5]}")
        self.decay = float(state["decay"])
        self.use_warmup = bool(state["use_warmup"])
        self.num_updates = int(state["num_updates"])
        for name in self.shadow:
            self.shadow[name] = state["shadow"][name].to(self.shadow[name].device)


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #
def _capture_rng_state() -> Dict[str, Any]:
    """RNG states as tensors/lists only, so ``torch.load(weights_only=True)`` accepts them."""
    py = random.getstate()
    np_state = np.random.get_state()
    state: Dict[str, Any] = {
        "python": [py[0], list(py[1]), py[2]],
        "numpy": [np_state[0], torch.from_numpy(np_state[1].astype(np.int64)), int(np_state[2]), int(np_state[3]), float(np_state[4])],
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: Mapping[str, Any]) -> None:
    py = state["python"]
    random.setstate((py[0], tuple(py[1]), py[2]))
    npy = state["numpy"]
    np.random.set_state((npy[0], npy[1].numpy().astype(np.uint32), npy[2], npy[3], npy[4]))
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _atomic_write_bytes(path: Path, writer) -> None:
    """Write via ``writer(file_handle)`` to a sibling temp file, fsync, then ``os.replace``."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        writer(fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)  # atomic on the same volume (POSIX and NTFS)


class CheckpointManager:
    """Atomic checkpoints with keep-last-k pruning and best-metric tracking.

    A checkpoint is a dict you build (``model``, ``optimizer``, ``ema``, ``config`` ...);
    this class adds ``step``, ``metric``, ``timestamp`` and the RNG states. Contents
    must be tensors / numbers / strings / lists / dicts (``weights_only=True`` load).

    Layout inside ``directory``::

        ckpt_step00001000.pt   (the last ``keep_last`` of these are kept)
        best.pt                (copy of the best checkpoint, never pruned)
        index.json             (history + best, rewritten atomically)

    The directory is configurable (``train.checkpoint_dir``) because cloud-synced
    folders such as OneDrive can lock or re-upload large files while they are written.
    """

    def __init__(
        self,
        directory: Union[str, Path],
        keep_last: int = 3,
        mode: Literal["min", "max"] = "min",
        prefix: str = "ckpt",
    ) -> None:
        if keep_last < 1:
            raise ValueError("keep_last must be >= 1")
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.keep_last = keep_last
        self.mode = mode
        self.prefix = prefix
        self._index_path = self.directory / "index.json"
        self.history: List[Dict[str, Any]] = []
        self.best: Optional[Dict[str, Any]] = None
        if self._index_path.exists():
            with open(self._index_path, "r", encoding="utf-8") as fh:
                idx = json.load(fh)
            self.history = idx.get("history", [])
            self.best = idx.get("best")

    # -- helpers -------------------------------------------------------------
    def _is_better(self, metric: float) -> bool:
        if self.best is None or self.best.get("metric") is None:
            return True
        return metric < self.best["metric"] if self.mode == "min" else metric > self.best["metric"]

    def _write_index(self) -> None:
        payload = json.dumps({"history": self.history, "best": self.best}, indent=2).encode("utf-8")
        _atomic_write_bytes(self._index_path, lambda fh: fh.write(payload))

    @property
    def latest_path(self) -> Optional[Path]:
        return self.directory / self.history[-1]["file"] if self.history else None

    @property
    def best_path(self) -> Optional[Path]:
        return self.directory / "best.pt" if self.best is not None else None

    # -- API -------------------------------------------------------------------
    def save(self, step: int, state: Mapping[str, Any], metric: Optional[float] = None) -> Path:
        if metric is not None and not np.isfinite(metric):
            metric = None  # never let a NaN loss become the 'best' checkpoint
        if metric is not None:
            metric = float(metric)  # numpy scalars are rejected by torch.load(weights_only=True)
        payload = dict(state)
        payload.update(step=int(step), metric=metric, timestamp=time.time(), rng=_capture_rng_state())
        path = self.directory / f"{self.prefix}_step{int(step):08d}.pt"
        _atomic_write_bytes(path, lambda fh: torch.save(payload, fh))

        self.history = [h for h in self.history if h["file"] != path.name]
        self.history.append({"step": int(step), "file": path.name, "metric": metric})
        if metric is not None and self._is_better(metric):
            self.best = {"step": int(step), "file": "best.pt", "metric": float(metric)}
            _atomic_write_bytes(self.directory / "best.pt", lambda fh: fh.write(path.read_bytes()))
        self._prune()
        self._write_index()
        return path

    def _prune(self) -> None:
        while len(self.history) > self.keep_last:
            victim = self.history.pop(0)
            with contextlib.suppress(FileNotFoundError):
                (self.directory / victim["file"]).unlink()

    def load(
        self,
        which: Union[Literal["latest", "best"], str, Path] = "latest",
        map_location: Union[str, torch.device] = "cpu",
        restore_rng: bool = False,
    ) -> Dict[str, Any]:
        if which == "latest":
            path = self.latest_path
        elif which == "best":
            path = self.best_path
        else:
            path = Path(which)
        if path is None or not path.exists():
            raise FileNotFoundError(f"No checkpoint found for '{which}' in {self.directory}")
        state = torch.load(path, map_location=map_location, weights_only=True)
        if restore_rng and "rng" in state:
            _restore_rng_state(state["rng"])
        return state
