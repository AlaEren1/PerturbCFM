#!/usr/bin/env python
"""Two-phase training of PerturbCFM.

    python train.py --config configs/config.yaml [--set train.flow_steps=5000 ...] [--resume auto|PATH]

Phase 1 (warm-up)   NBManifoldVAE on cell-level batches: NB ELBO with a linear KL warm-up. The latent is checked
                    for posterior collapse (``latent_report``) on a fixed validation batch every ``eval_every``
                    steps; a dead latent aborts the run instead of silently training a vacuous flow.
Phase 2 (flow)      VAE frozen. Perturbation encoder + adaLN-Zero vector field learn the minibatch OT-CFM objective
                    plus the noise-scaled pseudobulk (NS-PB) moment loss. Weights are tracked with an EMA; every
                    ``eval_every`` steps the EMA model is scored on the VALIDATION split (flow loss, PDS,
                    Sinkhorn divergence, ...), best.pt follows ``train.monitor`` and early stopping watches
                    ``train.early_stop_metrics``.

This file never touches the TEST split: test numbers come from ``evaluate.py`` only. Validation is used twice
(GraphRidge alpha in the benchmark suite, and checkpoint selection here), so validation numbers are optimistic.

Resume restores weights, optimizer, EMA, grad-scaler, early-stopping state, counters and RNG exactly; the order of
training batches after a resume is NOT replayed (new shuffles), so a resumed run is statistically equivalent, not
bit-identical, to an uninterrupted one.

Mixed precision: ``train.amp = bf16`` is tested on CPU only; ``fp16`` (needs CUDA + GradScaler) and any CUDA path
are untested here. Latents, OT costs, regression targets, KL and the likelihood are always computed in fp32.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence

import numpy as np
import torch

from perturb_cfm.dataset import PerturbSeqDataModule
from perturb_cfm.metrics import EvalConfig, PerturbationEvaluator, PerturbCFMPredictor, metric_direction
from perturb_cfm.model import PerturbCFM
from perturb_cfm.utils import (
    EMA,
    CheckpointManager,
    ConfigError,
    ExperimentConfig,
    apply_overrides,
    get_device,
    get_logger,
    load_config,
    seed_everything,
)

__all__ = [
    "PosteriorCollapseError",
    "DataMismatchError",
    "EarlyStopping",
    "PerturbCFMTrainer",
    "LoadedRun",
    "load_trained_model",
    "resolve_checkpoint",
    "dm_fingerprint",
    "val_metric_mode",
    "main",
]

logger = logging.getLogger("perturb_cfm.train")  # not __name__: as a script that is "__main__", outside the handlers of "perturb_cfm"


class PosteriorCollapseError(RuntimeError):
    """The VAE latent carries (almost) no information: a flow model on it would be vacuous."""


class DataMismatchError(RuntimeError):
    """The data module rebuilt for a checkpoint differs from the one it was trained on."""


# =========================================================================== #
# Small utilities
# =========================================================================== #
_COLLAPSE_CONFIRM_CHECKS = 3  # consecutive dead latent reports (after KL warm-up) that abort Phase 1 early
_LOWER_IS_BETTER = ("flow_loss", "cfm", "nspb", "vae_nll", "vae_kl")
VAL_METRIC_NAMES = (
    "flow_loss", "cfm", "nspb", "pds", "pds_with_targets", "sinkhorn", "sinkhorn_skill", "pearson_w", "pearson_all",
    "pearson_top20", "pearson_top50", "ns_skill", "ns_rmse", "deg_auprc", "jaccard_top20", "sign_concordance",
    "lfc_spearman", "w1_top", "w2_top", "fano_err",
)  # fmt: skip
VALID_VAL_KEYS = frozenset(f"val/{n}" for n in VAL_METRIC_NAMES)


def val_metric_mode(key: str) -> str:
    """'min' or 'max' for a ``val/<name>`` key."""
    name = key.split("/", 1)[1]
    return "min" if name in _LOWER_IS_BETTER else metric_direction(name)


def _py(value: Any) -> Any:
    """numpy / torch scalars -> plain Python (torch.load(weights_only=True) and json reject the former)."""
    if isinstance(value, dict):
        return {str(k): _py(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_py(v) for v in value]
    if isinstance(value, (np.generic, torch.Tensor)) and np.ndim(value) == 0:
        return value.item()
    return value


def _json_safe(value: Any) -> Any:
    value = _py(value)
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def to_device(batch: Mapping[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def cosine_lr(step: int, total: int, warmup: int, base: float, min_ratio: float) -> float:
    """Linear warm-up to ``base`` then cosine decay to ``base * min_ratio``."""
    warmup = min(warmup, max(total // 2, 0))
    if warmup > 0 and step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(total - warmup, 1)
    return base * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0))))


def dm_fingerprint(dm: PerturbSeqDataModule) -> str:
    """Hash of everything that must be identical for a checkpoint to be evaluated on 'the same data':
    gene list, context names and the perturbation -> split assignment."""
    blob = json.dumps(
        {"genes": dm.gene_names, "contexts": dm.context_names, "assignment": dm.split_result.assignment}, sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


class _BatchStream:
    """Endless iterator over a DataLoader that advances the sampler epoch (fresh, reproducible shuffles)."""

    def __init__(self, loader: Any, start_epoch: int = 0) -> None:
        self.loader, self.epoch = loader, start_epoch

    def __iter__(self) -> Iterator[Any]:
        while True:
            sampler = getattr(self.loader, "batch_sampler", None)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(self.epoch)
            yield from self.loader
            self.epoch += 1


class EarlyStopping:
    """Stop when NONE of the monitored metrics improved by ``min_delta`` for ``patience`` consecutive evaluations.

    Each metric keeps its own best value and direction. NaN values never count as improvement. With few
    validation perturbations PDS moves in steps of 1/(n-1), so early stopping on it is mostly noise: keep
    ``patience`` generous and watch ``val/flow_loss`` too.
    """

    def __init__(self, metrics: Sequence[str], patience: int, min_delta: float) -> None:
        self.metrics = list(metrics)
        self.modes = {m: val_metric_mode(m) for m in self.metrics}
        self.patience, self.min_delta = patience, min_delta
        self.best: Dict[str, float] = {}
        self.rounds_without_improvement = 0

    def update(self, values: Mapping[str, float]) -> bool:
        """Register one evaluation. Returns True if any monitored metric improved."""
        improved = False
        for m in self.metrics:
            v = values.get(m, float("nan"))
            if v is None or not math.isfinite(v):
                continue
            ref = self.best.get(m)
            better = ref is None or (v > ref + self.min_delta if self.modes[m] == "max" else v < ref - self.min_delta)
            if better:
                self.best[m] = float(v)
                improved = True
        self.rounds_without_improvement = 0 if improved else self.rounds_without_improvement + 1
        return improved

    @property
    def should_stop(self) -> bool:
        return self.rounds_without_improvement >= self.patience

    def state_dict(self) -> Dict[str, Any]:
        return {"best": dict(self.best), "rounds": int(self.rounds_without_improvement)}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.best = {k: float(v) for k, v in state["best"].items()}
        self.rounds_without_improvement = int(state["rounds"])


# =========================================================================== #
# Trainer
# =========================================================================== #
class PerturbCFMTrainer:
    """Owns the model, optimisers, EMA, validation, checkpoints and logs of one run (see module docstring)."""

    def __init__(self, cfg: ExperimentConfig, datamodule: Optional[PerturbSeqDataModule] = None, device: Optional[str] = None) -> None:
        self.cfg = cfg
        self._validate_config()
        seed_everything(cfg.seed, cfg.deterministic)
        self.device = torch.device(device) if device else get_device(cfg.device)
        self.run_dir = cfg.run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        get_logger("perturb_cfm", log_file=self.run_dir / "train.log")
        tc = cfg.train
        self.amp_dtype = {"none": None, "bf16": torch.bfloat16, "fp16": torch.float16}[tc.amp]
        if tc.amp == "fp16" and self.device.type != "cuda":
            raise ConfigError("train.amp=fp16 needs a CUDA device (and GradScaler); use bf16 on CPU")
        if tc.amp == "bf16" and self.device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise ConfigError("this GPU does not support bf16; use train.amp=fp16 or none")
        self.scaler = torch.amp.GradScaler("cuda", enabled=(tc.amp == "fp16"))

        self.dm = datamodule if datamodule is not None else PerturbSeqDataModule(cfg.data, seed=cfg.seed).setup()
        self.fingerprint = dm_fingerprint(self.dm)
        self.model = PerturbCFM.from_datamodule(cfg.model, self.dm).to(self.device)
        cfg.save_yaml(self.run_dir / "config.yaml")
        self.dm.save_metadata(self.run_dir / "data")
        ckpt_dir = cfg.checkpoint_dir
        # separate directories: each CheckpointManager owns an index.json, and Phase-1 files must not be pruned by Phase 2
        self.ckpt1 = CheckpointManager(ckpt_dir / "phase1", keep_last=2, mode="min", prefix="vae")
        self.ckpt2 = CheckpointManager(ckpt_dir, keep_last=tc.keep_last, mode=tc.monitor_mode, prefix="flow")
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.latent_history: List[Dict[str, float]] = []
        self._dead_streak = 0
        self.global_step = 0
        n_val = len(self.dm.table.perturbations)
        logger.info(
            "run '%s' | device %s | amp %s | genes %d | contexts %d | params %s | data fingerprint %s",
            cfg.name, self.device, tc.amp, self.dm.n_genes, self.dm.n_contexts, self.model.parameter_summary(), self.fingerprint,
        )
        logger.info("perturbations total %d; per split/subgroup: %s", n_val, json.dumps(self.dm.split_result.counts()))
        if self.dm.is_synthetic:
            logger.warning("SYNTHETIC data: every metric from this run is a plumbing check, not biology.")

    # ------------------------------------------------------------------ config
    def _validate_config(self) -> None:
        tc = self.cfg.train
        if not tc.freeze_vae_in_flow:
            raise NotImplementedError(
                "train.freeze_vae_in_flow=false (joint fine-tuning of the VAE during flow training) is not implemented. "
                "Set it to true; joint training would also need a VAE loss in Phase 2 and its own validation."
            )
        for key in [tc.monitor, *tc.early_stop_metrics]:
            if key not in VALID_VAL_KEYS:
                raise ConfigError(f"unknown validation metric '{key}'. Valid keys: {sorted(VALID_VAL_KEYS)}")
        if val_metric_mode(tc.monitor) != tc.monitor_mode:
            raise ConfigError(f"train.monitor '{tc.monitor}' should be monitored with mode '{val_metric_mode(tc.monitor)}', not '{tc.monitor_mode}'")

    def _autocast(self) -> Any:
        if self.amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype)

    # ------------------------------------------------------------------ logging / checkpoints
    def _record(self, **fields: Any) -> None:
        with open(self.metrics_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(_json_safe(fields)) + "\n")

    def _versions(self) -> Dict[str, str]:
        return {k: str(v) for k, v in {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__, "platform": platform.platform()}.items()}  # torch.__version__ is a str SUBCLASS: not weights_only-safe

    def _state(self, phase: int, phase_step: int, optimizer: torch.optim.Optimizer, ema: Optional[EMA], early: Optional[EarlyStopping], val: Optional[Mapping[str, float]]) -> Dict[str, Any]:
        return {
            "model": self.model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "ema": ema.state_dict() if ema is not None else {},
            "scaler": self.scaler.state_dict(),
            "early_stop": early.state_dict() if early is not None else {},
            "phase": int(phase),
            "phase_step": int(phase_step),
            "global_step": int(self.global_step),
            "config": _py(self.cfg.to_dict()),
            "fingerprint": self.fingerprint,
            "val_metrics": _py(dict(val or {})),
            "versions": self._versions(),
        }

    def _load_resume(self, resume: Optional[str]) -> Optional[Dict[str, Any]]:
        if not resume:
            return None
        if resume == "auto":
            manager = self.ckpt2 if self.ckpt2.latest_path is not None else self.ckpt1
            if manager.latest_path is None:
                logger.info("resume=auto: no checkpoint found, starting fresh")
                return None
            state = manager.load("latest", map_location=self.device, restore_rng=True)
        else:
            state = CheckpointManager(Path(resume).parent, keep_last=1).load(Path(resume), map_location=self.device, restore_rng=True)
        if state["fingerprint"] != self.fingerprint:
            raise DataMismatchError(f"checkpoint was trained on different data (fingerprint {state['fingerprint']} != {self.fingerprint})")
        if state["config"]["model"] != _py(self.cfg.to_dict())["model"]:
            raise ConfigError("the model section of the config differs from the checkpoint's; resume needs an identical architecture")
        self.model.load_state_dict(state["model"], strict=True)
        self.global_step = int(state["global_step"])
        logger.info("resumed from phase %d step %d (global %d)", state["phase"], state["phase_step"], self.global_step)
        return state

    # ------------------------------------------------------------------ latent check (Phase 1)
    def _val_cells(self) -> Dict[str, torch.Tensor]:
        if not hasattr(self, "_val_cells_cache"):
            ds = self.dm.datasets["val"]
            pos = np.unique(np.linspace(0, len(ds) - 1, min(1024, len(ds))).astype(np.int64))
            self._val_cells_cache = ds.get_cells(pos)
        return {k: v.to(self.device) for k, v in self._val_cells_cache.items()}

    def _latent_check(self, step: int, after_warmup: bool, final: bool) -> Dict[str, float]:
        cells = self._val_cells()
        report = self.model.vae.latent_report(cells["lognorm"], cells["context"])
        self.latent_history.append({"step": step, **report})
        self._record(phase=1, step=step, split="val", **{f"latent/{k}": v for k, v in report.items()})
        logger.info("latent report @%d: %d/%d active dims, KL/cell %.2f", step, int(report["active_units"]), self.model.vae.latent_dim, report["kl_per_cell"])
        floor = self.cfg.train.min_active_frac
        # Early in training z is legitimately unused (the decoder has not learned to read it yet), so a single dead
        # reading proves nothing. Abort mid-run only when it persists over several checks after the KL warm-up.
        self._dead_streak = self._dead_streak + 1 if (after_warmup and report["active_units"] == 0) else 0
        if self._dead_streak >= _COLLAPSE_CONFIRM_CHECKS:
            raise PosteriorCollapseError(
                f"posterior collapse at step {step}: 0/{self.model.vae.latent_dim} active latent dims in {self._dead_streak} consecutive "
                f"checks after the KL warm-up. Lower model.vae.beta_kl (now {self.cfg.model.vae.beta_kl}), lengthen "
                "train.kl_warmup_steps, or check the data."
            )
        if final and report["active_frac"] < floor:
            raise PosteriorCollapseError(
                f"Phase 1 ended with {report['active_frac']:.0%} active latent dims (< train.min_active_frac={floor:.0%}); "
                "refusing to train the flow on a mostly-dead latent. Lower model.vae.beta_kl or train longer."
            )
        return report

    # ------------------------------------------------------------------ Phase 1
    @torch.no_grad()
    def _validate_vae(self) -> Dict[str, float]:
        was = self.model.training
        self.model.eval()
        nll, kl, n = 0.0, 0.0, 0
        with torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else []):
            torch.manual_seed(self.cfg.seed + 4321)
            for i, batch in enumerate(self.dm.vae_dataloader("val")):
                if i >= self.cfg.train.n_val_batches:
                    break
                out = self.model.vae_loss(to_device(batch, self.device))
                nll, kl, n = nll + float(out["nll"]), kl + float(out["kl"]), n + 1
        self.model.train(was)
        return {"val/vae_nll": nll / max(n, 1), "val/vae_kl": kl / max(n, 1)}

    def train_vae(self, start_step: int = 0, state: Optional[Mapping[str, Any]] = None) -> Dict[str, float]:
        tc, vcfg = self.cfg.train, self.cfg.model.vae
        if tc.vae_steps == 0:
            logger.warning("train.vae_steps = 0: Phase 1 skipped, no collapse check is possible")
            return {}
        self.model.freeze_vae(False)
        self.model.train()
        opt = torch.optim.AdamW(self.model.vae_parameters(), lr=tc.vae_lr, weight_decay=tc.weight_decay)
        if state is not None and state["phase"] == 1:
            opt.load_state_dict(state["optimizer"])
            self.scaler.load_state_dict(state["scaler"])
        stream = iter(_BatchStream(self.dm.vae_dataloader("train")))
        last: Dict[str, float] = {}
        t0 = time.time()
        for step in range(start_step, tc.vae_steps):
            lr = cosine_lr(step, tc.vae_steps, tc.warmup_steps, tc.vae_lr, tc.min_lr_ratio)
            for group in opt.param_groups:
                group["lr"] = lr
            beta = vcfg.beta_kl * (min(1.0, (step + 1) / tc.kl_warmup_steps) if tc.kl_warmup_steps > 0 else 1.0)
            batch = to_device(next(stream), self.device)
            with self._autocast():
                out = self.model.vae_loss(batch, beta)
            loss = out["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite VAE loss at step {step}; lower train.vae_lr or check the data")
            opt.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(opt)
            grad = torch.nn.utils.clip_grad_norm_(self.model.vae_parameters(), tc.grad_clip)
            self.scaler.step(opt)
            self.scaler.update()
            self.global_step += 1
            done = step + 1
            if done % tc.log_every == 0 or done == tc.vae_steps:
                last = {"loss": float(loss), "nll": float(out["nll"]), "kl": float(out["kl"]), "beta": beta, "lr": lr, "grad_norm": float(grad)}
                self._record(phase=1, step=done, split="train", **last)
                logger.info("[VAE %d/%d] nll %.2f kl %.2f beta %.4f lr %.2e (%.1f it/s)", done, tc.vae_steps, last["nll"], last["kl"], beta, lr, (done - start_step) / (time.time() - t0))
            warmed = done >= tc.kl_warmup_steps
            if done % tc.eval_every == 0 and done < tc.vae_steps:
                val = self._validate_vae()
                self._record(phase=1, step=done, split="val", **val)
                self._latent_check(done, after_warmup=warmed, final=False)
            if done % tc.checkpoint_every == 0 and done < tc.vae_steps:
                self.ckpt1.save(done, self._state(1, done, opt, None, None, None))
        val = self._validate_vae()
        self._record(phase=1, step=tc.vae_steps, split="val", **val)
        report = self._latent_check(tc.vae_steps, after_warmup=tc.vae_steps >= tc.kl_warmup_steps, final=True)
        self.ckpt1.save(tc.vae_steps, self._state(1, tc.vae_steps, opt, None, None, val))
        return {**val, **{f"latent/{k}": v for k, v in report.items()}}

    # ------------------------------------------------------------------ Phase 2
    def _build_val_evaluator(self) -> PerturbationEvaluator:
        tc = self.cfg.train
        evaluator = PerturbationEvaluator(self.dm, "val", EvalConfig(max_cells=tc.val_max_cells, seed=self.cfg.seed))
        n_perts = len({s.key for s in evaluator.summaries})
        if n_perts < 10:
            logger.warning(
                "only %d validation perturbations: PDS moves in steps of ~1/%d, so early stopping on val/pds is mostly noise. "
                "Keep an eye on val/flow_loss.", n_perts, max(n_perts - 1, 1),
            )
        return evaluator

    @torch.no_grad()
    def validate_flow(self, val_loader: Any, evaluator: PerturbationEvaluator, ema: EMA) -> Dict[str, float]:
        """EMA weights, eval mode, fixed validation batches and a fixed RNG: eval-to-eval changes reflect the weights only."""
        tc = self.cfg.train
        was = self.model.training
        self.model.eval()
        devices = [self.device] if self.device.type == "cuda" else []
        with ema.average_parameters(self.model), torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.cfg.seed + 1234)
            totals: Dict[str, float] = {"loss": 0.0, "cfm": 0.0, "nspb": 0.0}
            n = 0
            for batch in val_loader:
                out = self.model.flow_loss(to_device(batch, self.device), lambda_nspb=tc.lambda_nspb, nspb_variance_floor=tc.nspb_variance_floor)
                for k in totals:
                    totals[k] += float(out.get(k, torch.zeros(())))
                n += 1
            result = evaluator.evaluate(PerturbCFMPredictor(self.model, seed=self.cfg.seed, name="PerturbCFM"))
        self.model.train(was)
        metrics = {"val/flow_loss": totals["loss"] / max(n, 1), "val/cfm": totals["cfm"] / max(n, 1), "val/nspb": totals["nspb"] / max(n, 1)}
        summary = result.summary().loc["all"]
        for name in VAL_METRIC_NAMES:
            if name in summary.index and name not in ("flow_loss", "cfm", "nspb"):
                metrics[f"val/{name}"] = float(summary[name])
        metrics["val/n_perturbations"] = float(summary["n_perturbations"])
        return metrics

    def train_flow(self, start_step: int = 0, state: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        tc = self.cfg.train
        if tc.flow_steps == 0:
            logger.warning("train.flow_steps = 0: Phase 2 skipped")
            return {}
        # order matters: freeze -> optimizer / EMA (EMA tracks only parameters with requires_grad) -> load their states
        self.model.freeze_vae(True)
        self.model.train()
        opt = torch.optim.AdamW(self.model.flow_parameters(), lr=tc.flow_lr, weight_decay=tc.weight_decay)
        ema = EMA(self.model, decay=tc.ema_decay).to(self.device)
        early = EarlyStopping(tc.early_stop_metrics, tc.patience, tc.min_delta)
        if state is not None and state["phase"] == 2:
            opt.load_state_dict(state["optimizer"])
            ema.load_state_dict(state["ema"])
            self.scaler.load_state_dict(state["scaler"])
            early.load_state_dict(state["early_stop"])
        evaluator = self._build_val_evaluator()
        val_loader = self.dm.flow_dataloader("val", num_batches=tc.n_val_batches, shuffle=False)
        train_loader = self.dm.flow_dataloader("train")
        stream = iter(_BatchStream(train_loader, start_epoch=start_step // max(len(train_loader), 1)))
        base = self.global_step - start_step
        stopped, last_val, t0, done = False, {}, time.time(), start_step
        for step in range(start_step, tc.flow_steps):
            lr = cosine_lr(step, tc.flow_steps, tc.warmup_steps, tc.flow_lr, tc.min_lr_ratio)
            for group in opt.param_groups:
                group["lr"] = lr
            batch = to_device(next(stream), self.device)
            with self._autocast():
                out = self.model.flow_loss(batch, lambda_nspb=tc.lambda_nspb, nspb_variance_floor=tc.nspb_variance_floor)
            loss = out["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite flow loss at step {step}; lower train.flow_lr or check the data")
            opt.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(opt)
            grad = torch.nn.utils.clip_grad_norm_(self.model.flow_parameters(), tc.grad_clip)
            scale_before = self.scaler.get_scale()
            self.scaler.step(opt)
            self.scaler.update()
            if self.scaler.get_scale() >= scale_before:  # a skipped (inf) fp16 step must not update the EMA
                ema.update(self.model)
            self.global_step = base + step + 1
            done = step + 1
            if done % tc.log_every == 0 or done == tc.flow_steps:
                rec = {k: float(v) for k, v in out.items()}
                rec.update(lr=lr, grad_norm=float(grad))
                self._record(phase=2, step=done, split="train", **rec)
                logger.info("[flow %d/%d] cfm %.4f nspb %.3f |v| %.3f |u| %.3f ot-ratio %.2f lr %.2e (%.1f it/s)", done, tc.flow_steps, rec["cfm"], rec.get("nspb", float("nan")), rec["velocity_norm"], rec["target_norm"], rec["ot_cost_ratio"], lr, (done - start_step) / (time.time() - t0))
            is_last = done == tc.flow_steps
            if done % tc.eval_every == 0 or is_last:
                last_val = self.validate_flow(val_loader, evaluator, ema)
                self._record(phase=2, step=done, split="val", **last_val)
                early.update(last_val)
                monitor_value = last_val.get(tc.monitor)
                logger.info("val @%d: %s | no-improvement rounds %d/%d", done, {k: round(v, 4) for k, v in last_val.items() if k in (tc.monitor, "val/flow_loss", *tc.early_stop_metrics)}, early.rounds_without_improvement, tc.patience)
                stopped = early.should_stop
                if stopped or is_last or done % tc.checkpoint_every == 0 or self._is_new_best(monitor_value):
                    self.ckpt2.save(self.global_step, self._state(2, done, opt, ema, early, last_val), metric=monitor_value)
                if stopped:
                    logger.warning("early stopping at step %d: no improvement in %s for %d evaluations", done, tc.early_stop_metrics, tc.patience)
                    break
            elif done % tc.checkpoint_every == 0:
                self.ckpt2.save(self.global_step, self._state(2, done, opt, ema, early, last_val), metric=None)
        return {"steps_done": done, "stopped_early": stopped, "best": self.ckpt2.best, "last_val": last_val}

    def _is_new_best(self, value: Optional[float]) -> bool:
        return value is not None and math.isfinite(value) and self.ckpt2._is_better(float(value))

    # ------------------------------------------------------------------ orchestration
    def fit(self, resume: Optional[str] = None) -> Dict[str, Any]:
        state = self._load_resume(resume)
        summary: Dict[str, Any] = {"name": self.cfg.name, "fingerprint": self.fingerprint, "synthetic": bool(self.dm.is_synthetic)}
        if state is None or state["phase"] == 1:
            summary["phase1"] = self.train_vae(state["phase_step"] if state else 0, state)
            state = None
        summary["phase2"] = self.train_flow(state["phase_step"] if state else 0, state)
        (self.run_dir / "train_summary.json").write_text(json.dumps(_json_safe(summary), indent=1), encoding="utf-8")
        logger.info("done. best checkpoint: %s | next: python evaluate.py --run-dir %s", self.ckpt2.best, self.run_dir)
        return summary


# =========================================================================== #
# Loading a trained model (shared with evaluate.py)
# =========================================================================== #
class LoadedRun:
    """A trained model together with the config and data it was trained on."""

    def __init__(self, model: PerturbCFM, cfg: ExperimentConfig, dm: PerturbSeqDataModule, state: Dict[str, Any], weights_used: str, path: Path) -> None:
        self.model, self.cfg, self.dm, self.state, self.weights_used, self.path = model, cfg, dm, state, weights_used, path


def resolve_checkpoint(checkpoint: Optional[str] = None, run_dir: Optional[str] = None, which: str = "best") -> Path:
    """A checkpoint file, or ``<run_dir>/checkpoints/{best,latest}``."""
    if checkpoint:
        path = Path(checkpoint)
    elif run_dir:
        # The saved config stores a RELATIVE output_dir ("runs"), which only resolves from the project root, so prefer the
        # directory we were handed. Use the config only when checkpoints were redirected (train.checkpoint_dir, e.g. out of OneDrive).
        ckpt_dir = Path(run_dir) / "checkpoints"
        cfg_path = Path(run_dir) / "config.yaml"
        if not ckpt_dir.exists() and cfg_path.exists():
            ckpt_dir = load_config(cfg_path).checkpoint_dir
        manager = CheckpointManager(ckpt_dir, keep_last=1)
        found = manager.best_path if which == "best" else manager.latest_path
        if found is None:
            raise FileNotFoundError(f"no '{which}' checkpoint in {ckpt_dir}")
        path = found
    else:
        raise ValueError("give --checkpoint or --run-dir")
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def load_trained_model(
    checkpoint: Path,
    *,
    overrides: Optional[Sequence[str]] = None,
    weights: str = "ema",
    device: str = "auto",
    datamodule: Optional[PerturbSeqDataModule] = None,
) -> LoadedRun:
    """Rebuild config + data module + model from a checkpoint (NOT from the current YAML) and load its weights.

    ``weights="ema"`` copies the EMA shadow into the model (what validation selected on); ``"raw"`` keeps the raw
    weights. The rebuilt data must match the training data (gene list, contexts, split assignment) or a
    `DataMismatchError` is raised.
    """
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    raw = apply_overrides(dict(state["config"]), overrides) if overrides else dict(state["config"])
    cfg = ExperimentConfig.from_dict(raw)
    dm = datamodule if datamodule is not None else PerturbSeqDataModule(cfg.data, seed=cfg.seed).setup()
    if dm_fingerprint(dm) != state["fingerprint"]:
        raise DataMismatchError(
            f"data rebuilt from the checkpoint's config differs from the training data (fingerprint {dm_fingerprint(dm)} != {state['fingerprint']}). "
            "Check data.h5ad_path (relative paths depend on the working directory), the seed and the split settings."
        )
    dev = get_device(device if device != "auto" else cfg.device)
    model = PerturbCFM.from_datamodule(cfg.model, dm)
    model.load_state_dict(state["model"], strict=True)
    model.to(dev).freeze_vae(True)
    used = "raw"
    if weights == "ema":
        if state.get("ema"):
            ema = EMA(model, decay=cfg.train.ema_decay)
            ema.load_state_dict(state["ema"])
            ema.copy_to(model)
            used = "ema"
        else:
            logger.warning("checkpoint has no EMA weights (Phase-1 checkpoint?); using raw weights")
    model.eval()
    return LoadedRun(model, cfg, dm, state, used, Path(checkpoint))


# =========================================================================== #
# CLI
# =========================================================================== #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train PerturbCFM (two-phase: NB-VAE warm-up, then OT-CFM + NS-PB).")
    p.add_argument("--config", default="configs/config.yaml", help="YAML config (run from the project root: paths are relative to the CWD)")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE", help="dotted override, e.g. train.flow_steps=5000 (repeatable)")
    p.add_argument("--resume", default=None, help="'auto' (latest checkpoint of this run) or a checkpoint path")
    p.add_argument("--device", default=None, help="override cfg.device (auto|cpu|cuda|cuda:N|mps)")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    trainer = PerturbCFMTrainer(cfg, device=args.device)
    try:
        trainer.fit(resume=args.resume)
    except PosteriorCollapseError as exc:
        logger.error("%s", exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
