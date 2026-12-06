#!/usr/bin/env python
"""Standalone evaluation of a trained PerturbCFM against the baselines.

    python evaluate.py --run-dir runs/perturbcfm_synthetic [--which best|latest] [--split test]
    python evaluate.py --checkpoint path/to/flow_step00020000.pt --split test --weights ema

Everything is rebuilt from the CHECKPOINT (its stored config, not the current YAML); only explicit ``--set`` overrides
apply. The rebuilt data must match the training data (gene list + split assignment fingerprint) or the script stops.
The same ``PerturbationBenchmarkSuite`` scores PerturbCFM, its no-flow ablation, ControlMean, TrainMean, Additive,
GraphRidge and the split-half noise ceiling on identical inputs.

Reading the tables
------------------
* Cells are mean +/- SEM over PERTURBATIONS (contexts averaged first); ``n`` is in each block title. ``*`` marks the
  best competitor per column (the noise ceiling and the no-flow ablation are references and never marked).
* Paired differences are PerturbCFM minus a comparator, oriented so that POSITIVE = PerturbCFM better, with a 95%
  percentile bootstrap over perturbations. No multiple-comparison correction and no significance stars: with the
  handful of perturbations typical for one OOD subgroup, intervals are wide and that is the honest message.
* ``Gain vs Additive`` = 1 - SSE(prediction) / SSE(sum of the training singletons) over non-target genes: positive = closer to the data
  than additivity. Defined only for combinations whose every target has a training singleton (``combo_seen2``), so it is "—" in the
  other blocks and the "all" block shows combo_seen2 only (``n=`` marks it). Additive scores exactly 0. ``gain_add_ceiling`` (in the
  per-condition CSVs) is the score of an oracle that knows the true mean shift: an UPPER BOUND (the additive reference itself carries the noise of its singletons).
  The mean of ``Gain vs Additive`` is capped at 1 but unbounded below, so a few combinations where additivity is nearly perfect can dominate it: read it
  next to ``Beats Additive`` = the FRACTION of combinations predicted better than the sum of singles (0 for Additive itself, which never beats itself).
* Tier 3 (S_eps skill, W1, Fano) uses at most ``--tier3-max-cells`` cells per side, a seeded subsample identical for every predictor.
  Those numbers depend on that cap (finite-sample bias), so compare them only across runs with the same value (it is in info.json).
* ``test`` is the default. ``val`` was used for checkpoint selection and the GraphRidge penalty, so its numbers are
  optimistic. The split-half ceiling is only meaningful for correlation / rank metrics (see metrics.py).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from perturb_cfm.utils import get_logger
from perturb_cfm.metrics import BenchmarkReport, EvalConfig, PerturbationBenchmarkSuite, PerturbCFMPredictor, metric_direction
from train import DataMismatchError, load_trained_model, resolve_checkpoint

_ASCII_FALLBACK = {"↑": "[up]", "↓": "[down]", "±": "+/-", "ε": "eps", "—": "-"}


def _console_supports_unicode() -> bool:
    """False on e.g. a cp1254 / cp1252 Windows console that cannot encode the arrows and +/- signs used in the tables."""
    try:
        "".join(_ASCII_FALLBACK).encode(sys.stdout.encoding or "ascii")
        return True
    except (UnicodeEncodeError, LookupError):
        return False


def printable(text: str) -> str:
    """Terminal-safe text. Files (markdown / CSV) always keep the Unicode; only what is printed is downgraded."""
    if _console_supports_unicode():
        return text
    for k, v in _ASCII_FALLBACK.items():
        text = text.replace(k, v)
    return text.encode("ascii", "replace").decode("ascii")


SUBGROUPS = ("unseen_single", "combo_seen0", "combo_seen1", "combo_seen2")
MODEL_NAME = "PerturbCFM"
REFERENCE_PREFIXES = ("NoiseCeiling", f"{MODEL_NAME}[no flow]")


def display_metrics(top_k: int) -> List[Tuple[str, str]]:
    return [
        ("ns_skill", "NS-skill ↑"),
        ("pearson_w", "LFC r (w) ↑"),
        (f"pearson_top{top_k}", f"LFC r top{top_k} ↑"),
        ("deg_auprc", "DEG AUPRC ↑"),
        (f"jaccard_top{top_k}", f"Jaccard@{top_k} ↑"),
        ("pds", "PDS ↑"),
        ("gain_add", "Gain vs Additive ↑"),
        ("beats_add", "Beats Additive ↑"),
        ("sinkhorn_skill", "S_ε skill ↑"),
        ("w1_top", "W1 top ↓"),
        ("fano_err", "Fano err ↓"),
    ]


# =========================================================================== #
# Tables
# =========================================================================== #
def _fmt(mean: float, sem: float) -> str:
    if mean is None or not math.isfinite(mean):
        return "—"
    return f"{mean:.3f} ± {sem:.3f}" if sem is not None and math.isfinite(sem) else f"{mean:.3f} ± —"


def subgroup_table(report: BenchmarkReport, subgroup: str, metrics: Sequence[Tuple[str, str]]) -> Dict[str, Any]:
    """One block: rows = predictors, columns = metrics. Returns strings, the 'best' mask, raw means and n."""
    names = list(report.results)
    text = pd.DataFrame(index=names, columns=[h for _, h in metrics], dtype=object)
    means = pd.DataFrame(index=names, columns=[k for k, _ in metrics], dtype=float)
    n = int(report.results[MODEL_NAME].summary()["n_perturbations"].get(subgroup, 0)) if MODEL_NAME in report.results else 0
    for name, res in report.results.items():
        summ, sem = res.summary(), res.summary_sem()
        pp = res.per_perturbation()
        cols = [k for k, _ in metrics if k in pp.columns]
        counts = pp.groupby("subgroup")[cols].count()  # perturbations for which the metric is DEFINED (e.g. DEG AUPRC needs >= 1 DEG)
        counts.loc["all"] = pp[cols].count()
        for key, header in metrics:
            if subgroup in summ.index and key in summ.columns:
                m, s = float(summ.loc[subgroup, key]), float(sem.loc[subgroup, key]) if subgroup in sem.index else float("nan")
                k = int(counts.loc[subgroup, key]) if key in counts.columns else 0
            else:
                m, s, k = float("nan"), float("nan"), 0
            note = f" (n={k})" if 0 < k < n else ""  # the cell averages fewer perturbations than the block title says
            text.loc[name, header], means.loc[name, key] = _fmt(m, s) + note, m
    best = pd.DataFrame(False, index=names, columns=text.columns)
    competitors = [r for r in names if not r.startswith(REFERENCE_PREFIXES)]
    for key, header in metrics:
        col = means.loc[competitors, key].dropna()
        if len(col):
            winner = col.idxmin() if metric_direction(key) == "min" else col.idxmax()
            best.loc[winner, header] = True
    return {"text": text, "best": best, "means": means, "n": n}


def paired_table(report: BenchmarkReport, metrics: Sequence[Tuple[str, str]], n_boot: int, seed: int) -> pd.DataFrame:
    """PerturbCFM minus each comparator (positive = PerturbCFM better), bootstrap over perturbations."""
    rows = []
    comparators = [r for r in report.results if r != MODEL_NAME and not r.startswith("NoiseCeiling")]
    columns = ("all", *SUBGROUPS)
    for comp in comparators:
        for key, header in metrics:
            row: Dict[str, Any] = {"comparator": comp, "metric": header}
            for sg in columns:
                res = report.paired(MODEL_NAME, comp, key, n_boot=n_boot, seed=seed, subgroup=None if sg == "all" else sg)
                row[sg] = (
                    f"n={res['n_perturbations']}: too few"
                    if res["n_perturbations"] < 3
                    else f"{res['mean_diff']:+.3f} [{res['ci_low']:+.3f}, {res['ci_high']:+.3f}] n={res['n_perturbations']}"
                )
                row[f"{sg}_raw"] = res
            rows.append(row)
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame, index: bool = True, bold: Optional[pd.DataFrame] = None) -> str:
    cols = ([df.index.name or ""] if index else []) + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for idx, row in df.iterrows():
        cells = [str(idx)] if index else []
        for c in df.columns:
            v = str(row[c])
            cells.append(f"**{v}**" if bold is not None and bool(bold.loc[idx, c]) else v)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def header_lines(info: Dict[str, Any]) -> List[str]:
    lines = []
    if info["synthetic"]:
        lines.append("SYNTHETIC DATA: smoke test only. These numbers say nothing about biology (the priors are derived from the planted truth).")
    if info.get("tier1_warning"):
        lines.append(f"WARNING (Tier 1): {info['tier1_warning']}")
    if info["split"] == "val":
        lines.append("WARNING: validation split. It was used for checkpoint selection and the GraphRidge penalty, so these numbers are optimistic.")
    lines += [
        f"checkpoint: {info['checkpoint']} (phase {info['phase']}, step {info['step']}) | weights: {info['weights']} | split: {info['split']}",
        f"target genes excluded from gene-wise metrics: {info['exclude_targets']} | tau0^2 = {info['tau0_sq']:.4g} | guidance weight: {info['guidance']} | solver: {info['solver']} | NB draws per cell: {info['n_count_samples']}",
        f"perturbations per subgroup ({info['split']}): {info['n_per_subgroup']} | Tier 3 cells per side (cap): {info['tier3_max_cells']}",
        "Gain vs Additive / Beats Additive: only for combinations with every target seen as a training singleton (combo_seen2); '—' elsewhere by design. Read the mean gain next to the fraction that beats Additive.",
        "Cells = mean ± SEM over perturbations (contexts averaged first); * = best competitor per column; no multiple-comparison correction.",
    ]
    return lines


# =========================================================================== #
# Rendering
# =========================================================================== #
def render_plain(info: Dict[str, Any], blocks: Dict[str, Dict[str, Any]], paired: pd.DataFrame) -> str:
    out = list(header_lines(info))
    for sg, block in blocks.items():
        out.append(f"\n== {sg}  (n = {block['n']} perturbations) ==")
        if block["n"] == 0:
            out.append("no perturbations in this subgroup of this split")
            continue
        shown = block["text"].copy()
        for h in shown.columns:
            shown[h] = [f"{v}{'*' if block['best'].loc[i, h] else ''}" for i, v in shown[h].items()]
        out.append(shown.to_string())
    out.append("\n== PerturbCFM minus comparator (positive = PerturbCFM better; mean [95% bootstrap CI] over perturbations) ==")
    out.append(paired[[c for c in paired.columns if not c.endswith("_raw")]].to_string(index=False))
    return printable("\n".join(out))


def render_markdown(info: Dict[str, Any], blocks: Dict[str, Dict[str, Any]], paired: pd.DataFrame) -> str:
    out = ["# PerturbCFM evaluation", ""] + [f"> {line}" for line in header_lines(info)]
    for sg, block in blocks.items():
        out += ["", f"## {sg} (n = {block['n']} perturbations)", ""]
        out.append(to_markdown(block["text"], bold=block["best"]) if block["n"] else "_no perturbations in this subgroup of this split_")
    out += ["", "## PerturbCFM minus comparator", "", "Positive = PerturbCFM better; mean [95% bootstrap CI over perturbations].", ""]
    out.append(to_markdown(paired[[c for c in paired.columns if not c.endswith("_raw")]], index=False))
    return "\n".join(out) + "\n"


def render_rich(info: Dict[str, Any], blocks: Dict[str, Dict[str, Any]], paired: pd.DataFrame) -> None:
    from rich.console import Console
    from rich.markup import escape as rich_escape
    from rich.table import Table

    console = Console()
    for line in header_lines(info):
        flagged = line.startswith("SYNTHETIC") or line.startswith("WARNING")
        console.print(f"[bold red]{rich_escape(printable(line))}[/]" if flagged else rich_escape(printable(line)), highlight=False)
    for sg, block in blocks.items():
        table = Table(title=printable(f"{sg}  (n = {block['n']} perturbations)"), title_justify="left", header_style="bold")
        if block["n"] == 0:
            console.print(f"\n[bold]{sg}[/]: no perturbations in this subgroup of this split")
            continue
        table.add_column("predictor", no_wrap=True)
        for h in block["text"].columns:
            table.add_column(printable(h), justify="right")
        for name in block["text"].index:
            cells = []
            for h in block["text"].columns:
                v = rich_escape(printable(block["text"].loc[name, h]))
                cells.append(f"[bold green]{v}*[/]" if block["best"].loc[name, h] else v)
            dim = name.startswith(REFERENCE_PREFIXES)
            label = rich_escape(name)
            table.add_row(f"[dim]{label}[/]" if dim else label, *cells)
        console.print()
        console.print(table)
    table = Table(title=rich_escape("PerturbCFM minus comparator (positive = PerturbCFM better; mean [95% bootstrap CI] over perturbations)"), title_justify="left", header_style="bold")
    for c in [c for c in paired.columns if not c.endswith("_raw")]:
        table.add_column(printable(c), justify="left" if c in ("comparator", "metric") else "right")
    for _, row in paired.iterrows():
        table.add_row(*[rich_escape(printable(str(row[c]))) for c in paired.columns if not c.endswith("_raw")])
    console.print()
    console.print(table)


# =========================================================================== #
# CLI
# =========================================================================== #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate a trained PerturbCFM against all baselines on the OOD splits.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", help="checkpoint file")
    src.add_argument("--run-dir", help="run directory written by train.py (uses --which)")
    p.add_argument("--which", choices=["best", "latest"], default="best")
    p.add_argument("--split", choices=["test", "val"], default="test")
    p.add_argument("--weights", choices=["ema", "raw"], default="ema", help="evaluate the weights validation selected on (EMA by default)")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE", help="override the CHECKPOINT's config, e.g. data.h5ad_path=... or model.ode.solver=rk4")
    p.add_argument("--device", default="auto")
    p.add_argument("--guidance-weight", type=float, default=None, help="CFG weight (default: the stored config's cfg.guidance_weight)")
    p.add_argument("--n-count-samples", type=int, default=4, help="NB count draws per control cell for pseudobulk shifts")
    p.add_argument("--max-cells", type=int, default=500, help="control cells per condition every predictor sees (Tier 1-2 shifts)")
    p.add_argument("--tier3-max-cells", type=int, default=200, help="cells per side in Tier 3 (seeded subsample, same for all predictors); lower = faster, more finite-sample bias")
    p.add_argument("--no-tier3", action="store_true", help="skip the distributional (Sinkhorn / W1 / Fano) metrics")
    p.add_argument("--include-targets", action="store_true", help="do NOT exclude the perturbed genes from gene-wise metrics")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default=None, help="output directory (default: <run>/eval/<split>)")
    p.add_argument("--format", choices=["rich", "plain"], default="rich")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    with contextlib.suppress(AttributeError, ValueError):
        sys.stdout.reconfigure(errors="replace")  # never crash on an unencodable character in the console
    get_logger("perturb_cfm")  # INFO handler: shows the per-predictor progress counter
    ckpt = resolve_checkpoint(args.checkpoint, args.run_dir, args.which)
    try:
        run = load_trained_model(ckpt, overrides=args.overrides, weights=args.weights, device=args.device)
    except DataMismatchError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 3
    cfg, dm = run.cfg, run.dm
    eval_cfg = EvalConfig(max_cells=args.max_cells, tier3_max_cells=args.tier3_max_cells, tier3=not args.no_tier3, exclude_targets=not args.include_targets, seed=args.seed)
    suite = PerturbationBenchmarkSuite(dm, eval_cfg)
    predictor = PerturbCFMPredictor(run.model, guidance_weight=args.guidance_weight, n_count_samples=args.n_count_samples, seed=args.seed, name=MODEL_NAME)
    with torch.no_grad():
        report = suite.run({MODEL_NAME: predictor}, split=args.split)

    metrics = [(k, h) for k, h in display_metrics(eval_cfg.top_k[0]) if any(k in r.per_condition.columns for r in report.results.values())]
    blocks = {sg: subgroup_table(report, sg, metrics) for sg in (*SUBGROUPS, "all")}
    paired = paired_table(report, metrics, args.n_boot, args.seed)
    model_res = report.results[MODEL_NAME]
    info = {
        "synthetic": report.synthetic,
        "split": args.split,
        "checkpoint": str(ckpt),
        "phase": run.state["phase"],
        "step": run.state["phase_step"],
        "weights": run.weights_used,
        "exclude_targets": eval_cfg.exclude_targets,
        "tau0_sq": float(model_res.meta["tau0_sq"]),
        "tier1_warning": model_res.meta.get("tier1_warning"),
        "guidance": args.guidance_weight if args.guidance_weight is not None else cfg.model.cfg.guidance_weight,
        "solver": cfg.model.ode.solver,
        "n_count_samples": args.n_count_samples,
        "n_per_subgroup": {sg: blocks[sg]["n"] for sg in SUBGROUPS},
        "tier3_max_cells": model_res.meta.get("tier3_max_cells"),
        "max_cells": args.max_cells,
    }

    out = Path(args.output) if args.output else (Path(args.run_dir) if args.run_dir else ckpt.parent.parent) / "eval" / args.split
    out.mkdir(parents=True, exist_ok=True)
    report.save(out)
    for sg, block in blocks.items():
        block["means"].to_csv(out / f"means_{sg}.csv")
        block["text"].to_csv(out / f"table_{sg}.csv")
    paired[[c for c in paired.columns if not c.endswith("_raw")]].to_csv(out / "paired_vs_perturbcfm.csv", index=False)
    (out / "report.md").write_text(render_markdown(info, blocks, paired), encoding="utf-8")
    (out / "info.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")

    if args.format == "rich":
        try:
            render_rich(info, blocks, paired)
        except ImportError:
            print(render_plain(info, blocks, paired))
    else:
        print(render_plain(info, blocks, paired))
    print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
