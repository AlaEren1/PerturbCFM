#!/usr/bin/env python
"""Baselines (no model) on several random OOD splits: how much do the numbers move with the split?

    python -I scripts/run_multisplit_baselines.py --config configs/norman.yaml --seeds 42 43 44 45 46 --output runs/norman2019_multisplit
    python -I scripts/run_multisplit_baselines.py --config configs/smoke.yaml --seeds 1 2 --no-tier3 --output runs/smoke_multisplit

Run from the project root. One heavy process at a time on a small machine: each split rebuilds the data module (~40 s on Norman,
~3 GB peak) and the previous split is freed first. ``--no-tier3`` skips the Sinkhorn metrics (Tier 1-2 only, a few minutes in total).
Read the module docstring of ``perturb_cfm/multisplit.py`` before quoting a "mean ± SD": it is descriptive, not a confidence interval.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from perturb_cfm import load_config
from perturb_cfm.metrics import EvalConfig
from perturb_cfm.multisplit import default_baselines, run_multisplit
from perturb_cfm.utils import get_logger


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46], help="data.split.seed values (the first of the default list is the split used so far)")
    p.add_argument("--split", choices=["test", "val"], default="test")
    p.add_argument("--output", required=True, help="output directory (per-split tables + aggregates)")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--pca-dim", type=int, nargs="*", default=[10], help="GraphRidge+PCA<k> variants to add (none: pass --pca-dim with no value)")
    p.add_argument("--no-tier3", action="store_true")
    p.add_argument("--tier3-max-cells", type=int, default=200)
    p.add_argument("--max-cells", type=int, default=500)
    p.add_argument("--eval-seed", type=int, default=0)
    args = p.parse_args(argv)

    get_logger("perturb_cfm")
    cfg = load_config(args.config, args.overrides)
    eval_cfg = EvalConfig(max_cells=args.max_cells, tier3_max_cells=args.tier3_max_cells, tier3=not args.no_tier3, seed=args.eval_seed)
    pca = tuple(args.pca_dim)
    report = run_multisplit(cfg, args.seeds, eval_cfg, split=args.split, baselines_factory=lambda dm: default_baselines(dm, pca), output_dir=Path(args.output))
    print(report.format())
    print(f"\nwritten to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
