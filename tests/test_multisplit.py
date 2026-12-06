"""Tests for the multi-split runner (perturb_cfm.multisplit): one split per seed, nothing else changes, honest aggregation.

Synthetic smoke data only, written to pytest's tmp dirs.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from perturb_cfm import baselines as B
from perturb_cfm import dataset as D
from perturb_cfm import metrics as X
from perturb_cfm import multisplit as M
from perturb_cfm import utils as U

ROOT = Path(__file__).resolve().parents[1]


# =========================================================================== #
# Multi-split runner
# =========================================================================== #
@pytest.fixture(scope="module")
def smoke_cfg(tmp_path_factory):
    work = tmp_path_factory.mktemp("multisplit_data")
    p = lambda name: (work / name).as_posix()  # noqa: E731
    return U.load_config(
        ROOT / "configs" / "smoke.yaml",
        [f"data.h5ad_path={p('ms_synthetic.h5ad')}", f"data.graph.go_annotations_path={p('go.tsv')}", f"data.graph.string_links_path={p('links.txt')}", f"data.graph.string_info_path={p('info.tsv')}"],
    )


def test_multisplit_varies_only_the_split_and_aggregates(smoke_cfg, tmp_path):
    cfg0 = copy.deepcopy(smoke_cfg)
    test_sets = {}

    def factory(c):
        dm = D.PerturbSeqDataModule(c.data, seed=c.seed).setup()
        test_sets.setdefault(c.data.split.seed, []).append(sorted(s.key for s in B.summarize_split(dm.datasets["test"])))
        return dm

    eval_cfg = X.EvalConfig(max_cells=60, tier3_max_cells=30, top_w_genes=10, n_pca=6, pca_cells=800, progress_every=0)
    report = M.run_multisplit(smoke_cfg, [11, 12], eval_cfg, datamodule_factory=factory, output_dir=tmp_path / "ms")
    assert smoke_cfg.data.split.seed == cfg0.data.split.seed  # the caller's config is not mutated
    assert test_sets[11][0] != test_sets[12][0]  # a different split per seed ...
    assert report.seeds == [11, 12] and report.n_per_split().shape[0] == 2

    again = M.run_multisplit(smoke_cfg, [11], eval_cfg, datamodule_factory=factory)
    assert test_sets[11][1] == test_sets[11][0]  # ... and the same seed gives the same split
    lng = report.long
    ref = lng[(lng.split_seed == 11) & (lng.predictor == "TrainMean") & (lng.subgroup == "all") & (lng.metric == "pearson_all")]["value"].iloc[0]
    assert ref == pytest.approx(again.long[(again.long.predictor == "TrainMean") & (again.long.subgroup == "all") & (again.long.metric == "pearson_all")]["value"].iloc[0])

    agg = report.aggregate("pearson_all")
    assert set(agg) == {"mean", "sd", "n_splits"} and "GraphRidge+PCA10" in agg["mean"].index
    assert np.isfinite(agg["sd"].loc["TrainMean", "all"])
    assert (agg["n_splits"].loc["TrainMean", "all"]) == 2
    tab = report.table("gain_add")
    assert tab.loc["Additive", "combo_seen2"].startswith("0.000")
    assert tab.loc["Additive", "unseen_single"] == "—"
    pr = report.paired("GraphRidge", "TrainMean", "pearson_all")
    assert pr["n_splits"] == 2 and 0 <= pr["n_splits_a_better"] <= 2
    low = report.paired("ControlMean", "GraphRidge", "ns_rmse")  # direction flips for 'lower is better'
    assert low["n_splits"] == 2
    for name in ("multisplit_long.csv", "n_per_split.csv", "aggregate_pearson_all.csv", "multisplit_meta.json", "multisplit_report.txt"):
        assert (tmp_path / "ms" / name).exists()
    assert any((tmp_path / "ms" / "split_seed11").glob("*_per_condition.csv"))
    assert "descriptive, not a CI" in report.format()


def test_multisplit_rejects_bad_seed_lists(smoke_cfg):
    with pytest.raises(ValueError):
        M.run_multisplit(smoke_cfg, [])
    with pytest.raises(ValueError):
        M.run_multisplit(smoke_cfg, [1, 1])
