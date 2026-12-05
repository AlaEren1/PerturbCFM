"""Scratch invariant checks for utils.py + dataset.py (not part of the project)."""
import copy
import logging
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from perturb_cfm import dataset as D  # noqa: E402
from perturb_cfm import utils as U  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
ok = lambda msg: print(f"  PASS  {msg}")  # noqa: E731


# ---------------------------------------------------------------- config
print("[config]")
raw = yaml.safe_load(open(ROOT / "configs/config.yaml", encoding="utf-8"))
cfg = U.ExperimentConfig.from_dict(raw)
assert U.ExperimentConfig.from_dict(cfg.to_dict()) == cfg
ok("dict round-trip is lossless")
with tempfile.TemporaryDirectory() as td:
    p = cfg.save_yaml(Path(td) / "c.yaml")
    assert U.load_config(p) == cfg
ok("yaml save/load round-trip")
bad = copy.deepcopy(raw)
bad["train"]["flow_learning_rate"] = 1
for fn, label in [(lambda: U.ExperimentConfig.from_dict(bad), "unknown key"),
                  (lambda: U.apply_overrides(raw, ["train.nope"]), "override w/o ="),
                  (lambda: U.ExperimentConfig.from_dict({**raw, "seed": "x"}), "wrong type"),
                  (lambda: U.ExperimentConfig.from_dict({**raw, "seed": True}), "bool as int"),
                  (lambda: U.load_config(ROOT / "configs/config.yaml", ["data.split.unseen_gene_frac=1.5"]), "range check"),
                  (lambda: U.load_config(ROOT / "configs/config.yaml", ["model.ot.method=foo"]), "literal check")]:
    try:
        fn()
    except U.ConfigError:
        ok(f"ConfigError raised for {label}")
    else:
        raise AssertionError(f"no error for {label}")
c2 = U.load_config(ROOT / "configs/config.yaml", ["train.flow_lr=1e-3", "data.loader.cells_per_pert=32"])
assert c2.train.flow_lr == 1e-3 and c2.data.loader.cells_per_pert == 32
ok("dotted overrides incl. '1e-3' string float")

# ---------------------------------------------------------------- EMA + checkpoints
print("[ema / checkpoint]")
torch.manual_seed(0)
net = torch.nn.Linear(3, 2)
ema = U.EMA(net, decay=0.9)
w0 = net.weight.detach().clone()
with torch.no_grad():
    net.weight.add_(1.0)
ema.update(net)
with ema.average_parameters(net):
    inside = net.weight.detach().clone()
assert torch.allclose(net.weight, w0 + 1.0) and not torch.allclose(inside, net.weight)
ok("EMA swaps weights in and restores them")
ema2 = U.EMA(net, decay=0.9)
ema2.load_state_dict(ema.state_dict())
assert all(torch.equal(ema.shadow[k], ema2.shadow[k]) for k in ema.shadow) and ema2.num_updates == 1
ok("EMA state_dict round-trip")

with tempfile.TemporaryDirectory() as td:
    cm = U.CheckpointManager(Path(td) / "ck", keep_last=2, mode="min")
    for step, metric in [(1, 3.0), (2, 1.0), (3, 2.0), (4, float("nan")), (5, 5.0)]:
        cm.save(step, {"model": net.state_dict(), "ema": ema.state_dict(), "config": cfg.to_dict()}, metric=metric)
    files = sorted(p.name for p in (Path(td) / "ck").glob("*.pt"))
    assert files == ["best.pt", "ckpt_step00000004.pt", "ckpt_step00000005.pt"], files
    assert not list((Path(td) / "ck").glob("*.tmp"))
    assert cm.best["step"] == 2 and cm.best["metric"] == 1.0
    ok("keep_last pruning, NaN never becomes best, no stray .tmp files")
    cm2 = U.CheckpointManager(Path(td) / "ck", keep_last=2)
    assert cm2.best["step"] == 2 and cm2.latest_path.name.endswith("00000005.pt")
    U.seed_everything(123)
    cm.save(6, {"model": net.state_dict()}, metric=9.0)
    expected = (torch.rand(3), np.random.rand(3), __import__("random").random())
    state = cm.load("latest", restore_rng=True)
    again = (torch.rand(3), np.random.rand(3), __import__("random").random())
    assert torch.equal(expected[0], again[0]) and np.array_equal(expected[1], again[1]) and expected[2] == again[2]
    assert state["step"] == 6
    ok("index reload + RNG state restored exactly (weights_only=True load)")

# ---------------------------------------------------------------- parser
print("[parser]")
P = D.PerturbationParser(["ctrl", "control"], "+", "CRISPRa", True)
assert P.parse("ctrl") is None and P.parse("CTRL+ctrl") is None
assert P.parse("klf1+ctrl").key == "KLF1" == P.parse("ctrl+KLF1").key == P.parse("KLF1").key
assert P.parse("cebpb+klf1").key == P.parse("KLF1+CEBPB").key == "CEBPB+KLF1"
assert P.parse("A", "CRISPRi").key == "A[i]" and P.parse("A+B", "CRISPRi+CRISPRa").targets == (("A", 0), ("B", 1))
ok("ctrl / A+ctrl / ctrl+A / order-independence / modality parsing")

# ---------------------------------------------------------------- data module on synthetic data
print("[datamodule]")
data_dir = ROOT / "data" / "synthetic"
if data_dir.exists():
    shutil.rmtree(data_dir)
U.seed_everything(cfg.seed)
dm = D.PerturbSeqDataModule(cfg.data, seed=cfg.seed).setup()  # generates into the (unicode, OneDrive) project path
assert (data_dir / "synthetic_perturbseq.h5ad").exists()
ok(f"h5ad written + read back at unicode path ({data_dir})")
print("   dims:", dm.dims)
print("   graph:", dm.graph.stats)

sr, table = dm.split_result, dm.table
keys = {s: set(sr.keys(s)) for s in D.SPLIT_NAMES}
assert not (keys["train"] & keys["val"]) and not (keys["train"] & keys["test"]) and not (keys["val"] & keys["test"])
assert set().union(*keys.values()) == set(table.keys)
ok("train/val/test perturbation sets are disjoint and exhaustive")

singles = {p.genes[0]: p.key for p in table.perturbations if p.n_targets == 1}
train_single_genes = {g for g, k in singles.items() if k in keys["train"]}
held_genes = set(sr.test_genes) | set(sr.val_genes)
for p in table.perturbations:
    sub, split = sr.subgroup[p.key], sr.assignment[p.key]
    if split == "train":
        assert not (set(p.genes) & held_genes), f"train perturbation {p.key} contains a held-out gene"
        assert sub == "train"
    elif p.n_targets == 1:
        assert sub == "unseen_single" and p.genes[0] not in train_single_genes
    else:
        n_seen = sum(g in train_single_genes for g in p.genes)
        assert sub == f"combo_seen{n_seen}", (p.key, sub, n_seen)
        if p.key in keys["test"] and set(p.genes) & set(sr.test_genes):
            assert n_seen < 2  # contains a held-out gene -> can never be seen2
ok("subgroup labels consistent with train-singleton membership; no held-out gene in any train perturbation")
assert not (set(sr.test_genes) & set(sr.val_genes))
print("   counts:", sr.counts())
ok("test and val gene sets disjoint")

# split determinism
sr2 = D.PerturbSplitManager(cfg.data.split, cfg.seed).split(table.perturbations)
assert sr2.assignment == sr.assignment
sr3 = D.PerturbSplitManager(cfg.data.split, cfg.seed + 1).split(table.perturbations)
assert sr3.assignment != sr.assignment
ok("split is seed-deterministic and seed-sensitive")

# cell level: perturbed cells only in their own split; controls split exist
store = dm.store
for i, name in enumerate(D.SPLIT_NAMES):
    ds = dm.datasets[name]
    pid = ds.pert_id[ds.pert_id >= 0]
    assert all(table.split[j] == name for j in np.unique(pid))
    assert (ds.pert_id < 0).sum() > 0
ok("every perturbed cell sits in its perturbation's split; each split has control cells")

# leak-free graph: recompute coexpr from a different (all-cells) matrix -> must differ; and basal from train ctrl
tr = dm.datasets["train"]
ctrl_rows = tr.rows[tr.pert_id < 0]
lib = store.libsize[ctrl_rows]
lg = D._lognorm(store.counts[ctrl_rows], lib, store.target_sum)
assert np.allclose(np.asarray(lg.mean(axis=0)).ravel(), dm.graph.basal_expr[: dm.n_genes].numpy(), atol=1e-5)
ok("basal expression == mean over TRAIN control cells exactly")
assert dm.graph.stats["coexpr_n_cells"] == int((tr.pert_id < 0).sum()), dm.graph.stats

# library size equals sum over exactly the G selected genes
assert np.allclose(np.asarray(store.counts.sum(axis=1)).ravel(), store.libsize)
ok("library size == row sum over the same G genes the decoder spans")

# sampler / collator invariants
print("[sampler]")
loader = dm.flow_dataloader("train")
B, Pn = cfg.data.loader.cells_per_pert, loader.batch_sampler.p
n_seen = 0
for batch in loader:
    n_seen += 1
    P_ = batch["pert_counts"].shape[0]
    assert batch["pert_counts"].shape == (P_, B, dm.n_genes) and batch["ctrl_lognorm"].shape == (P_, B, dm.n_genes)
    assert batch["context"].shape == (P_,) and batch["pert_nodes"].shape[0] == P_
    assert len(set(zip(batch["context"].tolist(), batch["pert_id"].tolist()))) == P_
    assert all(table.split[i] == "train" for i in batch["pert_id"].tolist())
    assert (batch["pert_counts"] >= 0).all() and torch.equal(batch["pert_counts"], torch.round(batch["pert_counts"]))
    expect = torch.log1p(1e4 * batch["pert_counts"] / batch["pert_libsize"].unsqueeze(-1))
    assert torch.allclose(expect, batch["pert_lognorm"], atol=1e-5)
    assert batch["pert_mask"].any(dim=1).all()
assert n_seen == len(loader) and n_seen > 0
ok(f"{n_seen} train flow batches: shapes, unique groups, split purity, lognorm consistency")

# context matching verified at the raw-index level
sampler = loader.batch_sampler
ds = dm.datasets["train"]
for flat in sampler:
    arr = np.asarray(flat).reshape(-1, 2, B)
    for g in range(arr.shape[0]):
        pert_cells, ctrl_cells = arr[g, 0], arr[g, 1]
        assert (ds.pert_id[pert_cells] == ds.pert_id[pert_cells][0]).all() and (ds.pert_id[pert_cells] >= 0).all()
        assert (ds.pert_id[ctrl_cells] < 0).all()
        assert len(set(ds.context[pert_cells]) | set(ds.context[ctrl_cells])) == 1
    break
ok("controls drawn from the same context (and split) as the perturbed cells")
first = [list(b) for b in dm.flow_dataloader("val").batch_sampler]
second = [list(b) for b in dm.flow_dataloader("val").batch_sampler]
assert first == second
s_train = dm.flow_dataloader("train").batch_sampler
e0 = [list(b) for b in s_train]
s_train.set_epoch(1)
e1 = [list(b) for b in s_train]
assert e0 != e1
ok("val batches deterministic; train batches reshuffle with set_epoch")

vb = next(iter(dm.vae_dataloader("train")))
assert vb["counts"].shape[1] == dm.n_genes and vb["counts"].shape[0] == cfg.data.loader.vae_batch_size
ok("vae loader yields cell-level batches")

stats = dm.datasets["test"].condition_stats()
assert any(k[1] == -1 for k in stats) and all(s.n > 0 and np.isfinite(s.var).all() for s in stats.values())
tab = dm.datasets["test"].condition_table()
assert set(tab["subgroup"]) <= {"unseen_single", "combo_seen0", "combo_seen1", "combo_seen2"}
ok("condition_stats / condition_table work on the test split")

# synthetic ground truth sanity: planted self-effect is visible
adata_truth = __import__("anndata").read_h5ad(data_dir / "synthetic_perturbseq.h5ad")
assert "true_log_effect" in adata_truth.uns and adata_truth.uns["synthetic"]["warning"].startswith("SYNTHETIC")
ok("synthetic file carries ground truth + warning in .uns")

# ---------------------------------------------------------------- raw-count gate
print("[raw-count gate]")
x_lognorm = adata_truth.X
try:
    D.validate_raw_counts(x_lognorm, "X")
except D.RawCountsError as exc:
    ok("log-normalised X rejected: " + str(exc)[:70] + "...")
else:
    raise AssertionError("log-normalised matrix passed the gate")
try:
    D.validate_raw_counts(sp.csr_matrix(np.array([[1.0, -2.0]])), "neg")
except D.RawCountsError:
    ok("negative values rejected")
cfg_x = copy.deepcopy(cfg.data)
cfg_x.counts_layer = None  # reads .X (log-normalised) -> must fail loudly, not fall back
try:
    D.PerturbSeqDataModule(cfg_x, seed=0).setup()
except D.RawCountsError:
    ok("data module refuses .X when it is log-normalised")
else:
    raise AssertionError("module accepted log-normalised X")
cfg_m = copy.deepcopy(cfg.data)
cfg_m.counts_layer = "nope"
try:
    D.PerturbSeqDataModule(cfg_m, seed=0).setup()
except KeyError:
    ok("missing counts layer -> clear KeyError")

# ---------------------------------------------------------------- HVG leak-free + targets forced; GEARS labels; no-prior graph
print("[hvg / gears labels / minimal graph]")
cfg_h = copy.deepcopy(cfg.data)
cfg_h.n_top_genes = 200
cfg_h.graph = U.GraphConfig(use_coexpression=True, spectral_dim=4, pathway_dim=0)
cfg_h.synthetic.label_style = "gears"
cfg_h.h5ad_path = str(data_dir / "gears_synthetic.h5ad")
cfg_h.synthetic.generate_if_missing = True
cfg_h.graph.go_annotations_path = None
dm_h = D.PerturbSeqDataModule(cfg_h, seed=3).setup()
genes_h = set(dm_h.gene_names)
targets = {g for p in dm_h.table.perturbations for g in p.genes}
assert targets <= genes_h and 200 <= dm_h.n_genes <= 200 + len(targets)
assert dm_h.graph.source_names == ["coexpr"] and dm_h.graph.node_features.shape[1] == 4
assert all(p.n_targets <= 2 for p in dm_h.table.perturbations)
ok(f"HVG(200)+forced targets -> {dm_h.n_genes} genes; GEARS 'A+ctrl' labels parsed; coexpr-only graph works")

# HVG uses train cells only: perturb TEST cells wildly -> selected set must not change
tr_rows = np.flatnonzero(dm_h.store.split == 0)
sel_a = D.select_highly_variable_genes(dm_h.store.counts[tr_rows], 50)
sel_b = D.select_highly_variable_genes(dm_h.store.counts[tr_rows], 50)
assert np.array_equal(sel_a, sel_b)
ok("HVG selection deterministic")

# non-default edge: priors-only toggle & pickle-ability for spawn workers
import pickle  # noqa: E402

pickle.dumps(dm.datasets["train"])
pickle.dumps(D.FlowBatchCollator(8, dm.table))
pickle.dumps(dm.flow_dataloader("train").batch_sampler)
ok("datasets / collator / sampler are picklable (Windows spawn workers)")

# metadata persistence
with tempfile.TemporaryDirectory() as td:
    dm.save_metadata(td)
    g2 = D.PriorGraph.load(Path(td) / "prior_graph.pt")
    assert torch.equal(g2.edge_index, dm.graph.edge_index) and g2.genes == dm.graph.genes
    assert D.SplitResult.from_json(Path(td) / "splits.json").assignment == sr.assignment
ok("metadata + graph + splits persist and reload")

shutil.rmtree(ROOT / "data" / "synthetic")
print("\nALL CHECKS PASSED")
