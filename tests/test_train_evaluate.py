"""Tests for train.py and evaluate.py (tiny CPU runs on the synthetic data module from conftest.py)."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

import evaluate as E
import train as T
from perturb_cfm import utils as U
from perturb_cfm.model import PerturbCFM


def make_cfg(datamodule, model_config, out_dir: Path, name: str = "run", **train_over) -> U.ExperimentConfig:
    train = dict(
        vae_steps=300, kl_warmup_steps=100, flow_steps=120, vae_lr=2e-3, flow_lr=1e-3, warmup_steps=20,
        eval_every=50, log_every=25, checkpoint_every=50, n_val_batches=3, val_max_cells=60, patience=50, keep_last=2,
    )  # fmt: skip
    train.update(train_over)
    return U.ExperimentConfig(
        name=name, seed=5, output_dir=str(out_dir), device="cpu", data=datamodule.cfg, model=copy.deepcopy(model_config), train=U.TrainConfig(**train)
    )


@pytest.fixture(scope="module")
def trained(datamodule, model_config, tmp_path_factory):
    out = tmp_path_factory.mktemp("runs")
    cfg = make_cfg(datamodule, model_config, out)
    trainer = T.PerturbCFMTrainer(cfg, datamodule=datamodule)
    summary = trainer.fit()
    return {"cfg": cfg, "trainer": trainer, "summary": summary, "out": out}


# =========================================================================== #
# Pure logic
# =========================================================================== #
def test_cosine_lr_warmup_then_decay():
    lrs = [T.cosine_lr(s, 100, 10, 1.0, 0.1) for s in range(100)]
    assert lrs[0] == pytest.approx(0.1) and lrs[9] == pytest.approx(1.0) and lrs[10] == pytest.approx(1.0)
    assert all(np.diff(lrs[10:]) <= 1e-12) and lrs[-1] == pytest.approx(0.1, abs=5e-3)


def test_val_metric_modes_follow_metric_direction():
    assert T.val_metric_mode("val/pds") == "max" and T.val_metric_mode("val/sinkhorn_skill") == "max"
    assert T.val_metric_mode("val/flow_loss") == "min" and T.val_metric_mode("val/sinkhorn") == "min"
    assert T.val_metric_mode("val/w1_top") == "min" and T.val_metric_mode("val/fano_err") == "min"


def test_early_stopping_logic():
    es = T.EarlyStopping(["val/pds", "val/sinkhorn"], patience=3, min_delta=0.01)  # one max-metric, one min-metric
    assert es.update({"val/pds": 0.5, "val/sinkhorn": 10.0})  # first values always improve
    assert not es.update({"val/pds": 0.505, "val/sinkhorn": 9.995})  # inside min_delta
    assert es.update({"val/pds": 0.505, "val/sinkhorn": 9.0})  # ANY metric improving resets the counter
    assert es.rounds_without_improvement == 0
    for _ in range(2):
        es.update({"val/pds": 0.4, "val/sinkhorn": 12.0})
    assert not es.should_stop
    es.update({"val/pds": float("nan"), "val/sinkhorn": float("nan")})  # NaN never counts as improvement
    assert es.should_stop
    clone = T.EarlyStopping(["val/pds", "val/sinkhorn"], 3, 0.01)
    clone.load_state_dict(json.loads(json.dumps(es.state_dict())))
    assert clone.best == es.best and clone.rounds_without_improvement == es.rounds_without_improvement


def test_config_validation_fails_loudly(datamodule, model_config, tmp_path):
    with pytest.raises(U.ConfigError, match="unknown validation metric"):
        T.PerturbCFMTrainer(make_cfg(datamodule, model_config, tmp_path, monitor="val/pdss"), datamodule=datamodule)
    with pytest.raises(U.ConfigError, match="mode"):
        T.PerturbCFMTrainer(make_cfg(datamodule, model_config, tmp_path, monitor="val/pds", monitor_mode="min"), datamodule=datamodule)
    with pytest.raises(U.ConfigError, match="fp16"):
        T.PerturbCFMTrainer(make_cfg(datamodule, model_config, tmp_path, amp="fp16"), datamodule=datamodule)
    with pytest.raises(NotImplementedError, match="freeze_vae_in_flow"):
        T.PerturbCFMTrainer(make_cfg(datamodule, model_config, tmp_path, freeze_vae_in_flow=False), datamodule=datamodule)


# =========================================================================== #
# Mixed precision keeps the objective unchanged
# =========================================================================== #
def test_bf16_autocast_matches_fp32_objective(datamodule, model_config):
    torch.manual_seed(0)
    model = PerturbCFM.from_datamodule(model_config, datamodule)
    vae_batch = next(iter(datamodule.vae_dataloader("train", batch_size=128)))
    flow_batch = next(iter(datamodule.flow_dataloader("train", num_batches=1)))
    model.freeze_vae(True)
    opt = torch.optim.AdamW(model.flow_parameters(), lr=1e-3)
    model.train()
    for _ in range(8):  # make the vector field non-zero so the comparison is not trivially v = 0
        out = model.flow_loss(flow_batch, lambda_nspb=0.1)
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
    model.freeze_vae(False)
    model.eval()

    def run(autocast: bool):
        res = {}
        for name, fn in (("vae", lambda: model.vae_loss(vae_batch, 0.01)), ("flow", lambda: model.flow_loss(flow_batch, lambda_nspb=0.1))):
            torch.manual_seed(1)
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
                res[name] = {k: float(v) for k, v in fn().items()}
        return res

    full, mixed = run(False), run(True)
    for group, key in (("vae", "nll"), ("vae", "kl"), ("vae", "loss"), ("flow", "cfm"), ("flow", "loss")):
        rel = abs(mixed[group][key] - full[group][key]) / max(abs(full[group][key]), 1e-8)
        assert rel < 0.05, f"bf16 changes {group}/{key} by {rel:.1%}"
    assert full["flow"]["velocity_norm"] > 0  # the check was not run on the trivial zero field


# =========================================================================== #
# Two-phase training
# =========================================================================== #
def test_fit_runs_both_phases_and_writes_artifacts(trained):
    run, cfg = trained["out"] / "run", trained["cfg"]
    for rel in ("config.yaml", "train.log", "metrics.jsonl", "train_summary.json", "data/splits.json", "data/prior_graph.pt", "checkpoints/best.pt", "checkpoints/phase1/index.json"):
        assert (run / rel).exists(), rel
    records = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    latent = [r for r in records if r["phase"] == 1 and "latent/active_units" in r]
    assert len(latent) >= 3, "latent_report must run repeatedly during Phase 1"
    assert latent[-1]["latent/active_units"] >= 0.25 * 16
    val2 = [r for r in records if r["phase"] == 2 and r["split"] == "val"]
    assert val2 and all(np.isfinite(r["val/flow_loss"]) for r in val2)
    for key in ("val/pds", "val/sinkhorn", "val/sinkhorn_skill", "val/n_perturbations"):
        assert key in val2[-1]
    train2 = [r for r in records if r["phase"] == 2 and r["split"] == "train"]
    assert np.mean([r["cfm"] for r in train2[-2:]]) < np.mean([r["cfm"] for r in train2[:2]]), "flow loss did not decrease"
    assert trained["summary"]["phase2"]["steps_done"] == cfg.train.flow_steps and not trained["summary"]["phase2"]["stopped_early"]


def test_checkpoint_loads_weights_only_with_real_metrics(trained):
    manager = U.CheckpointManager(trained["cfg"].checkpoint_dir, keep_last=2, mode="max")
    state = manager.load("best")  # torch.load(weights_only=True): numpy scalars anywhere would raise here
    assert isinstance(state["metric"], float) and state["phase"] == 2
    assert all(isinstance(v, float) for v in state["val_metrics"].values())
    assert state["ema"]["shadow"] and state["early_stop"]["best"]
    assert state["fingerprint"] == trained["trainer"].fingerprint
    # Phase 1 lives in its own directory and survives Phase-2 pruning
    phase1 = U.CheckpointManager(trained["cfg"].checkpoint_dir / "phase1", keep_last=2).load("latest")
    assert phase1["phase"] == 1 and phase1["phase_step"] == trained["cfg"].train.vae_steps


def test_early_stopping_ends_phase2_early(datamodule, model_config, tmp_path):
    cfg = make_cfg(datamodule, model_config, tmp_path, name="early", flow_steps=200, patience=1, min_delta=1e9)
    summary = T.PerturbCFMTrainer(cfg, datamodule=datamodule).fit()["phase2"]
    assert summary["stopped_early"] and summary["steps_done"] == 100  # evals at 50 (first value improves) and 100 (nothing does)


def test_collapse_guard_raises_on_a_dead_latent(datamodule, model_config, tmp_path):
    cfg = make_cfg(datamodule, model_config, tmp_path, name="collapse", kl_warmup_steps=20, flow_steps=10)
    cfg.model.vae.beta_kl = 1.0  # collapses on this data (see the beta sweep): the guard must refuse to train the flow
    trainer = T.PerturbCFMTrainer(cfg, datamodule=datamodule)
    with pytest.raises(T.PosteriorCollapseError, match="active latent dims"):
        trainer.fit()
    assert not any((cfg.checkpoint_dir).glob("flow_step*.pt")), "Phase 2 must not start on a dead latent"


def test_bf16_training_runs_and_stays_finite(datamodule, model_config, tmp_path):
    cfg = make_cfg(datamodule, model_config, tmp_path, name="bf16", amp="bf16", vae_steps=60, kl_warmup_steps=30, flow_steps=40, min_active_frac=0.0)
    T.PerturbCFMTrainer(cfg, datamodule=datamodule).fit()
    records = [json.loads(line) for line in (cfg.run_dir / "metrics.jsonl").read_text().splitlines()]
    assert all(np.isfinite(r["loss"]) for r in records if r["split"] == "train")


# =========================================================================== #
# Resume
# =========================================================================== #
def test_resume_restores_state_and_continues(trained, datamodule, model_config, tmp_path):
    src = trained["out"] / "run"
    dst_root = tmp_path / "copy"
    shutil.copytree(src, dst_root / "run")
    cfg = make_cfg(datamodule, model_config, dst_root, flow_steps=trained["cfg"].train.flow_steps + 40)
    trainer = T.PerturbCFMTrainer(cfg, datamodule=datamodule)
    state = trainer._load_resume("auto")
    assert state["phase"] == 2 and trainer.global_step == state["global_step"]
    for k, v in trainer.model.state_dict().items():
        assert torch.equal(v, state["model"][k]), k
    summary = trainer.fit(resume="auto")["phase2"]
    assert summary["steps_done"] == cfg.train.flow_steps
    latest = U.CheckpointManager(cfg.checkpoint_dir, keep_last=2, mode="max").load("latest")
    assert latest["phase_step"] == cfg.train.flow_steps and latest["global_step"] == cfg.train.vae_steps + cfg.train.flow_steps
    assert latest["ema"]["num_updates"] > state["ema"]["num_updates"]  # EMA state was restored and kept updating


def test_resume_refuses_different_data_or_architecture(trained, datamodule, model_config, tmp_path):
    shutil.copytree(trained["out"] / "run", tmp_path / "run")
    trainer = T.PerturbCFMTrainer(make_cfg(datamodule, model_config, tmp_path), datamodule=datamodule)
    trainer.fingerprint = "0" * 16
    with pytest.raises(T.DataMismatchError):
        trainer._load_resume("auto")
    cfg = make_cfg(datamodule, model_config, tmp_path)
    cfg.model.vae.latent_dim = 8
    with pytest.raises((U.ConfigError, RuntimeError)):
        T.PerturbCFMTrainer(cfg, datamodule=datamodule)._load_resume("auto")


# =========================================================================== #
# evaluate.py
# =========================================================================== #
def test_load_trained_model_uses_ema_and_rebuilds_from_checkpoint(trained):
    ckpt = T.resolve_checkpoint(run_dir=str(trained["out"] / "run"), which="best")
    ema_run = T.load_trained_model(ckpt, weights="ema", device="cpu")
    raw_run = T.load_trained_model(ckpt, weights="raw", device="cpu", datamodule=ema_run.dm)
    assert ema_run.weights_used == "ema" and raw_run.weights_used == "raw" and not ema_run.model.training
    shadow = ema_run.state["ema"]["shadow"]
    name = next(iter(shadow))
    assert torch.allclose(dict(ema_run.model.named_parameters())[name].detach(), shadow[name])
    assert not torch.equal(dict(raw_run.model.named_parameters())[name].detach(), shadow[name])


def test_fingerprint_mismatch_is_refused(trained):
    ckpt = T.resolve_checkpoint(run_dir=str(trained["out"] / "run"), which="best")
    with pytest.raises(T.DataMismatchError, match="fingerprint"):
        T.load_trained_model(ckpt, overrides=["data.split.unseen_gene_frac=0.4"], device="cpu")
    assert E.main(["--checkpoint", str(ckpt), "--set", "data.split.unseen_gene_frac=0.4", "--format", "plain"]) == 3


def test_evaluate_main_writes_publication_tables(trained, capsys):
    run = trained["out"] / "run"
    code = E.main(["--run-dir", str(run), "--max-cells", "80", "--n-boot", "100", "--format", "plain"])
    assert code == 0
    shown = capsys.readouterr().out
    out = run / "eval" / "test"
    report = (out / "report.md").read_text(encoding="utf-8")
    for needle in ("SYNTHETIC", "weights: ema", "unseen_single", "combo_seen0", "combo_seen1", "combo_seen2", "PerturbCFM[no flow]", "NoiseCeiling", "ControlMean", "TrainMean", "Additive", "GraphRidge", "positive = PerturbCFM better"):
        assert needle.lower() in report.lower(), needle
        if needle not in ("weights: ema", "positive = PerturbCFM better"):  # header / footnote text is in the file, subgroup + predictor rows also on screen
            assert needle in shown, needle
    for name in ("paired_vs_perturbcfm.csv", "means_all.csv", "table_unseen_single.csv", "info.json"):
        assert (out / name).exists(), name
    info = json.loads((out / "info.json").read_text())
    assert info["split"] == "test" and info["weights"] == "ema" and info["exclude_targets"] is True
    # an empty / tiny subgroup is reported explicitly, never dropped
    assert any(f"(n = {n} perturbations)" in report for n in (0, 1, 2))
    assert E.main(["--run-dir", str(run), "--weights", "raw", "--split", "val", "--max-cells", "60", "--n-boot", "50", "--no-tier3", "--format", "plain", "--output", str(run / "eval" / "val_raw")]) == 0
    val_report = (run / "eval" / "val_raw" / "report.md").read_text(encoding="utf-8")
    assert "validation split" in val_report and "perturbations per subgroup (val)" in val_report  # the label must follow --split


def test_evaluate_refuses_test_split_inside_training():
    import inspect

    assert '"test"' not in inspect.getsource(T.PerturbCFMTrainer), "the trainer must never read the test split"


def test_printable_falls_back_to_ascii_on_a_cp1254_console(monkeypatch):
    """The user's Windows console is cp1254 (Turkish): it cannot encode the arrows / +- / epsilon of the tables."""

    class FakeStdout:
        encoding = "cp1254"

    monkeypatch.setattr(E.sys, "stdout", FakeStdout())
    assert E.printable("S_ε skill ↑ ± x — y ↓") == "S_eps skill [up] +/- x - y [down]"
    FakeStdout.encoding = "utf-8"
    assert E.printable("S_ε skill ↑") == "S_ε skill ↑"


def test_rich_tables_keep_bracketed_row_labels_and_per_cell_n(trained, monkeypatch, capsys):
    monkeypatch.setenv("COLUMNS", "300")
    out = trained["out"] / "run" / "eval" / "rich"
    assert E.main(["--run-dir", str(trained["out"] / "run"), "--max-cells", "60", "--n-boot", "50", "--output", str(out), "--format", "rich"]) == 0
    shown = capsys.readouterr().out
    assert "PerturbCFM[no flow]" in shown, "rich must not swallow '[no flow]' as a style tag"
    assert "(n=" in shown, "cells averaging fewer perturbations than the block's n must say so"
    assert (out / "report.md").exists()


def test_run_dir_resolution_does_not_depend_on_the_working_directory(trained, tmp_path, monkeypatch):
    """The saved config has a relative output_dir; evaluating with an absolute --run-dir must work from any folder."""
    run = tmp_path / "runs" / "run"
    shutil.copytree(trained["out"] / "run", run)
    cfg = U.load_config(run / "config.yaml")
    cfg.output_dir = "runs"  # what a default config stores
    cfg.save_yaml(run / "config.yaml")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert T.resolve_checkpoint(run_dir=str(run), which="best").name == "best.pt"
    assert T.resolve_checkpoint(run_dir=str(run), which="latest").parent == run / "checkpoints"
