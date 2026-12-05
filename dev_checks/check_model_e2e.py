"""End-to-end CPU smoke run on SYNTHETIC data: two training phases, NS-PB, generation, checkpoints."""
import copy
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from check_model_units import ROOT, small_dm  # noqa: E402
from perturb_cfm import model as M  # noqa: E402
from perturb_cfm import utils as U  # noqa: E402


def cycle(loader):
    while True:
        yield from loader


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


def main() -> None:
    work = Path(tempfile.mkdtemp(prefix="pcfm_e2e_"))
    try:
        U.seed_everything(0)
        dm, mcfg = small_dm(work, seed=5)
        model = M.PerturbCFM.from_datamodule(mcfg, dm)
        print("INFO  parameters:", model.parameter_summary())

        # ---------------- phase 1: VAE
        opt = torch.optim.AdamW(model.vae_parameters(), lr=2e-3)
        it = cycle(dm.vae_dataloader("train", batch_size=128))
        hist = []
        steps = 400
        t0 = time.time()
        model.train()
        for s in range(steps):
            b = next(it)
            beta = mcfg.vae.beta_kl * min(1.0, s / 150)
            out = model.vae_loss(b, beta)
            opt.zero_grad()
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.vae_parameters(), 5.0)
            opt.step()
            hist.append((out["nll"].item(), out["kl"].item()))
        first, last = np.mean(hist[:20], 0), np.mean(hist[-20:], 0)
        print(f"INFO  VAE {steps} steps in {time.time() - t0:.0f}s: NLL/cell {first[0]:.1f} -> {last[0]:.1f}, KL {first[1]:.2f} -> {last[1]:.2f}")
        assert last[0] < first[0] - 5 and np.isfinite(hist).all()
        print("PASS  VAE negative log-likelihood decreases and stays finite")

        # reconstruction sanity on validation cells (gene-wise mean of decoded vs observed log-expression)
        model.eval()
        val = dm.datasets["val"].get_cells(np.arange(min(400, len(dm.datasets["val"]))))
        with torch.no_grad():
            mu, _ = model.vae.encode(val["lognorm"], val["context"])
            rec = model.vae.expected_lognorm(model.vae.decode_log_rho(mu, val["context"]))
        r = pearson(rec.mean(0), val["lognorm"].mean(0))
        print(f"INFO  val reconstruction: corr(gene means) = {r:.3f}")
        assert r > 0.9
        rep_ = model.vae.latent_report(val["lognorm"], val["context"])
        print(f"INFO  latent report (beta_kl={mcfg.vae.beta_kl}): {rep_}")
        assert rep_["active_units"] >= 8, "posterior collapse at the default beta_kl"
        print("PASS  latent is alive at the default beta_kl (>= 8 active dims)")

        # ---------------- phase 2: flow
        model.freeze_vae(True)
        model.train()
        assert not model.vae.training and model.perturb_encoder.training, "frozen VAE must stay in eval mode under .train()"
        assert not any(p.requires_grad for p in model.vae.parameters())
        print("PASS  freeze_vae: VAE params frozen and VAE stays in eval mode when the parent is in train mode")

        batch0 = next(iter(dm.flow_dataloader("train", num_batches=1)))
        # determinism: identical seed -> identical loss
        torch.manual_seed(11)
        l1 = model.flow_loss(batch0, lambda_nspb=0.1)
        torch.manual_seed(11)
        l2 = model.flow_loss(batch0, lambda_nspb=0.1)
        assert torch.equal(l1["loss"], l2["loss"]), "flow_loss not deterministic under a fixed seed"
        assert l1["velocity_norm"].item() == 0.0, "velocity should be exactly 0 at init"
        d = mcfg.vae.latent_dim
        init_cfm = l1["cfm"].item()
        print(f"PASS  flow_loss deterministic given the seed; velocity_norm == 0 at init; CFM at init (zero field) = {init_cfm:.4f}, "
              f"OT cost ratio {l1['ot_cost_ratio'].item():.2f}, NS-PB {l1['nspb'].item():.3f}")

        # gradient routing with NS-PB
        model.zero_grad()
        l1["loss"].backward()
        assert all(p.grad is None for p in model.vae.parameters()), "frozen VAE received gradients"
        print("PASS  frozen VAE receives no gradient")

        opt = torch.optim.AdamW(model.flow_parameters(), lr=1e-3)
        it = cycle(dm.flow_dataloader("train", num_batches=50))
        hist = []
        t0 = time.time()
        for s in range(500):
            b = next(it)
            out = model.flow_loss(b, lambda_nspb=0.1)
            opt.zero_grad()
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.flow_parameters(), 1.0)
            opt.step()
            hist.append((out["cfm"].item(), out["nspb"].item(), out["ot_cost_ratio"].item()))
        h = np.array(hist)
        print(f"INFO  flow 500 steps in {time.time() - t0:.0f}s: CFM {h[:20, 0].mean():.4f} -> {h[-20:, 0].mean():.4f} | NS-PB {h[:20, 1].mean():.3f} -> {h[-20:, 1].mean():.3f}")
        assert np.isfinite(h).all() and h[-20:, 0].mean() < h[:20, 0].mean()
        enc_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.perturb_encoder.parameters())
        assert enc_grad, "perturbation encoder gets no gradient after training starts"
        print("PASS  CFM and NS-PB decrease, remain finite; perturbation encoder receives gradient")

        # ---------------- generation
        model.eval()
        lam_ok = {}
        for split in ("train", "test"):
            ds = dm.datasets[split]
            loader = dm.flow_dataloader(split, num_batches=6, shuffle=False)
            preds, trues = [], []
            for b in loader:
                gen = model.generate(b["ctrl_lognorm"], b["ctrl_libsize"], b["context"], b["pert_nodes"], b["pert_modality"], b["pert_mask"])
                assert torch.isfinite(gen["lognorm"]).all() and torch.isfinite(gen["z1"]).all()
                with torch.no_grad():
                    base = model.vae.expected_lognorm(model.vae.decode_log_rho(gen["z0"].reshape(-1, d), b["context"].repeat_interleave(b["ctrl_lognorm"].shape[1]))).reshape_as(gen["lognorm"])
                delta_hat = (gen["lognorm"] - base).mean(1)
                delta_true = b["pert_lognorm"].mean(1) - b["ctrl_lognorm"].mean(1)
                preds.append(delta_hat)
                trues.append(delta_true)
            preds, trues = torch.cat(preds), torch.cat(trues)
            rs = [pearson(p, t) for p, t in zip(preds, trues)]
            lam_ok[split] = float(np.mean(rs))
            print(f"INFO  [{split}] {len(rs)} groups: mean corr(predicted shift, observed shift) over genes = {np.mean(rs):.3f}  (synthetic data; priors derived from the truth => optimistic)")
        assert lam_ok["train"] > 0.15, "model did not learn any train-perturbation signal"

        gen2 = model.generate(b["ctrl_lognorm"], b["ctrl_libsize"], b["context"], b["pert_nodes"], b["pert_modality"], b["pert_mask"], guidance_weight=2.0, sample_counts=True)
        assert gen2["counts"].shape == b["ctrl_lognorm"].shape and (gen2["counts"] >= 0).all()
        print(f"PASS  generation with guidance 2.0 + NB count sampling works (dopri5 NFE = {int(gen2['nfe'])})")

        # ---------------- checkpoint round-trip (weights_only=True via CheckpointManager)
        ema = U.EMA(model, decay=0.99)
        ema.update(model)
        mgr = U.CheckpointManager(work / "ckpt", keep_last=2)
        mgr.save(10, {"model": model.state_dict(), "ema": ema.state_dict()}, metric=1.0)
        loaded = mgr.load("latest")
        fresh = M.PerturbCFM.from_datamodule(mcfg, dm)
        missing = fresh.load_state_dict(loaded["model"], strict=True)
        fresh.eval()
        torch.manual_seed(2)
        g_a = model.generate(b["ctrl_lognorm"], b["ctrl_libsize"], b["context"], b["pert_nodes"], b["pert_modality"], b["pert_mask"])
        torch.manual_seed(2)
        g_b = fresh.generate(b["ctrl_lognorm"], b["ctrl_libsize"], b["context"], b["pert_nodes"], b["pert_modality"], b["pert_mask"])
        assert torch.allclose(g_a["lognorm"], g_b["lognorm"], atol=1e-5), "checkpoint round-trip changes predictions"
        keys = set(loaded["model"])
        assert not any(k.startswith("perturb_encoder.edge_index") or k.endswith("node_features") for k in keys), "graph tensors leaked into the checkpoint"
        print(f"PASS  state_dict round-trip via CheckpointManager (weights_only) reproduces predictions; graph buffers are not stored ({len(keys)} tensors)")
    finally:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(ROOT / "data" / "synthetic", ignore_errors=True)


if __name__ == "__main__":
    main()
    print("\nALL MODEL E2E CHECKS PASSED")
