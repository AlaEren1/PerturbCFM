"""Does the VAE collapse because of beta, training length, or the synthetic data? Sweep beta and probe the latent."""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from check_model_units import ROOT, small_dm  # noqa: E402
from check_model_e2e import cycle, pearson  # noqa: E402
from perturb_cfm import model as M  # noqa: E402
from perturb_cfm import utils as U  # noqa: E402


def run(dm, mcfg, beta, vae_steps, flow_steps, free_bits=0.0):
    U.seed_everything(0)
    mcfg.vae.beta_kl = beta
    model = M.PerturbCFM.from_datamodule(mcfg, dm)
    opt = torch.optim.AdamW(model.vae_parameters(), lr=2e-3)
    it = cycle(dm.vae_dataloader("train", batch_size=128))
    model.train()
    for s in range(vae_steps):
        out = model.vae_loss(next(it), beta * min(1.0, s / 150))
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
    model.eval()
    cells = dm.datasets["train"].get_cells(np.arange(1500))
    with torch.no_grad():
        mu, lv = model.vae.encode(cells["lognorm"], cells["context"])
    active = int((mu.var(0) > 0.01).sum())
    pert = ~cells["is_control"]
    probe = float((mu[pert].mean(0) - mu[~pert].mean(0)).norm() / (mu[~pert].std(0).mean() + 1e-6))
    kl = float(0.5 * (mu.pow(2) + lv.exp() - 1 - lv).sum(-1).mean())

    model.freeze_vae(True)
    model.train()
    opt = torch.optim.AdamW(model.flow_parameters(), lr=1e-3)
    it = cycle(dm.flow_dataloader("train", num_batches=50))
    first = last = None
    hist = []
    for s in range(flow_steps):
        out = model.flow_loss(next(it), lambda_nspb=0.1)
        opt.zero_grad()
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.flow_parameters(), 1.0)
        opt.step()
        hist.append(out["cfm"].item())
    model.eval()
    d = mcfg.vae.latent_dim
    rs = {}
    for split in ("train", "test"):
        preds, trues = [], []
        for b in dm.flow_dataloader(split, num_batches=6, shuffle=False):
            gen = model.generate(b["ctrl_lognorm"], b["ctrl_libsize"], b["context"], b["pert_nodes"], b["pert_modality"], b["pert_mask"])
            with torch.no_grad():
                base = model.vae.expected_lognorm(model.vae.decode_log_rho(gen["z0"].reshape(-1, d), b["context"].repeat_interleave(b["ctrl_lognorm"].shape[1]))).reshape_as(gen["lognorm"])
            preds.append((gen["lognorm"] - base).mean(1))
            trues.append(b["pert_lognorm"].mean(1) - b["ctrl_lognorm"].mean(1))
        preds, trues = torch.cat(preds), torch.cat(trues)
        rs[split] = float(np.mean([pearson(p, t) for p, t in zip(preds, trues)]))
    print(f"beta={beta:<6} KL/cell={kl:6.2f} active dims={active:2d}/{d} pert-vs-ctrl latent separation={probe:5.2f} "
          f"| CFM {np.mean(hist[:20]):.4f}->{np.mean(hist[-20:]):.4f} | corr train {rs['train']:+.3f} test {rs['test']:+.3f}", flush=True)


def main():
    work = Path(tempfile.mkdtemp(prefix="pcfm_sw_"))
    try:
        dm, mcfg = small_dm(work, seed=5)
        # upper bound for the shift signal: oracle = the observed shift itself would give corr 1; a control-only model gives ~0
        for beta in (1.0, 0.1, 0.01, 0.001):
            run(dm, mcfg, beta, vae_steps=800, flow_steps=500)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(ROOT / "data" / "synthetic", ignore_errors=True)


if __name__ == "__main__":
    main()
