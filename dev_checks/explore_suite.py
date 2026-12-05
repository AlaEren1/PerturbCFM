import shutil, sys, tempfile, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from check_model_units import small_dm  # noqa: E402
from check_model_e2e import cycle  # noqa: E402
from perturb_cfm import model as M, metrics as X, baselines as B, utils as U  # noqa: E402


def main():
    work = Path(tempfile.mkdtemp(prefix="pcfm_x_"))
    try:
        U.seed_everything(0)
        dm, mcfg = small_dm(work, seed=5)
        model = M.PerturbCFM.from_datamodule(mcfg, dm)
        opt = torch.optim.AdamW(model.vae_parameters(), lr=2e-3)
        it = cycle(dm.vae_dataloader("train", batch_size=128))
        model.train()
        for s in range(500):
            out = model.vae_loss(next(it), mcfg.vae.beta_kl * min(1.0, s / 150))
            opt.zero_grad(); out["loss"].backward(); opt.step()
        model.freeze_vae(True); model.train()
        opt = torch.optim.AdamW(model.flow_parameters(), lr=1e-3)
        it = cycle(dm.flow_dataloader("train", num_batches=50))
        for s in range(800):
            out = model.flow_loss(next(it), lambda_nspb=0.1)
            opt.zero_grad(); out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.flow_parameters(), 1.0); opt.step()
        model.eval()
        print("trained; flow cfm", out["cfm"].item())

        cfg = X.EvalConfig(max_cells=200, top_w_genes=30)
        suite = X.PerturbationBenchmarkSuite(dm, cfg)
        t0 = time.time()
        report = suite.run({"PerturbCFM": X.PerturbCFMPredictor(model)}, split="test")
        print(f"suite time {time.time() - t0:.0f}s")
        print(report.format(("ns_rmse", "ns_skill", "pearson_w", "pearson_top20", "deg_auprc", "jaccard_top20", "sign_concordance", "lfc_spearman", "pds", "pds_with_targets", "sinkhorn", "sinkhorn_skill", "w1_top", "fano_err")))
        print(report.results["PerturbCFM"].meta["tau0_sq"])
        for m in ("pearson_w", "ns_skill", "pds"):
            for other in ("TrainMean", "GraphRidge", "Additive"):
                print(m, "PerturbCFM vs", other, report.paired("PerturbCFM", other, m))
        print(report.results["PerturbCFM"].per_condition.head(3).T)
        print(report.results["GraphRidge"].per_condition.isna().sum()[lambda s: s > 0])
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
