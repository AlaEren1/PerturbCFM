import shutil, sys, tempfile, traceback
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
from check_model_units import small_dm
from perturb_cfm import model as M, utils as U
work = Path(tempfile.mkdtemp(prefix="pcfm_amp_"))
try:
    dm, mcfg = small_dm(work, seed=5)
    model = M.PerturbCFM.from_datamodule(mcfg, dm)
    vb = next(iter(dm.vae_dataloader("train", batch_size=64)))
    fb = next(iter(dm.flow_dataloader("train", num_batches=1)))
    def run(name, fn):
        try:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out = fn()
            print("OK  ", name, {k: (v.dtype, float(v)) for k, v in out.items() if v.ndim == 0})
        except Exception as e:
            print("FAIL", name, type(e).__name__, str(e)[:160])
    run("vae_loss", lambda: model.vae_loss(vb))
    model.freeze_vae(True); model.train()
    run("flow_loss", lambda: model.flow_loss(fb, lambda_nspb=0.1))
    # after a few updates the field is non-zero: also exercise it
    opt = torch.optim.AdamW(model.flow_parameters(), lr=1e-3)
    for _ in range(3):
        out = model.flow_loss(fb, lambda_nspb=0.1); opt.zero_grad(); out["loss"].backward(); opt.step()
    run("flow_loss after steps", lambda: model.flow_loss(fb, lambda_nspb=0.1))
    model.eval()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        try:
            g = model.generate(fb["ctrl_lognorm"], fb["ctrl_libsize"], fb["context"], fb["pert_nodes"], fb["pert_modality"], fb["pert_mask"])
            print("OK   generate", g["lognorm"].dtype)
        except Exception as e:
            print("FAIL generate", type(e).__name__, str(e)[:160])
finally:
    shutil.rmtree(work, ignore_errors=True)
