import copy, shutil, sys, tempfile, time, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from perturb_cfm import utils as U
import train as T

def make_cfg(work: Path, **train_over):
    cfg = U.load_config(ROOT / "configs" / "config.yaml")
    d = cfg.data
    d.h5ad_path = str(work / "t_synthetic.h5ad")
    d.graph.go_annotations_path = str(work / "go.tsv"); d.graph.string_links_path = str(work / "links.txt"); d.graph.string_info_path = str(work / "info.tsv")
    d.n_top_genes = 120
    d.synthetic.n_genes = 300; d.synthetic.n_single_perts, d.synthetic.n_combo_perts = 24, 24
    d.synthetic.n_control_cells_per_context = 600
    d.synthetic.cells_per_pert_min, d.synthetic.cells_per_pert_max = 40, 70
    d.loader.perts_per_batch, d.loader.cells_per_pert = 8, 16
    m = cfg.model
    m.vae.latent_dim, m.vae.hidden_dims = 16, [128, 64]
    m.perturb_encoder.hidden_dim, m.perturb_encoder.learnable_node_dim = 32, 8
    m.vector_field.hidden_dim, m.vector_field.depth, m.vector_field.time_embed_dim = 64, 3, 32
    cfg.output_dir = str(work / "runs"); cfg.name = "smoke"
    t = cfg.train
    t.vae_steps, t.kl_warmup_steps, t.flow_steps = 300, 100, 120
    t.eval_every, t.log_every, t.checkpoint_every, t.n_val_batches, t.val_max_cells = 50, 25, 50, 3, 60
    t.warmup_steps = 20
    for k, v in train_over.items(): setattr(t, k, v)
    return cfg

if __name__ == "__main__":
    work = Path(tempfile.mkdtemp(prefix="pcfm_tr_"))
    try:
        mode = sys.argv[1]
        if mode == "run":
            cfg = make_cfg(work); t0 = time.time()
            tr = T.PerturbCFMTrainer(cfg, device="cpu"); summ = tr.fit()
            print("TIME", round(time.time() - t0), "s"); print(json.dumps(T._json_safe(summ), indent=1)[:1500])
            print(sorted(p.name for p in cfg.checkpoint_dir.rglob("*")))
        elif mode == "beta":
            for beta in (1.0, 5.0, 50.0):
                cfg = make_cfg(work, kl_warmup_steps=20); cfg.model.vae.beta_kl = beta; cfg.name = f"b{beta}"
                try:
                    T.PerturbCFMTrainer(cfg, device="cpu").train_vae()
                    print(f"beta={beta}: no collapse error")
                except T.PosteriorCollapseError as e:
                    print(f"beta={beta}: COLLAPSE ->", str(e)[:100])
    finally:
        shutil.rmtree(work, ignore_errors=True)
