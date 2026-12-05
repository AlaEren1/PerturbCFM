"""Unit-level invariants of model.py (no training)."""
import copy
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy.stats as st
import torch
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
from perturb_cfm import dataset as D  # noqa: E402
from perturb_cfm import model as M  # noqa: E402
from perturb_cfm import utils as U  # noqa: E402


def small_dm(work: Path, seed=3, **model_over):
    cfg = U.load_config(ROOT / "configs/config.yaml")
    d = copy.deepcopy(cfg.data)
    d.h5ad_path = str(work / "m_synthetic.h5ad")
    d.graph.go_annotations_path = str(work / "go.tsv")
    d.graph.string_links_path = str(work / "links.txt")
    d.graph.string_info_path = str(work / "info.tsv")
    d.n_top_genes = 120
    d.synthetic.n_genes = 300
    d.synthetic.n_single_perts, d.synthetic.n_combo_perts = 24, 24
    d.synthetic.n_control_cells_per_context = 600
    d.synthetic.cells_per_pert_min, d.synthetic.cells_per_pert_max = 40, 70
    d.loader.perts_per_batch, d.loader.cells_per_pert = 8, 16
    dm = D.PerturbSeqDataModule(d, seed=seed).setup()
    mcfg = copy.deepcopy(cfg.model)
    mcfg.vae.latent_dim, mcfg.vae.hidden_dims = 16, [128, 64]
    mcfg.perturb_encoder.hidden_dim, mcfg.perturb_encoder.learnable_node_dim = 32, 8
    mcfg.vector_field.hidden_dim, mcfg.vector_field.depth, mcfg.vector_field.time_embed_dim = 64, 3, 32
    mcfg.ode.n_steps = 8
    for k, v in model_over.items():
        obj = mcfg
        *path, last = k.split(".")
        for p in path:
            obj = getattr(obj, p)
        setattr(obj, last, v)
    return dm, mcfg


def main() -> None:
    work = Path(tempfile.mkdtemp(prefix="pcfm_m_"))
    torch.manual_seed(0)
    try:
        # ---- NB log-likelihood vs scipy
        x = torch.tensor([0.0, 0.0, 1.0, 3.0, 50.0, 1000.0, 7.0])
        mu = torch.tensor([1e-3, 20.0, 0.5, 3.0, 40.0, 1e4, 7.0])
        th = torch.tensor([0.3, 2.0, 1.0, 10.0, 0.5, 100.0, 1e3])
        got = M.NBManifoldVAE.nb_log_prob(x, mu.log(), th.log()).numpy()
        ref = st.nbinom.logpmf(x.numpy(), th.numpy(), th.numpy() / (th.numpy() + mu.numpy()))
        assert np.allclose(got, ref, rtol=1e-4, atol=1e-4), (got, ref)
        print("PASS  NB log-likelihood matches scipy.stats.nbinom (x=0, large mu, tiny/huge theta)")

        # ---- NB sampler moments
        torch.manual_seed(1)
        s = M.NBManifoldVAE.sample_counts(torch.full((200000,), 8.0), torch.tensor(2.0))
        assert abs(s.mean().item() - 8.0) < 0.1 and abs(s.var().item() - (8 + 64 / 2)) < 1.0, (s.mean(), s.var())
        print(f"PASS  NB sampler: mean {s.mean():.2f} (8), var {s.var():.1f} ({8 + 64 / 2})")

        # ---- SignedHill
        h = M.SignedHill(4, k_init=1.0, n_init=1.5, v_init=2.0)
        xs = torch.linspace(-50, 50, 2001).unsqueeze(-1).expand(-1, 4).clone().requires_grad_(True)
        y = h(xs)
        assert torch.allclose(y, -h(-xs), atol=1e-5), "not odd"
        assert (y[1:] - y[:-1] >= -1e-6).all(), "not monotone"
        assert y.abs().max() <= 2.0 + 1e-4, "exceeds ceiling V"
        y.sum().backward()
        assert torch.isfinite(xs.grad).all() and (h.n >= 1).all() and (h.k > 0).all()
        zero = torch.zeros(3, 4, requires_grad=True)
        h(zero).sum().backward()
        assert torch.isfinite(zero.grad).all() and all(torch.isfinite(p.grad).all() for p in h.parameters())
        print("PASS  SignedHill: odd, monotone, bounded by V, n>=1, K>0, finite gradients incl. x=0")

        # ---- OT: exact permutation, optimal (vs Hungarian), better than random
        solver = M.MinibatchOTSolver(U.OTConfig(method="exact"))
        rng = np.random.default_rng(0)
        z0 = torch.from_numpy(rng.normal(size=(5, 48, 6)))
        z1 = torch.from_numpy(rng.normal(size=(5, 48, 6)) + 1.5)
        idx, info = solver.match_groups(z0, z1)
        for g in range(5):
            assert sorted(idx[g].tolist()) == list(range(48)), "plan row-sampling is not a permutation"
            cost = ((z0[g][:, None] - z1[g][None]) ** 2).sum(-1).numpy()
            r, c = linear_sum_assignment(cost)
            assert abs(cost[np.arange(48), idx[g].numpy()].sum() - cost[r, c].sum()) < 1e-6 * cost.sum(), "not optimal"
        assert info["ot_cost_ratio"] < 1.0
        print(f"PASS  exact OT: permutation, equals Hungarian optimum, cost ratio vs independent coupling {info['ot_cost_ratio']:.2f}")

        sk = M.MinibatchOTSolver(U.OTConfig(method="sinkhorn", reg=0.05))
        idx_s, info_s = sk.match_groups(z0.float(), z1.float())
        assert info_s["ot_cost_ratio"] < 1.0 and idx_s.min() >= 0 and idx_s.max() < 48
        print(f"PASS  sinkhorn OT: valid partners, cost ratio {info_s['ot_cost_ratio']:.2f} (>= exact {info['ot_cost_ratio']:.2f})")

        # ---- OT never crosses contexts (and a global solve WOULD)
        a0 = torch.from_numpy(rng.normal(size=(20, 3)))  # context 0 controls near origin
        a1 = torch.from_numpy(rng.normal(size=(20, 3)) + 50.0)  # context 0 targets far away
        b0 = torch.from_numpy(rng.normal(size=(20, 3)) + 100.0)  # context 1 controls
        b1 = torch.from_numpy(rng.normal(size=(20, 3)) + 1.0)  # context 1 targets sit right next to context-0 controls
        zc0, zc1 = torch.cat([a0, b0]), torch.cat([a1, b1])
        c0 = torch.cat([torch.zeros(20), torch.ones(20)]).long()
        c1 = torch.cat([torch.zeros(20), torch.ones(20)]).long()
        idx_f, _ = solver.match_flat(zc0, c0, zc1, c1)
        assert (c1[idx_f] == c0).all(), "flat OT crossed contexts"
        glob, _ = solver.match_flat(zc0, torch.zeros(40).long(), zc1, torch.zeros(40).long())  # ignore context labels
        assert (c1[glob] != c0).any(), "sensitivity control failed: global solve should cross contexts here"
        try:
            solver.match_flat(zc0, c0, zc1, torch.zeros(40).long())
        except ValueError:
            pass
        else:
            raise AssertionError("missing-context not rejected")
        print("PASS  context-stratified OT never crosses contexts; an unstratified solve does (control); orphan context is rejected")

        dm, mcfg = small_dm(work)
        graph = dm.graph
        dims = dm.dims
        print(f"INFO  dims {dims}")

        # ---- adaLN-Zero identity at init
        model = M.PerturbCFM.from_datamodule(mcfg, dm)
        n = 37
        z = torch.randn(n, 16)
        t = torch.rand(n)
        e = torch.randn(n, 32)
        ctx = torch.randint(0, dims["n_contexts"], (n,))
        v = model.vector_field(z, t, e, ctx)
        assert torch.equal(v, torch.zeros_like(v)), "v_theta != 0 at init"
        for w in (1.0, 2.0, 0.0):
            assert torch.equal(model.velocity(z, t, e, ctx, w), torch.zeros_like(z))
        # block-level identity: with the final layer opened up, blocks must still be identities
        mf = copy.deepcopy(model.vector_field)
        torch.nn.init.normal_(mf.final.proj.weight)
        base = mf.in_proj(z)
        cond = mf.time_mlp(mf.time_embedding(t)) + mf.pert_proj(e) + mf.context_proj(mf.context_embedding(ctx))
        h = base
        for blk in mf.blocks:
            h = blk(h, cond)
        assert torch.equal(h, base), "adaLN-Zero blocks are not identities at init"
        print("PASS  v_theta == 0 exactly at init (also for w_cfg 0/1/2); every residual block is the identity")

        # ---- ODE identity for every solver
        z0 = torch.randn(n, 16)
        for solver_name in ("euler", "midpoint", "rk4", "dopri5"):
            m2 = copy.deepcopy(model)
            m2.cfg.ode.solver = solver_name
            z1, nfe = m2.integrate(z0, e, ctx)
            if solver_name == "dopri5":  # torchdiffeq's float32 output interpolation adds ~3e-6 even for a literal zero field
                assert (z1 - z0).abs().max() < 1e-5, f"dopri5 deviates by {(z1 - z0).abs().max():.2e}"
            else:
                assert torch.equal(z1, z0), f"{solver_name}: ODE solution != z0 at init"
        print("PASS  ODE flow is the identity z_1 == z_0 at init: exact for euler/midpoint/rk4, <1e-5 for dopri5 (float32 interpolation)")

        # ---- learning is not dead: after one step, first block gets gradient
        opt = torch.optim.SGD(model.vector_field.parameters(), lr=0.1)
        for _ in range(2):
            opt.zero_grad()
            ((model.vector_field(z, t, e, ctx) - torch.randn(n, 16)) ** 2).mean().backward()
            first = [p.grad.abs().sum().item() for p in model.vector_field.blocks[0].parameters() if p.grad is not None]
            opt.step()
        assert sum(first) > 0, "first block receives no gradient after the first step"
        print("PASS  after one optimizer step the first block's parameters receive non-zero gradients")

        # ---- encoder invariants
        enc = M.EpistaticGATv2Encoder(graph, dims["n_modalities"], mcfg.perturb_encoder).eval()
        tab = dm.table
        combo = [i for i, p in enumerate(tab.perturbations) if p.n_targets == 2][:6]
        single = [i for i, p in enumerate(tab.perturbations) if p.n_targets == 1][:6]
        ids = torch.tensor(combo)
        nodes, mod, mask = tab.node_index[ids], tab.modality[ids], tab.mask[ids]
        e1 = enc(nodes, mod, mask)
        e2 = enc(nodes.flip(1), mod.flip(1), mask.flip(1))
        assert torch.allclose(e1, e2, atol=1e-5), "encoder is not permutation invariant"
        sid = torch.tensor(single)
        sn, sm, sk_ = tab.node_index[sid], tab.modality[sid], tab.mask[sid]
        pad_a = enc(sn, sm, sk_)
        sn2, sm2 = sn.clone(), sm.clone()
        sn2[~sk_] = 17
        sm2[~sk_] = 2
        assert torch.allclose(pad_a, enc(sn2, sm2, sk_), atol=1e-6), "padded slots leak into the output"
        _, aux = enc(sn, sm, sk_, return_aux=True)
        assert torch.equal(aux["pair"], torch.zeros_like(aux["pair"])), "pair term non-zero for singletons"
        null = enc(sn, sm, torch.zeros_like(sk_))
        assert torch.equal(null, torch.zeros_like(null)), "empty set must map to e = 0"
        print("PASS  encoder: target-order invariant, padding invariant, pair term exactly 0 for singletons, empty set -> e = 0")

        ea = enc(tab.node_index[ids][:, :1], tab.modality[ids][:, :1], torch.ones(len(combo), 1, dtype=torch.bool))
        eb = enc(tab.node_index[ids][:, 1:2], tab.modality[ids][:, 1:2], torch.ones(len(combo), 1, dtype=torch.bool))
        gap = (e1 - (ea + eb)).norm(dim=-1).mean() / e1.norm(dim=-1).mean()
        assert gap > 1e-3
        print(f"PASS  encoder is non-additive: ||e_AB - (e_A + e_B)|| / ||e_AB|| = {gap:.2f}")

        enc.train()
        e_tr = enc(nodes, mod, mask)
        e_tr.pow(2).sum().backward()
        bad = [n_ for n_, p in enc.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        assert not bad, bad
        none = [n_ for n_, p in enc.named_parameters() if p.grad is None]
        print(f"PASS  encoder backward finite; parameters with no gradient in this pass: {none}")

        for flag in (dict(use_hill=False), dict(use_edge_attr=False, use_basal_expression=False, learnable_node_dim=0)):
            c2 = copy.deepcopy(mcfg.perturb_encoder)
            for k, vv in flag.items():
                setattr(c2, k, vv)
            M.EpistaticGATv2Encoder(graph, dims["n_modalities"], c2).eval()(nodes, mod, mask)
        print("PASS  ablation switches (no Hill / no edge attr / no basal / no learnable node embedding) run")

        # ---- node-embedding dropout only in train mode; eval deterministic
        enc.eval()
        assert torch.equal(enc(nodes, mod, mask), enc(nodes, mod, mask))
        print("PASS  eval-mode encoder is deterministic")

        # ---- CFG algebra
        m3 = copy.deepcopy(model)
        for p in m3.vector_field.parameters():
            torch.nn.init.normal_(p, std=0.05)
        vc = m3.vector_field(z, t, e, ctx)
        vn = m3.vector_field(z, t, torch.zeros_like(e), ctx)
        assert torch.allclose(m3.velocity(z, t, e, ctx, 1.0), vc)
        assert torch.allclose(m3.velocity(z, t, e, ctx, 2.5), vn + 2.5 * (vc - vn), atol=1e-5)
        assert torch.allclose(m3.velocity(z, t, e, ctx, 0.0), vn, atol=1e-6)
        print("PASS  CFG: w=1 -> conditional field, w=0 -> null field, general w -> v_null + w (v_cond - v_null)")
    finally:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(ROOT / "data" / "synthetic", ignore_errors=True)


if __name__ == "__main__":
    main()
    print("\nALL MODEL UNIT CHECKS PASSED")
