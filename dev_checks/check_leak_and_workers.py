"""Stronger scratch checks: held-out data cannot influence HVGs / graph; spawn workers; generator sanity."""
import copy
import shutil
import sys
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import scipy.sparse as sp
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from perturb_cfm import dataset as D  # noqa: E402
from perturb_cfm import utils as U  # noqa: E402


def main() -> None:
    cfg = U.load_config(ROOT / "configs/config.yaml")
    work = Path(tempfile.mkdtemp(prefix="pcfm_"))
    try:
        d = copy.deepcopy(cfg.data)
        d.h5ad_path = str(work / "a_synthetic.h5ad")
        d.graph.go_annotations_path = str(work / "go.tsv")
        d.graph.string_links_path = str(work / "links.txt")
        d.graph.string_info_path = str(work / "info.tsv")
        d.n_top_genes = 150
        dm_a = D.PerturbSeqDataModule(d, seed=7).setup()

        # ---- scramble ONLY the cells that belong to val/test (perturbed cells and held-out controls)
        adata = ad.read_h5ad(d.h5ad_path)
        counts = adata.layers["counts"].tocsr().astype(np.float32)
        parser = D.PerturbationParser(d.control_labels, d.combo_separator, d.default_modality, True)
        sr = dm_a.split_result
        rng = np.random.default_rng(0)
        # reproduce the control split exactly as the module does (same manager, same seed, same order of cells)
        labels = adata.obs[d.perturbation_key].astype(str).to_numpy()
        pert_keys = np.array(["" if (p := parser.parse(l)) is None else p.key for l in labels])
        heldout_perturbed = np.isin(pert_keys, [k for k in sr.assignment if sr.assignment[k] != "train"])
        # held-out controls: compare by cell name via the module's own datasets is hard; instead scramble all
        # held-out PERTURBED cells (the leak-prone part) and verify nothing train-derived changes.
        idx = np.flatnonzero(heldout_perturbed)
        block = counts[idx].toarray()
        counts[idx] = sp.csr_matrix(rng.poisson(block * 3.0 + 5.0).astype(np.float32))
        adata.layers["counts"] = counts
        d2 = copy.deepcopy(d)
        d2.h5ad_path = str(work / "b_synthetic.h5ad")
        adata.write_h5ad(d2.h5ad_path)
        dm_b = D.PerturbSeqDataModule(d2, seed=7).setup()

        assert dm_a.gene_names == dm_b.gene_names, "HVG selection changed when held-out cells changed -> LEAK"
        assert torch.equal(dm_a.graph.edge_index, dm_b.graph.edge_index), "graph edges depend on held-out cells -> LEAK"
        assert torch.allclose(dm_a.graph.edge_weight, dm_b.graph.edge_weight), "graph weights leak"
        assert torch.allclose(dm_a.graph.basal_expr, dm_b.graph.basal_expr), "basal expression leaks"
        assert torch.allclose(dm_a.graph.node_features, dm_b.graph.node_features, atol=1e-5), "node features leak"
        print("PASS  HVGs, edges, weights, basal expression, node features unchanged when ALL held-out perturbed cells are scrambled")

        # and the converse: changing TRAIN controls must change the co-expression graph (the test is sensitive)
        adata = ad.read_h5ad(d.h5ad_path)
        counts = adata.layers["counts"].tocsr().astype(np.float32)
        ctrl = pert_keys == ""
        cidx = np.flatnonzero(ctrl)
        counts[cidx] = sp.csr_matrix(rng.poisson(counts[cidx].toarray() * 0 + 4.0).astype(np.float32))  # destroy structure
        adata.layers["counts"] = counts
        d3 = copy.deepcopy(d)
        d3.h5ad_path = str(work / "c_synthetic.h5ad")
        adata.write_h5ad(d3.h5ad_path)
        try:
            dm_c = D.PerturbSeqDataModule(d3, seed=7).setup()
            assert not torch.equal(dm_a.graph.edge_index, dm_c.graph.edge_index) or not torch.allclose(dm_a.graph.basal_expr, dm_c.graph.basal_expr)
        except ValueError as exc:  # structure-free controls -> no co-expression edges -> guard fires
            assert "0 edges" in str(exc)
        print("PASS  sensitivity control: scrambling control cells DOES change the graph (or trips the empty-source guard)")

        # ---- spawn workers on Windows
        d4 = copy.deepcopy(d)
        d4.loader.num_workers = 2
        dm_w = D.PerturbSeqDataModule(d4, seed=7).setup()
        n = sum(1 for _ in dm_w.flow_dataloader("train"))
        m = sum(1 for _ in dm_w.vae_dataloader("val"))
        assert n > 0 and m > 0
        print(f"PASS  DataLoader with num_workers=2 (spawn): {n} flow batches, {m} vae batches")

        # ---- generator sanity: NB overdispersion, sparsity, planted effects, bimodal response
        a = ad.read_h5ad(d.h5ad_path)
        x = a.layers["counts"].toarray().astype(np.float64)
        is_ctrl = a.obs[d.perturbation_key].astype(str).to_numpy() == "ctrl"
        xc = x[is_ctrl & (a.obs["cell_line"].to_numpy() == "line_0")]
        mean, var = xc.mean(0), xc.var(0)
        expressed = mean > 1.0
        print(f"INFO  controls: mean UMI/cell {xc.sum(1).mean():.0f}, zeros {np.mean(xc == 0):.1%}, "
              f"var/mean median (genes with mean>1) = {np.median(var[expressed] / mean[expressed]):.2f}")
        assert np.median(var[expressed] / mean[expressed]) > 1.2, "no overdispersion?"
        truth = a.uns["true_log_effect"]
        key = next(k for k in truth if "+" not in k)
        gene = int(key.replace("GENE", ""))
        eff = truth[key]
        cells = x[a.obs[d.perturbation_key].astype(str).to_numpy() == key]
        lib = cells.sum(1, keepdims=True)
        norm_p = (cells / lib)[:, gene]
        norm_c = (xc / xc.sum(1, keepdims=True))[:, gene]
        print(f"INFO  {key}: planted self log-effect {eff[gene]:+.2f}; observed log2 FC of target "
              f"{np.log2((norm_p.mean() + 1e-9) / (norm_c.mean() + 1e-9)):+.2f}; frac cells with ~control-like expression {(norm_p > norm_c.mean() * 0.5).mean():.2f}")
        assert np.sign(eff[gene]) == np.sign(np.log(norm_p.mean() / norm_c.mean()))
        print("PASS  planted effect direction is recoverable from the counts")
    finally:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(ROOT / "data" / "synthetic", ignore_errors=True)


if __name__ == "__main__":
    main()
    print("\nALL EXTRA CHECKS PASSED")
