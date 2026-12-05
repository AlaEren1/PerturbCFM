"""Scale (N=3000 genes -> multi-chunk + eigsh branch) and prior-file guard checks."""
import copy
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from perturb_cfm import dataset as D  # noqa: E402
from perturb_cfm import utils as U  # noqa: E402


def main() -> None:
    cfg = U.load_config(ROOT / "configs/config.yaml")
    work = Path(tempfile.mkdtemp(prefix="pcfm_scale_"))
    try:
        d = copy.deepcopy(cfg.data)
        d.h5ad_path = str(work / "big_synthetic.h5ad")
        d.graph.go_annotations_path = str(work / "go.tsv")
        d.graph.string_links_path = str(work / "links.txt")
        d.graph.string_info_path = str(work / "info.tsv")
        d.synthetic.n_genes, d.synthetic.n_modules = 3000, 60
        d.synthetic.n_single_perts, d.synthetic.n_combo_perts = 60, 40
        t0 = time.time()
        dm = D.PerturbSeqDataModule(d, seed=11).setup()
        print(f"INFO  setup at G=3000 incl. synthetic generation: {time.time() - t0:.1f}s; stats {dm.graph.stats}")
        g = dm.graph
        assert dm.is_synthetic and dm.summary()["is_synthetic"]

        # ---- graph invariants
        ei, w, attr = g.edge_index.numpy(), g.edge_weight.numpy(), g.edge_attr.numpy()
        pairs = set(zip(ei[0].tolist(), ei[1].tolist()))
        assert all((b, a) in pairs for a, b in pairs), "edge set is not symmetric"
        assert (ei[0] != ei[1]).all(), "self loops"
        assert len(pairs) == ei.shape[1], "duplicate edges"
        assert (w > 0).all() and (w <= 1.0 + 1e-6).all()
        assert (attr.max(axis=1) > 0).all() and (attr >= 0).all()
        assert np.isfinite(g.node_features.numpy()).all() and g.node_features.shape == (3000, 32)
        assert g.node_features.abs().sum(0).min() > 0, "a feature block is all zeros"
        print("PASS  graph invariants: symmetric, no self-loops/duplicates, weights in (0,1], attrs consistent, features finite")

        # ---- chunk-offset correctness: independent co-expression top-k vs graph (rows in different chunks)
        tr = dm.datasets["train"]
        rows = tr.rows[tr.pert_id < 0]
        x = D._lognorm(dm.store.counts[rows], dm.store.libsize[rows], dm.store.target_sum).toarray()
        corr = np.abs(np.corrcoef(x.T))
        np.fill_diagonal(corr, 0.0)
        corr = np.nan_to_num(corr)
        k = d.graph.coexpr_top_k
        ci = g.source_names.index("coexpr")
        coexpr_edges = {(a, b) for a, b, v in zip(ei[0], ei[1], attr[:, ci]) if v > 0}
        for r in [0, 5, 511, 512, 513, 1100, 1535, 1536, 2047, 2048, 2999]:
            top = np.argsort(-corr[r])[:k]
            top = top[corr[r, top] >= d.graph.coexpr_min_abs_corr]
            missing = [int(c) for c in top if (r, int(c)) not in coexpr_edges]
            assert not missing, f"row {r}: expected co-expression neighbours {missing[:5]} missing (chunk-offset bug?)"
            w_expected = corr[r, top]
            w_got = np.array([attr[(ei[0] == r) & (ei[1] == c), ci][0] for c in top])
            assert np.allclose(w_expected, w_got, atol=1e-3), (r, w_expected[:3], w_got[:3])
        print("PASS  co-expression top-k and weights match an independent dense computation for rows across all chunks")

        # spectral features really came from the eigsh branch (N>2500) and are orthogonal-ish, finite
        sp_feat = g.node_features[:, : d.graph.spectral_dim].numpy()
        assert np.abs(np.corrcoef(sp_feat.T) - np.eye(d.graph.spectral_dim)).max() < 0.35
        print("PASS  spectral features (eigsh shift-invert branch) finite and near-decorrelated")

        # ---- guards
        cfg_typo = copy.deepcopy(d)
        cfg_typo.h5ad_path = str(work / "norman.h5ad")  # real-data-looking name that does not exist
        try:
            D.PerturbSeqDataModule(cfg_typo, seed=0).setup()
        except FileNotFoundError:
            print("PASS  missing non-synthetic path raises instead of generating fake data")
        else:
            raise AssertionError("typo path silently generated data")

        # STRING '.detailed'-style file: combined_score is LAST, 'neighborhood' etc. come first
        small = copy.deepcopy(d.graph)
        small.string_info_path = None
        det = work / "detailed.txt"
        det.write_text("protein1 protein2 neighborhood fusion coexpression combined_score\nGENE0001 GENE0002 0 0 0 900\nGENE0003 GENE0004 999 999 999 100\n")
        small.string_links_path = str(det)
        frame = D.GenePriorGraphBuilder(small, 0)._load_string()
        assert len(frame) == 1 and abs(frame["w"].iloc[0] - 0.9) < 1e-6
        print("PASS  STRING detailed file: combined_score picked by NAME (positional read would have used 'neighborhood')")

        # GAF: comments skipped, aspect P only, NOT-qualifier skipped
        gaf = work / "x.gaf"
        row = lambda sym, go, asp, q="": "\t".join(["UniProtKB", "P1", sym, q, go, "PMID:1", "IDA", "", asp, "n", "", "protein", "taxon:9606", "20200101", "X"])  # noqa: E731
        gaf.write_text("!gaf-version: 2.2\n" + "\n".join([row("A", "GO:0000001", "P"), row("A", "GO:0000002", "F"), row("B", "GO:0000001", "P", "NOT"), row("C", "GO:0000001", "P")]) + "\n")
        gcfg = copy.deepcopy(small)
        gcfg.go_annotations_path = str(gaf)
        gcfg.go_term_min_genes = 1
        terms = D.GenePriorGraphBuilder(gcfg, 0)._load_go()
        assert terms == {"A": {"GO:0000001"}, "C": {"GO:0000001"}}, terms
        print("PASS  GAF parsed: symbol col 3, GO col 5, aspect P only, NOT annotations dropped")

        # empty source (wrong namespace) must raise
        bad = copy.deepcopy(d)
        bad.h5ad_path = str(work / "big_synthetic.h5ad")
        bad.graph.go_annotations_path = str(gaf)  # genes A/B/C do not exist in the data
        bad.graph.go_term_min_genes = 1
        try:
            D.PerturbSeqDataModule(bad, seed=11).setup()
        except ValueError as exc:
            assert "0 edges" in str(exc)
            print("PASS  prior file with no overlap with the dataset's genes raises a clear error")
        else:
            raise AssertionError("empty GO layer accepted")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
    print("\nALL SCALE/GUARD CHECKS PASSED")
