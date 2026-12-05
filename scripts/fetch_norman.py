"""Acquire and prepare the Norman et al. 2019 Perturb-seq data (scPerturb, Zenodo record 7041849) for PerturbCFM.

Three stages, each run with `python -I` (isolated interpreter: the downloaded file is untrusted input):

  download  fetch the file into a NEW EMPTY directory and verify the md5 published by Zenodo
  inspect   read the file (backed, low memory) and print the evidence needed to map it onto the config:
            raw-count check, obs columns, candidate perturbation column / control label / combination separator
  build     write the formatted .h5ad (counts in layers["counts"]) using values CHOSEN by the user after `inspect`;
            validates the labels with the pipeline's own PerturbationParser and refuses to write on a failed count check

Nothing is guessed: `inspect` prints candidates, `build` requires explicit values.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path

RECORD = "7041849"
API = f"https://zenodo.org/api/records/{RECORD}"
DEFAULT_FILE = "NormanWeissman2019_filtered.h5ad"  # the Norman file in this record; a "_raw" file does not exist there
CONTROL_HINTS = ("control", "ctrl", "non-targeting", "nontargeting", "non_targeting", "nt", "negative", "neg", "safe")


# --------------------------------------------------------------------------- download
def cmd_download(args: argparse.Namespace) -> int:
    dest = Path(args.dest)
    if dest.exists() and any(dest.iterdir()):
        print(f"ERROR: {dest} exists and is not empty (downloads go into their own new, empty directory)", file=sys.stderr)
        return 2
    dest.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(API, timeout=60) as r:
        record = json.load(r)
    files = {f["key"]: f for f in record["files"]}
    if args.filename not in files:
        norman = [k for k in files if "norman" in k.lower()]
        print(f"ERROR: '{args.filename}' is not in record {RECORD}. Norman files there: {norman}", file=sys.stderr)
        return 2
    meta = files[args.filename]
    expected = meta["checksum"].split(":", 1)[1]
    url = meta["links"]["self"]
    print(f"record : {record['metadata']['title']} (license {record['metadata'].get('license', {}).get('id')})")
    print(f"file   : {args.filename}  {meta['size'] / 1e6:.1f} MB  md5 {expected}")
    out = dest / args.filename
    md5 = hashlib.md5()
    done = 0
    with urllib.request.urlopen(url, timeout=120) as r, open(out, "wb") as fh:
        while True:
            block = r.read(1 << 20)
            if not block:
                break
            fh.write(block)
            md5.update(block)
            done += len(block)
            if done // (100 << 20) != (done - len(block)) // (100 << 20):
                print(f"  {done / 1e6:.0f} / {meta['size'] / 1e6:.0f} MB", flush=True)
    if done != meta["size"] or md5.hexdigest() != expected:
        print(f"ERROR: integrity check failed (size {done} vs {meta['size']}, md5 {md5.hexdigest()} vs {expected})", file=sys.stderr)
        return 3
    print(f"OK: size and md5 match Zenodo's checksum -> {out}")
    return 0


# --------------------------------------------------------------------------- inspect
def _open(path: str):
    import anndata as ad

    return ad.read_h5ad(path, backed="r")


def cmd_inspect(args: argparse.Namespace) -> int:
    import numpy as np
    import scipy.sparse as sp

    adata = _open(args.src)
    print(f"shape (cells x genes): {adata.shape} | backed: {adata.isbacked}")
    print(f"layers: {list(adata.layers.keys())} | obsm: {list(adata.obsm.keys())} | uns keys: {list(adata.uns.keys())[:12]}")

    # ---- are the counts raw UMIs? check a seeded random sample of rows of X (and of every layer)
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(adata.n_obs, size=min(3000, adata.n_obs), replace=False))
    for name in ["X", *adata.layers.keys()]:
        mat = adata.X if name == "X" else adata.layers[name]
        block = mat[rows]
        block = block.toarray() if sp.issparse(block) else np.asarray(block)
        nonzero = block[block != 0]
        integer = bool(np.all(np.equal(np.mod(nonzero, 1), 0))) if nonzero.size else True
        libs = block.sum(1)
        print(
            f"[{name}] dtype {block.dtype} | min {block.min():.3g} max {block.max():.3g} | all nonzero values integer: {integer} | "
            f"library size median {np.median(libs):.0f} (5-95%: {np.percentile(libs, 5):.0f}-{np.percentile(libs, 95):.0f}) | "
            f"fraction zeros {np.mean(block == 0):.3f}"
        )
    print(f"nnz of X on disk: {adata.X.group['data'].shape[0] if hasattr(adata.X, 'group') else 'n/a'}" if hasattr(adata.X, "group") else "")

    # ---- obs columns
    obs = adata.obs
    print(f"\nobs columns ({len(obs.columns)}): {list(obs.columns)}")
    for col in obs.columns:
        s = obs[col]
        nun = s.nunique()
        head = ", ".join(f"{k}:{v}" for k, v in s.value_counts().head(5).items()) if nun <= 400 or s.dtype == object or str(s.dtype) == "category" else "numeric"
        print(f"  - {col:28s} dtype {str(s.dtype):10s} unique {nun:7d} | top: {head[:150]}")

    # ---- candidate perturbation column / control label / separator
    print("\ncandidate perturbation columns (contain a control-like value):")
    cands = []
    for col in obs.columns:
        s = obs[col]
        if str(s.dtype) not in ("category", "object", "string") and s.dtype != object:
            continue
        vals = s.astype(str)
        lower = vals.str.lower()
        hits = sorted({v for v in vals.unique() if v.lower() in CONTROL_HINTS or v.lower().startswith(("control", "non-target", "ctrl"))})
        if hits:
            n = int(lower.isin([h.lower() for h in hits]).sum())
            cands.append(col)
            print(f"  * {col}: control-like values {hits} cover {n} cells ({100 * n / len(vals):.1f}%); {vals.nunique()} distinct labels")
    for col in cands:
        vals = obs[col].astype(str)
        uniq = vals.unique()
        chars = Counter(ch for v in uniq for ch in v if not ch.isalnum())
        print(f"\n[{col}] non-alphanumeric characters across {len(uniq)} distinct labels: {dict(chars.most_common(8))}")
        print(f"[{col}] sample labels: {sorted(uniq)[:25]}")
        print(f"[{col}] cells per label, smallest 8: {vals.value_counts().tail(8).to_dict()}")

    # ---- var
    var = adata.var
    print(f"\nvar columns: {list(var.columns)} | index sample: {list(var.index[:8])}")
    for col in var.columns:
        if str(var[col].dtype) in ("object", "category", "string"):
            print(f"  - {col}: sample {list(var[col].astype(str).head(5))}")
    return 0


# --------------------------------------------------------------------------- build
def cmd_build(args: argparse.Namespace) -> int:
    import anndata as ad
    import numpy as np
    import scipy.sparse as sp

    out = Path(args.out)
    if out.exists():
        print(f"ERROR: {out} already exists; refusing to overwrite", file=sys.stderr)
        return 2
    if "synthetic" in out.name.lower():
        print("ERROR: the output name must not contain 'synthetic' (reserved for generated data)", file=sys.stderr)
        return 2
    adata = ad.read_h5ad(args.src)
    print(f"loaded {adata.shape}")

    # ---- which matrix holds the raw counts?
    source = args.counts_from
    mat = adata.X if source == "X" else adata.layers[source]
    rows = np.sort(np.random.default_rng(0).choice(adata.n_obs, size=min(5000, adata.n_obs), replace=False))
    block = mat[rows]
    block = block.toarray() if sp.issparse(block) else np.asarray(block)
    nz = block[block != 0]
    if block.min() < 0 or not np.all(np.mod(nz, 1) == 0):
        print(f"ERROR: '{source}' is not raw integer counts (min {block.min()}, non-integers present); refusing to label it as counts", file=sys.stderr)
        return 3
    print(f"[{source}] verified on {len(rows)} sampled cells: non-negative integers, max {block.max():.0f}")
    if not sp.issparse(mat):
        mat = sp.csr_matrix(mat)
    # no copies: the matrix is 2.9 GB and this machine has 7.8 GB of RAM (tocsr / astype(copy=False) return the same object)
    mat = mat.tocsr().astype(np.float32, copy=False)
    adata.layers["counts"] = mat

    # ---- labels must round-trip through the pipeline's own parser
    from perturb_cfm.dataset import PerturbationParser

    parser = PerturbationParser([args.control_label], args.separator, args.default_modality, True)
    labels = adata.obs[args.perturbation_key].astype(str)
    uniq = labels.unique()
    kinds = Counter()
    bad = []
    for lab in uniq:
        try:
            p = parser.parse(lab)
        except Exception as exc:  # noqa: BLE001
            bad.append((lab, str(exc)[:60]))
            continue
        kinds["control" if p is None else ("single" if p.n_targets == 1 else f"combo(k={p.n_targets})")] += 1
    print(f"labels parsed with control={args.control_label!r}, separator={args.separator!r}: {dict(kinds)}; unparsable: {len(bad)} {bad[:5]}")
    if bad:
        return 3
    if kinds["control"] == 0:
        print("ERROR: no control label found", file=sys.stderr)
        return 3

    if args.drop_x:
        adata.X = None  # the counts live in layers["counts"]; avoids storing the matrix twice
    out.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out, compression="gzip")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB)")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--dest", required=True)
    d.add_argument("--filename", default=DEFAULT_FILE)
    d.set_defaults(fn=cmd_download)
    i = sub.add_parser("inspect")
    i.add_argument("--src", required=True)
    i.set_defaults(fn=cmd_inspect)
    b = sub.add_parser("build")
    b.add_argument("--src", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--counts-from", default="X", help="'X' or a layer name that holds the raw counts")
    b.add_argument("--perturbation-key", required=True)
    b.add_argument("--control-label", required=True)
    b.add_argument("--separator", required=True)
    b.add_argument("--default-modality", default="CRISPRa")
    b.add_argument("--drop-x", action="store_true")
    b.set_defaults(fn=cmd_build)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
