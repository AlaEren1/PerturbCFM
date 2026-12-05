"""Download and format the biological prior knowledge used by the perturbation encoder's gene graph.

    python -I scripts/fetch_priors.py --dest data/priors [--string-min-score 700] [--raw-dir DIR]

Sources (public, user-supplied to the pipeline; nothing is bundled in the repository):
  * Gene Ontology annotations for human (GOA), ``goa_human.gaf.gz``: used as-is. The pipeline keeps biological-process
    annotations only and drops negated ones (see ``GenePriorGraphBuilder._load_go``).
  * STRING v12.0 human protein-protein links (+ protein.info for protein id -> gene symbol). The full links file has ~14 million rows
    and the pipeline's reader is not built for that, so this script STREAMS it once, keeps pairs with combined_score >= --string-min-score
    (default 700, STRING's "high confidence"), maps both proteins to gene symbols, de-duplicates undirected pairs and writes a compact file.

Downloads go into a NEW, EMPTY directory (they are untrusted input: run this script with ``python -I``). A manifest with URLs, sizes,
sha256 hashes, retrieval time and counts is written next to the outputs. Both providers state CC BY 4.0 terms (GO: GO citation
policy; STRING: STRING 2023 NAR paper): cite them when you publish, see the manifest.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import json
import sys
import urllib.request
from pathlib import Path
from typing import Dict, Tuple

SOURCES = {
    "go_gaf": "https://current.geneontology.org/annotations/goa_human.gaf.gz",
    "string_links": "https://stringdb-downloads.org/download/protein.links.v12.0/9606.protein.links.v12.0.txt.gz",
    "string_info": "https://stringdb-downloads.org/download/protein.info.v12.0/9606.protein.info.v12.0.txt.gz",
}


def download(url: str, out: Path) -> Dict[str, object]:
    sha = hashlib.sha256()
    done = 0
    # some servers reject urllib's default user-agent (HTTP 403); identify this script honestly instead
    request = urllib.request.Request(url, headers={"User-Agent": "PerturbCFM-fetch-priors/0.1 (research code; python-urllib)"})
    with urllib.request.urlopen(request, timeout=120) as r, open(out, "wb") as fh:
        expected = int(r.headers.get("Content-Length", 0))
        while True:
            block = r.read(1 << 20)
            if not block:
                break
            fh.write(block)
            sha.update(block)
            done += len(block)
    if expected and done != expected:
        raise RuntimeError(f"{url}: received {done} bytes, expected {expected}")
    return {"url": url, "file": out.name, "bytes": done, "sha256": sha.hexdigest()}


def inspect_gaf(path: Path) -> Dict[str, object]:
    header: Dict[str, str] = {}
    n_bp, n_all = 0, 0
    genes_bp = set()
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("!"):
                if ":" in line and len(header) < 12:
                    k, v = line[1:].split(":", 1)
                    header[k.strip()] = v.strip()
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 15:
                continue
            n_all += 1
            if parts[8] == "P" and "NOT" not in parts[3]:
                n_bp += 1
                genes_bp.add(parts[2].upper())
    return {"gaf_header": {k: header[k] for k in header if k in ("gaf-version", "date-generated", "generated-by", "go-version")},
            "annotations_total": n_all, "annotations_biological_process": n_bp, "genes_with_bp_annotation": len(genes_bp)}


def filter_string(links: Path, info: Path, out: Path, min_score: int) -> Dict[str, object]:
    with gzip.open(info, "rt", encoding="utf-8", errors="replace") as fh:
        reader = csv.reader(fh, delimiter="\t")
        next(reader)  # header: "#string_protein_id  preferred_name  protein_size  annotation"
        symbol = {row[0]: row[1] for row in reader if len(row) >= 2}
    best: Dict[Tuple[str, str], int] = {}
    n_rows = n_kept = n_unmapped = 0
    with gzip.open(links, "rt", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().split()
        if header[:3] != ["protein1", "protein2", "combined_score"]:
            raise RuntimeError(f"unexpected STRING links header: {header}")
        for line in fh:
            n_rows += 1
            a, b, score = line.split()
            score = int(score)
            if score < min_score:
                continue
            sa, sb = symbol.get(a), symbol.get(b)
            if sa is None or sb is None:
                n_unmapped += 1
                continue
            if sa == sb:
                continue
            key = (sa, sb) if sa < sb else (sb, sa)
            if best.get(key, 0) < score:
                best[key] = score
            n_kept += 1
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("protein1 protein2 combined_score\n")
        for (a, b), s in sorted(best.items()):
            fh.write(f"{a} {b} {s}\n")
    genes = {g for pair in best for g in pair}
    return {"links_rows_read": n_rows, "rows_kept_directed": n_kept, "rows_unmapped_to_symbol": n_unmapped, "undirected_pairs_written": len(best), "genes": len(genes), "min_score": min_score}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dest", required=True, help="output directory for the formatted prior files")
    p.add_argument("--raw-dir", default=None, help="NEW EMPTY directory for the raw downloads (default: <dest>/raw_download_<date>)")
    p.add_argument("--string-min-score", type=int, default=700)
    args = p.parse_args(argv)

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
    dest = Path(args.dest)
    raw = Path(args.raw_dir) if args.raw_dir else dest / f"raw_download_{stamp}"
    if raw.exists() and any(raw.iterdir()):
        print(f"ERROR: {raw} is not empty (downloads go into their own new, empty directory)", file=sys.stderr)
        return 2
    raw.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)

    manifest: Dict[str, object] = {"retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "downloads": {}, "licenses": {
        "GO": "CC BY 4.0 (GO citation policy)", "STRING": "CC BY 4.0 (STRING 2023 NAR paper)"}}
    for key, url in SOURCES.items():
        print(f"downloading {key}: {url}", flush=True)
        manifest["downloads"][key] = download(url, raw / Path(url).name)
        print(f"   {manifest['downloads'][key]['bytes'] / 1e6:.1f} MB  sha256 {manifest['downloads'][key]['sha256'][:16]}...", flush=True)

    go_out = dest / "goa_human.gaf.gz"
    go_out.write_bytes((raw / "goa_human.gaf.gz").read_bytes())
    manifest["go"] = {"output": go_out.name, **inspect_gaf(go_out)}
    print("GO :", json.dumps(manifest["go"]), flush=True)

    string_out = dest / f"string_v12_human_hc{args.string_min_score}_symbols.txt"
    manifest["string"] = {"output": string_out.name, **filter_string(raw / "9606.protein.links.v12.0.txt.gz", raw / "9606.protein.info.v12.0.txt.gz", string_out, args.string_min_score)}
    print("STRING:", json.dumps(manifest["string"]), flush=True)

    (dest / "priors_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"wrote {go_out}, {string_out} and priors_manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
