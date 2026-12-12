#!/usr/bin/env python
"""Arabic human pool (design 08, report docs/reports/16-arabic-pool.md).

Two steps; both free (Hugging Face streaming, local TF-IDF/SVD), no paid API.

1. Prescan FineWeb-2 ``arb_Arab`` once (~100 GB read, nothing kept but the selected rows):

       export UV_CACHE_DIR=/workspace/sn32_owner/.uv-cache HF_HOME=/workspace/sn32_owner/humanizer_eval/var/hf-cache
       uv run python scripts/build_pool_ar.py prescan --out var/pool-ar-v1/prescan --workers 12

   Resumable: a file marked done in ``prescan/parts`` is skipped; ``--merge-only`` rebuilds the buckets.

2. Build (same pipeline and schema as the English pool, plus ``lang="ar"``):

       uv run python scripts/build_pool_ar.py build --out var/pool-ar-v1 --per-genre 30000 \\
           --min-cluster-size 300 --stride-divisor 10 --workers 12

   ``--per-genre 300 --min-cluster-size 30`` gives a dev build; ``--reuse-candidates`` re-assembles and
   re-clusters from the cached candidates without the network.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def prescan(args) -> int:
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from humanizer_eval.pool.fineweb_ar import (
        CONTENT_BUCKETS,
        FINEWEB_FILES,
        merge_parts,
        prescan_content_file,
        prescan_file,
    )

    scan = prescan_content_file if args.content else prescan_file

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    files = FINEWEB_FILES[: args.max_files] if args.max_files else FINEWEB_FILES
    if args.files:
        files = tuple(f for f in FINEWEB_FILES if any(k in f for k in args.files.split(",")))
    token = os.environ.get("HF_TOKEN") or None
    if not args.merge_only:
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(scan, f, str(out), token): f for f in files}
            for fut in as_completed(futs):
                rep = fut.result()
                kept = sum(rep.kept.values()) if rep.kept else "cached"
                print(
                    f"[{time.time() - t0:7.0f}s] {rep.file}: rg={rep.row_groups} rows={rep.rows} "
                    f"pre2022={rep.rows_pre2022} kept={kept} {rep.error}",
                    flush=True,
                )
    if args.no_merge:
        return 0
    counts = merge_parts(out, CONTENT_BUCKETS) if args.content else merge_parts(out)
    print(json.dumps(counts, indent=2))
    return 0


def build(args) -> int:
    from humanizer_eval.pool.build import BuildConfig, build_pool, format_stats

    out = args.out
    cfg = BuildConfig(
        out_dir=out,
        lang="ar",
        prescan_dir=(args.prescan or out / "prescan").resolve(),
        per_genre=args.per_genre,
        min_cluster_size=args.min_cluster_size,
        stride_divisor=args.stride_divisor,
        seed=args.seed,
        source_ids=tuple(s for s in args.sources.split(",") if s) or None,
        workers=args.workers,
        reuse_candidates=args.reuse_candidates,
        samples_per_genre=args.samples_per_genre,
        per_genre_overrides={g: int(n) for g, n in (kv.split("=", 1) for kv in args.genre_target)},
    )
    stats = build_pool(cfg)
    print()
    print(format_stats(stats))
    print(f"elapsed {stats['elapsed_s']}s")
    (out / "build_summary.json").write_text(
        json.dumps({k: stats[k] for k in ("total", "elapsed_s", "cluster_check")}, indent=2)
    )
    return 0 if stats["cluster_check"]["ok"] else 1


def samples(args) -> int:
    """``n`` cleaned texts per source (hash-ranked by seed) -> samples_by_source.jsonl / .html for review."""
    import html

    import pyarrow.parquet as pq

    from humanizer_eval.pool.store import rank_key, seed_bytes

    rows = pq.read_table(args.out / "pool.parquet").to_pylist()
    by_src: dict[str, list[dict]] = {}
    for r in rows:
        by_src.setdefault(r["source_id"], []).append(r)
    sb = seed_bytes(args.seed)
    picked = []
    for sid in sorted(by_src):
        rs = sorted(by_src[sid], key=lambda r: rank_key(sb, f"samples/{sid}", r["text_id"]))[: args.n]
        picked += rs
    keys = (
        "source_id",
        "genre",
        "text_id",
        "source_doc_id",
        "date",
        "word_count",
        "register",
        "cluster_label",
    )
    with (args.out / "samples_by_source.jsonl").open("w", encoding="utf-8") as f:
        for r in picked:
            f.write(json.dumps({**{k: r[k] for k in keys}, "text": r["text"]}, ensure_ascii=False) + "\n")
    out = ["<!doctype html><html lang='ar'><head><meta charset='utf-8'><title>Arabic pool samples</title>"]
    out.append("<style>body{font-family:sans-serif;max-width:60rem;margin:auto;padding:1rem}")
    out.append(".t{white-space:pre-wrap;border:1px solid #ccc;padding:.6rem;margin:.4rem 0 1.2rem}</style>")
    out.append("</head><body><h1>Arabic pool: cleaned samples per source</h1>")
    for r in picked:
        meta = " · ".join(str(r[k]) for k in keys)
        out.append(f"<div dir='ltr'><small>{html.escape(meta)}</small></div>")
        out.append(f"<div class='t' dir='rtl'>{html.escape(r['text'])}</div>")
    out.append("</body></html>")
    (args.out / "samples_by_source.html").write_text("\n".join(out), encoding="utf-8")
    print(f"{len(picked)} samples from {len(by_src)} sources -> {args.out}/samples_by_source.(jsonl|html)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prescan")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--max-files", type=int, default=0, help="first N parquet files only (testing)")
    p.add_argument("--merge-only", action="store_true")
    p.add_argument("--no-merge", action="store_true", help="scan only (merge later with --merge-only)")
    p.add_argument(
        "--content",
        action="store_true",
        help="content prescan: buckets academic_text / narrative_text by what the text looks like",
    )
    p.add_argument("--files", default="", help="comma-separated parquet name parts, e.g. 000_00000")
    b = sub.add_parser("build")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--prescan", type=Path, default=None, help="prescan dir (default <out>/prescan)")
    b.add_argument("--per-genre", type=int, default=3000)
    b.add_argument("--min-cluster-size", type=int, default=50)
    b.add_argument("--stride-divisor", type=float, default=1.0)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--sources", default="")
    b.add_argument("--workers", type=int, default=12)
    b.add_argument("--samples-per-genre", type=int, default=20)
    b.add_argument("--reuse-candidates", action="store_true")
    b.add_argument("--genre-target", action="append", default=[], metavar="GENRE=N")
    sm = sub.add_parser("samples")
    sm.add_argument("--out", type=Path, required=True)
    sm.add_argument("--n", type=int, default=10)
    sm.add_argument("--seed", default="review")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)
    return {"prescan": prescan, "build": build, "samples": samples}[args.cmd](args)


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)  # datasets' streaming threads can crash interpreter finalization
