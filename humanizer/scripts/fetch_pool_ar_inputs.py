"""Download the raw inputs of ``prescan_ar_extra.py`` at the pinned revisions (``pool/revisions.py``).

The Arabic pool reads three corpora that are not streamed by the builder: the Hespress parquet files,
the SaudiNewsNet daily files (GitHub) and the Arabic abstracts of OpenAlex (a scan of
``hilbium/openalex-works``). This script writes them to ``--out``:

    <out>/hespress/*.parquet       Darija/hespress_all_not_darija_only_151k, data/*.parquet (~250 MB)
    <out>/saudi/<date>.json        SaudiNewsNet, the 18 daily zips of dataset/, unpacked (~120 MB)
    <out>/openalex_ar.jsonl        OpenAlex works with language "ar", an abstract and year < 2022, whose
                                   abstract is >= 50% Arabic letters; the first 80 of the repo's 1936
                                   parquet files in sorted order, as in the build of pool-ar-v8 (a
                                   sample, for time): 6397 rows, ~2 min

Free, no token needed. Then (docs/reports/16-arabic-pool.md, "Rebuilding pool-ar-v8"):

    uv run python scripts/prescan_ar_extra.py --out var/pool-ar-v1/prescan-extra \\
        --hespress <out>/hespress --saudi <out>/saudi --openalex <out>/openalex_ar.jsonl

Usage: ``uv run python scripts/fetch_pool_ar_inputs.py --out var/pool-ar-raw [--only hespress,saudi,openalex]``
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from humanizer_eval.pool.revisions import (
    SAUDINEWSNET_COMMIT,
    SAUDINEWSNET_REPO,
    hf_path,
    revision,
)

HESPRESS = "Darija/hespress_all_not_darija_only_151k"
OPENALEX = "hilbium/openalex-works"
OPENALEX_FILES = 80  # the build of pool-ar-v8 scanned files [0, 80) of the sorted list
SAUDI_DATES = (
    "2015-07-21 2015-07-22 2015-07-23 2015-07-24 2015-07-25 2015-07-26 2015-07-27 2015-07-31 2015-08-01 "
    "2015-08-02 2015-08-03 2015-08-04 2015-08-06 2015-08-07 2015-08-08 2015-08-09 2015-08-10 2015-08-11"
).split()
ARABIC = re.compile(r"[؀-ۿ]")


def hespress(out: Path) -> None:
    from huggingface_hub import hf_hub_download, list_repo_files

    dst = out / "hespress"
    dst.mkdir(parents=True, exist_ok=True)
    rev = revision(HESPRESS)
    for f in sorted(list_repo_files(HESPRESS, repo_type="dataset", revision=rev)):
        if f.startswith("data/") and f.endswith(".parquet"):
            p = hf_hub_download(HESPRESS, f, repo_type="dataset", revision=rev, local_dir=out / "_hespress")
            (dst / Path(f).name).write_bytes(Path(p).read_bytes())
            print("hespress", Path(f).name, flush=True)


def saudi(out: Path) -> None:
    dst = out / "saudi"
    dst.mkdir(parents=True, exist_ok=True)
    for d in SAUDI_DATES:
        url = f"https://github.com/{SAUDINEWSNET_REPO}/raw/{SAUDINEWSNET_COMMIT}/dataset/{d}.zip"
        with urllib.request.urlopen(url, timeout=120) as r:
            zf = zipfile.ZipFile(io.BytesIO(r.read()))
        names = [n for n in zf.namelist() if n.endswith(".json")]
        if len(names) != 1:
            raise SystemExit(f"{url}: expected one JSON file, got {names}")
        (dst / f"{d}.json").write_bytes(zf.read(names[0]))
        print("saudi", d, flush=True)


def _scan(fs, fn: str) -> list[dict]:
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    res = []
    f = pq.ParquetFile(fs.open(fn, block_size=8 * 2**20))
    for rg in range(f.metadata.num_row_groups):
        m = f.read_row_group(rg, columns=["language", "has_abstract", "publication_year"])
        mask = pc.and_(
            pc.and_(pc.equal(m["language"], "ar"), pc.equal(m["has_abstract"], True)),
            pc.less(m["publication_year"], 2022),
        )
        if not (pc.sum(mask).as_py() or 0):
            continue
        cols = ["id", "doi", "title", "abstract", "publication_year", "primary_location", "type"]
        for r in f.read_row_group(rg, columns=cols).filter(mask).to_pylist():
            a = r["abstract"] or ""
            if len(ARABIC.findall(a)) / max(1, len(a)) < 0.5:
                continue
            pl = r["primary_location"] or {}
            src = pl.get("source") or {}
            res.append(
                {
                    "id": r["id"],
                    "doi": r["doi"],
                    "title": r["title"],
                    "year": r["publication_year"],
                    "type": r["type"],
                    "source": src.get("display_name"),
                    "issn": src.get("issn_l"),
                    "host": src.get("host_organization_name"),
                    "landing": pl.get("landing_page_url"),
                    "abstract": a,
                }
            )
    return res


def openalex(out: Path) -> None:
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    files = sorted(fs.ls(f"{hf_path(OPENALEX)}/parquet", detail=False))[:OPENALEX_FILES]
    n = 0
    with ThreadPoolExecutor(8) as ex, (out / "openalex_ar.jsonl").open("w", encoding="utf-8") as fo:
        for i, rows in enumerate(ex.map(lambda fn: _scan(fs, fn), files)):  # map keeps the file order
            for r in rows:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += len(rows)
            if i % 100 == 0:
                print(f"openalex {i}/{len(files)} files, {n} rows", flush=True)
    print(f"openalex {len(files)} files, {n} rows", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default="", help="comma-separated: hespress, saudi, openalex")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    only = set(filter(None, a.only.split(",")))
    for name, fn in (("hespress", hespress), ("saudi", saudi), ("openalex", openalex)):
        if not only or name in only:
            fn(a.out)


if __name__ == "__main__":
    main()
