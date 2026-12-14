# Human pools: what they are and how to rebuild them

A period's human reference set H is drawn from a **pool**, one per language: English `pool-full-v2`,
Arabic `pool-ar-v8` (`configs/period.json` → `languages`). This page says what a pool is built from,
how to rebuild both pools from public data, and how to check that a rebuild is byte-for-byte the pool
the evaluator uses (its fingerprints below).

## What is public and what is not

- **The pool is public by design.** It is made of public corpora published before 2022 (D-50), and its
  code, sources, filters and the pinned revision of every corpus are in this repository. Anyone can rebuild it.
- **Knowing the pool gives a miner nothing.** The AI inputs of a period depend on the pool only through
  public metadata: genre, a topical cluster of ≥ 300 texts, length bin, register (D-51). No human text
  takes part in generating them, so there is no source text to look up.
- **The draw is secret until the reveal.** Which texts make up a period's H (and which strata its
  inputs are generated for) follows from the period's secret, committed on chain before the period
  (seed = H(secret ‖ blockhash)) and published with the period's data after it ends
  ([`periods/README.md`](periods/README.md)). The fingerprints on this page identify the pool, not a period.

## Fingerprints

Computed with `scripts/pool_digest.py <pool dir>`:

| Pool | Texts | `content_sha256` (ids + public metadata) | `text_sha256` (ids + texts) |
|---|---|---|---|
| `pool-ar-v8` (built 2026-12-11) | 126,394 | `0b059dcccda9cd7cbea957af8c955303056a75c6035a54b621b485076687294e` | `5c0a441dca679d665f5ad8ca1c03018ab27d52f6b61291a9fce3e383cec729c2` |
| `pool-full-v2` (built 2026-11-09) | 320,021 | `ef4447538905ac2ce232a280fdec83571dab468028e0523c4c5ad04e2051a064` | `49f9b75418a62b33bb176bde1957bc02b218d8522152f046c66b4998cef0b2b7` |

`content_sha256` is also written by the builder into the pool's `manifest.json`. Equal values mean the
same texts under the same ids, with the same genre, cluster, length bin and register. Parquet bytes are
not compared (they depend on the pyarrow version).

## Pinned inputs

Every corpus is read at a fixed commit (`src/humanizer_eval/pool/revisions.py`): the commit each repo was
at when the pool was built (every repo's last change is older than the build; checked 2026-12-12). The
Python package versions of the build are in the pool's `manifest.json` (`versions`); `uv.lock` pins the
rest.

## Rebuilding `pool-ar-v8`

About 1.5 h on 2 CPUs (step 4 alone: 29 min), ~10 GB of disk, free (no API key; a Hugging Face token only lifts rate limits).
Paths are relative to the repository root.

```bash
uv sync

# 1. FineWeb-2 arb_Arab URL prescan: one pass over its 25 parquet files (~106 GB streamed, ~40 min with
#    13 workers; resumable per file). Keeps pre-2022 rows of genre-typed hosts/paths in 14 buckets.
uv run python scripts/build_pool_ar.py prescan --out var/pool-ar-v1/prescan --workers 4

# 2. Raw downloads of the corpora not streamed by the builder (Hespress, SaudiNewsNet, OpenAlex abstracts)
uv run python scripts/fetch_pool_ar_inputs.py --out var/pool-ar-raw

# 3. The extra prescan buckets (sources of report 16, "native sources"); the build reads them from
#    <prescan>/../prescan-extra
uv run python scripts/prescan_ar_extra.py --out var/pool-ar-v1/prescan-extra \
    --hespress var/pool-ar-raw/hespress --saudi var/pool-ar-raw/saudi --openalex var/pool-ar-raw/openalex_ar.jsonl

# 4. The pool (streams the remaining HF corpora; ~1 h without a candidate cache)
uv run python scripts/build_pool_ar.py build --out var/pool-ar-v8 --prescan var/pool-ar-v1/prescan \
    --per-genre 30000 --genre-target homework_answer=12000 --min-cluster-size 300 --stride-divisor 10 --workers 2

# 5. Check
uv run python scripts/pool_digest.py var/pool-ar-v8
```

A streaming worker of `datasets` occasionally dies (`BrokenProcessPool`); every finished source is cached
in `<out>/candidates/`, so re-running step 4 with `--reuse-candidates` resumes.

**Intermediate checks.** The extra buckets of step 3 must match:

| Bucket (`prescan-extra/`) | sha256 |
|---|---|
| `arstories.jsonl` | `4fa5f6006db2c8270f2245265e4edb86b50d35741180e9468db60cd80cb1fb1e` |
| `hespress.jsonl` | `a6cef5906c74cdb00476ab6c9b1dcb5675f0047704f6e9d835fafd8ccdf46a53` |
| `hindawi_novels.jsonl` | `655f36980cec68f38a7b17891d5037aa1729120eba1be8226d19810aacb45ec9` |
| `openalex_egypt.jsonl` | `1f6984df7e3c2e7bba54bfb755a09cce92d1b612b898c2a933f7939366b856b0` |
| `openalex_iraq.jsonl` | `779462dcd2377ee5460dbf0937a49f9bc9f78fbb30eb19c1134bce81fe27781d` |
| `openalex_kuwait.jsonl` | `8c88cc8613eb17ae630448a0a312f5c4203776e7918be4353029b6f254c40a99` |
| `saudinewsnet.jsonl` | `da1f389adf0a96994b937d1513551a6582c5d8b6f36111c1b85d04e805f1cef3` |

and the URL prescan buckets of step 1 (`prescan/<bucket>.jsonl`, rows ordered by `sha256(id)`):

| Bucket (`prescan/`) | sha256 |
|---|---|
| `about.jsonl` | `b0d9ef35981ced01e528d7dff3e807add2cd31950bf105e1f8c6756ea6a8f9b5` |
| `academic.jsonl` | `df870fcc063dfaedfc5262cbb1ea6bd944dfbc9720b07287bc183961d70a5379` |
| `blog.jsonl` | `8a20b1203716462520a80dac702a10518d5dbe04d48fb8d2d7333bd4e22f18a4` |
| `creative_slug.jsonl` | `d644f87066c71cd7b62d26b4842821cda1a889bc862f0a80b2bd1598605663db` |
| `ejabat.jsonl` | `a9476baadfffad648e952ad5b41d31024a1828831777f863c8f09cffde352d24` |
| `essay_slug.jsonl` | `d9bd8ed6714236d8c213c9203bab90b73b7f5a23c2c6156ab8e67ac3c9828280` |
| `fatwa.jsonl` | `6206d671742761c13535aae2a10dc241088b10bcd9c3466b28b6be846bcb008c` |
| `forum.jsonl` | `6fd59572d0a8b3c01b9d31afd2883512b23915bd80b5b7822ddf18a45374d050` |
| `magazine.jsonl` | `369fba9985d0a3214dbb90b8000417c47a786d44498024d69cfcb27bda128960` |
| `market.jsonl` | `b8a74b7f54c98e44b8414dace9d57560cdaf783d4d96f1759bcffb94e627b701` |
| `medical_qa.jsonl` | `e50644b604ad952ef84ee7be29895aca37b6aec85735e730839468607b1510e0` |
| `opinion.jsonl` | `ccf657533ba2c70a3175fef6d707b6b3160fa377db12caae46550d3e13770e38` |
| `press.jsonl` | `b03fda939e32b0c9fe8aeb1816cfad62a3d5e45b97e4ab1f961299f3f5612bda` |
| `qa_site.jsonl` | `452f2c1514311d94a92bfc83e9d2e454f14eb48e0f593d6b3766542dd028306f` |

**What the pool holds** (texts per genre and source; `article_blog`, `email_letter` and `application` have
no Arabic source, and a period renormalises the genre mix over the genres a pool has):

| Genre | Texts | Sources |
|---|---|---|
| news | 30,000 | Hespress (Morocco, local sections) 24,000; SaudiNewsNet (14 Saudi papers, staff bylines) 6,000 |
| review | 30,000 | BRAD (book reviews) 24,792; LABR (book reviews) 5,208 |
| business_marketing | 28,129 | FineWeb-2 business news of Arab outlets 24,548; Arab company/chamber press releases 3,581 |
| essay | 17,907 | FineWeb-2 op-eds 16,709; school-essay sites 878; mawdoo3 essays 212; ZAEBUC 108 |
| homework_answer | 9,163 | FineWeb-2 islamweb consultation answers |
| forum_qa | 5,594 | FineWeb-2 consultation questions 4,057; personal fatwa questions 1,537 |
| academic | 3,764 | FineWeb-2 paper pages 1,482; mominoun 753; OpenAlex abstracts (Egypt 576, Kuwait 272, Iraq 187); ASJP abstracts 494 |
| creative | 1,837 | Hindawi original novels (allowlisted Arab authors) 1,387; FineWeb-2 story sites 319; Arabic Stories Corpus 131 |

Sources with more than 3% confirmed translations in a blind review of 200 texts each were dropped
(owner's cap, 2026-12-11; report [16](reports/16-arabic-pool.md)); the code of every dropped source is
kept with `enabled=False` and the reason.

## Rebuilding `pool-full-v2`

The command of report [02](reports/02-pool.md) ("Full build"), at the pinned revisions:

```bash
uv run python scripts/build_pool_dev.py --out var/pool-full-v2 \
    --per-genre 30000 --min-cluster-size 300 --stride-divisor 10 --workers 48
uv run python scripts/pool_digest.py var/pool-full-v2
```

About 1 h with 48 workers (40 sources streamed from 28 Hugging Face repos, then deduplication,
clustering and writing).

## Verification log

Rebuild of `pool-ar-v8` from scratch, 2026-12-12, on 2 CPUs, from the pinned revisions (a fresh Hugging Face cache):

- step 1: FineWeb-2 file `004_00004` rescanned: the same row counts (977,933 rows, 542,260 pre-2022, 16,659 kept)
  and all 16,659 kept rows identical to the rows of the merged buckets;
- step 2: the downloads identical to the ones the pool was built from (both Hespress parquet files, all 18
  SaudiNewsNet days, the OpenAlex scan);
- step 3: all 7 extra buckets identical (sha256 above);
- step 4: the full build without a candidate cache (every HF corpus streamed again, 29 min): 126,394 texts,
  `content_sha256` and `text_sha256` **equal** to the fingerprints above — the same pool, text for text.

Rebuild of `pool-full-v2` from scratch, 2026-12-14, from the pinned revisions (a fresh Hugging Face cache):
all 40 sources streamed again, then the build: 320,021 texts, `content_sha256` and `text_sha256` **equal** to
the fingerprints above. Two things to know when rebuilding on a small machine:

- `reddit`, `hackernews` and `writingprompts` need more than ~5 GB of RAM in their worker; under a lower
  memory limit the worker is killed and the build stops with `BrokenProcessPool`. Re-run with
  `--reuse-candidates` on a machine with more memory (finished sources stay cached).
- Do not build a source alone with `--sources <id>` and reuse its cached candidates in the full build: alone,
  the source gets its genre's whole quota, its candidates are drawn differently and the pool will not match.

The evaluator's `pool-ar-v8` and `pool-full-v2` have the fingerprints above (the evaluator's `pool-ar-v8` is
byte-identical to the build: same `pool.parquet`).
