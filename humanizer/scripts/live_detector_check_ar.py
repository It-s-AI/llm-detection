"""Arabic admission probe of the crown detectors (design 08 item 6; owner OK 2026-12-11). Costs a few dollars.

* 20 Arabic human texts from the Arabic pool (``--pool``, spread over genres) and 20 Arabic AI texts written now
  by 4 of the period's generators on the same genres (Arabic prompts, MSA).
* Every text is scored once per detector without the cache; reported per detector: errors (a 4xx/5xx on
  Arabic must not be read as "caught"), mean AI probability for human and AI texts, AUROC.
* Admission bar: AUROC >= 0.9 on raw AI vs human.

Usage: python scripts/live_detector_check_ar.py --pool var/pool-ar-v8 [--detectors gptzero,pangram,originality]
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from humanizer_eval.budget import open_ledger
from humanizer_eval.config import get_settings
from humanizer_eval.detectors.registry import CROWN_DETECTORS, build_detector
from humanizer_eval.llm.openrouter import OpenRouter
from humanizer_eval.paths import var_dir

GENRES = {
    "academic": "ملخص بحث أكاديمي",
    "essay": "مقال رأي",
    "business_marketing": "خبر اقتصادي عن شركة",
    "forum_qa": "سؤال شخصي في منتدى يطلب فيه الكاتب النصيحة",
    "homework_answer": "إجابة مستشار متخصص عن سؤال أحد القراء",
    "creative": "قصة قصيرة",
    "review": "مراجعة قارئ لرواية قرأها",
    "news": "خبر صحفي محلي",
}
MODELS = (
    "openai/gpt-5.4-mini",
    "google/gemini-3.5-flash",
    "anthropic/claude-haiku-5.5",
    "deepseek/deepseek-v4-pro",
)


def auroc(human: list[float], ai: list[float]) -> float:
    pairs = [(a > h) + 0.5 * (a == h) for a in ai for h in human]
    return sum(pairs) / len(pairs) if pairs else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--detectors", default=",".join(CROWN_DETECTORS))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261211)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    s = get_settings()
    led = open_ledger(s)

    rows = pq.read_table(
        Path(a.pool) / "pool.parquet", columns=["text", "genre", "cluster_label"]
    ).to_pylist()
    by = defaultdict(list)
    for r in rows:
        by[r["genre"]].append(r)
    genres = [g for g in GENRES if by[g]]
    human = [rng.choice(by[genres[i % len(genres)]]) for i in range(a.n)]

    router = OpenRouter(s.openrouter_api_key, led)
    ai = []
    for i, h in enumerate(human):
        g, model = h["genre"], MODELS[i % len(MODELS)]
        prompt = (
            f"اكتب {GENRES[g]} باللغة العربية الفصحى في نحو 220 كلمة. الموضوع: {h['cluster_label']}. "
            "اكتب النص فقط دون عنوان أو مقدمة."
        )
        r = router.chat(model, [{"role": "user", "content": prompt}], max_tokens=1500, temperature=0.8,
                        purpose="detector_probe_ar")  # fmt: skip
        ai.append({"genre": g, "model": model, "text": r.text.strip()})

    out = {
        "human": [{"genre": h["genre"]} for h in human],
        "ai": [{"genre": x["genre"], "model": x["model"]} for x in ai],
    }
    texts_h, texts_ai = [h["text"] for h in human], [x["text"] for x in ai]
    for name in a.detectors.split(","):
        det = build_detector(name, ledger=led, use_cache=False)
        res: dict = {}
        try:
            sh = det.score(texts_h)
            sa = det.score(texts_ai)
            ph = [x.score for x in sh]
            pa = [x.score for x in sa]
            res = {
                "auroc": round(auroc(ph, pa), 3),
                "human_mean": round(statistics.mean(ph), 3),
                "ai_mean": round(statistics.mean(pa), 3),
                "human": [round(x, 3) for x in ph],
                "ai": [round(x, 3) for x in pa],
            }
        except Exception as e:
            res = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
        out[name] = res
        print(name, {k: v for k, v in res.items() if k not in ("human", "ai")})
    path = var_dir() / "calibration" / "detector_probe_ar.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("written", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
