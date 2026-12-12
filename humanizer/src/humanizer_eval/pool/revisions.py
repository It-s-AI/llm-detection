"""Pinned upstream revisions of the corpora the pools (Arabic and English) are built from.

Every read of these repos (``build.py`` streams, the FineWeb-2 prescan, ``prescan_ar_extra.py`` and
``fetch_pool_ar_inputs.py``) goes to the commit below, so a rebuild reads the same bytes as the build of
``pool-ar-v8`` (2026-12-11) and ``pool-full-v2`` (2026-11-09), whatever the repos receive later. Each
pin is the commit the repo was at when the pool was built (every repo's last change is older than the
build; checked 2026-12-12). Repos missing here are read at their current head.
"""

from __future__ import annotations

#: Hugging Face dataset repo -> commit sha
HF_REVISIONS: dict[str, str] = {
    "HuggingFaceFW/fineweb-2": "af9c13333eb981300149d5ca60a8e9d659b276b9",
    "UniversalCEFR/zaebuc_ar": "a51e514d016a1014e023bfdedab0b3cc7c4610d9",
    "Bayanat-Labs/open-arabic-books": "39876c0e7f28c2d16887c7c139800e0df9f87263",
    "Darija/hespress_all_not_darija_only_151k": "37ab9f49ed64f1112548dd26e71c1303d158946e",
    "hilbium/openalex-works": "d19ea5d16cdf29a9b281a4a626702d1d8be07e3e",
    "arbml/Arabic_Stories_Corpus": "e86a9886f063c1a70cd3bc86964d6d1cd366710d",
    "DarjaCore/asjp-cerist": "cfaf2851fdbcc38a183e91968ba48ea11f69771c",
    "elsheikhams/labr-ar": "42c205c5278f3b68a20a0bda261d867bf5fd29b9",
    "arbml/BRAD": "e56902acc46a67a5f18623dd73a38d6685672a3f",
}

#: the English pool (``pool-full-v2``, built 2026-11-09): every repo's last change is older than the build
HF_REVISIONS.update(
    {
        "HuggingFaceGECLM/REDDIT_comments": "54779d3d1f1c1b12e5989f695e13d38b394a558f",
        "HuggingFaceGECLM/REDDIT_submissions": "229261a8756442f8d5dc4cb98f1df1a3ba79eb23",
        "TasfiaS/ASAP-AES": "a46733395585b56c3bbe88f1957360a632ac3e9e",
        "abisee/cnn_dailymail": "96df5e686bee6baa90b8bee7c28b81fa3fa6223d",
        "allenai/c4": "1588ec454efa1a09f29cd18ddd04fe05fc8653a2",
        "common-pile/peS2o": "2caeba1585aaafa3c965410d80af85b09ed11cd9",
        "common-pile/pubmed": "648b8cfc93953ca0663a9c96a8d842a91b98fb64",
        "corbt/enron-emails": "cfc06c758093d90993abce1a43668fb7357258a6",
        "eloukas/edgar-corpus": "7e90f0f342569b35213445f809cfaf3b91f9964f",
        "fabiochiu/medium-articles": "979af3bcd84565e3f47b9eca752d8ec112824953",
        "flax-sentence-embeddings/stackexchange_titlebody_best_voted_answer_jsonl": "5ce5373dcaed72457e1b61860d7368dca0f10179",  # noqa: E501
        "gfissore/arxiv-abstracts-2021": "e4c5fbd4dec8e46a5dc869216fe1c94cc585757a",
        "jkeisling/hacker-news-corpus-2007-2022": "fbdad5742351d0ee1ae578e45140fa2d745ff705",
        "nid989/EssayFroum-Dataset": "73d805de8c0299677d1037085f4272949da330ef",
        "nlpatunt/D_persuade_2": "e46574c188a80d631a57d9a1bc56ff0d74a3fde1",
        "sileod/reddit-WritingPrompts": "80d58369614c23d08154c0ede086f3ef068e1158",
        "smartcat/Amazon_All_Beauty_2018": "96c88b58d5841adb6844f3a763cce510de1dfc50",
        "smartcat/Amazon_Sports_and_Outdoors_2018": "6a1dadc6b87c13555c6183a1bb966efd0201e3ab",
        "smartcat/Amazon_Toys_and_Games_2018": "df7ce1b1077eb815d986b5c9fb870316c4cf342a",
        "stanfordnlp/imdb": "e6281661ce1c48d982bc483cf8a173c1bbeb5d31",
        "tasksource/blog_authorship_corpus": "8d658f137b1844d28b533f67888a6d244f6cc28a",
        "tcapelle/feedback-prize-english-language-learning-fluency": "9a7a03c8b0ee2401b7e33d97f8689ae94c9ccaf7",  # noqa: E501
        "timaeus/pile-nih_exporter": "a47cc18bb25d536873202f0c10ac20ba8ffb91be",
        "timaeus/pile-pubmed_abstracts": "2d733e1624c384e4a97acfd4b93c8e739420b32e",
        "timaeus/pile-stackexchange": "86b507700e8e1a8add449532a319fca1466746ce",
        "vblagoje/cc_news": "81eb2ce0d2a9dad6ad16b68ef750ec290880fa36",
        "webis/args_me": "042bdf645bc980c751e9b217cc77e47624394390",
        "yashraizad/yelp-open-dataset-reviews": "d03b3b2ac802a8c960e82a0eb6f61e33d120c881",
    }
)

#: SaudiNewsNet is read from GitHub (the daily zip files), not from its HF mirror
SAUDINEWSNET_REPO = "inparallel/SaudiNewsNet"
SAUDINEWSNET_COMMIT = "4e39239966c2ae8a3faa591201acb9cd1f51199d"


def revision(hf_id: str) -> str | None:
    """The pinned commit of ``hf_id``, or None (read the current head)."""
    return HF_REVISIONS.get(hf_id)


def hf_path(hf_id: str) -> str:
    """``datasets/<repo>[@<rev>]``: a repo path for ``HfFileSystem`` / ``hf://`` URLs at the pinned commit."""
    rev = revision(hf_id)
    return f"datasets/{hf_id}@{rev}" if rev else f"datasets/{hf_id}"
