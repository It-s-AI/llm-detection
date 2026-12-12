"""Topic clusters within each genre and generic cluster labels (D-51).

* ``Embedder`` is a protocol; the dev implementation is local TF-IDF + TruncatedSVD (no API, no torch).
  A remote embedder (OpenRouter, D-90) can be plugged in later with the same two methods.
* Clusters: k-means with ``k = n // (min_size * size_factor)``, then the smallest cluster is dissolved
  into its points' nearest remaining centroids until every cluster has ``>= min_size`` texts.
* Labels: top terms by class-based TF-IDF, restricted to *generic* words: lowercase alphabetic, not stop
  words, frequent inside the cluster, and not proper nouns. A word counts as a proper noun when it is
  capitalized in ``>= PROPER_RATIO`` of its non-sentence-initial occurrences in the genre (names, places,
  brands, months, nationalities). ``check_label``/``check_clusters`` re-verify all of this automatically.

Arabic (design 08): tokens are Unicode words of the folded text (``lang.fold``) with the proclitics
``و/ف + ب/ك/ل + ال`` and ``لل`` stripped (``term_key``), so spelling and article variants of a word are one
term; the stop list is ``ar_lexicon.AR_STOP_WORDS``. Arabic has no capital letters, so the proper-noun
rule is replaced by (1) the gazetteer ``ar_lexicon.AR_GAZETTEER`` (given names, countries and nisba stems,
cities, media/brands/organisations, months, religious proper names) and (2) spread: a term is generic only
if it occurs in at least ``AR_MIN_GENRES`` genres of the pool (``ar_generic_ratios``). A label shows each
term in its most frequent unfolded spelling (``مدرسة``, not the comparison form ``مدرسه``).
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from humanizer_eval.lang import AR_DIACRITICS, AR_TATWEEL, fold
from humanizer_eval.pool.ar_lexicon import AR_GAZETTEER, AR_GIVEN_NAMES, AR_STOP_WORDS

PROPER_RATIO = 0.3
_LABEL_TERM = re.compile(r"^[a-z]{3,}$")
# words of >= 3 letters, keeping contractions whole ("don't" must not become the label term "don")
_TOKEN_PATTERN = r"(?u)\b[a-zA-Z][a-zA-Z'\u2019]+[a-zA-Z]\b"  # noqa: S105 (regex, not a secret)

# generic words that carry no topic even though they are not in sklearn's stop list
_EXTRA_STOP = frozenset(
    """
    said says say would could should also like just one two three get got really much many make made
    well even know think time year years people thing things way new use used using good great dont
    didnt doesnt isnt wasnt im ive id youre theyre thats going want see need lot lots may might must
    shall per etc however therefore thus first second last next back still yet ever every something
    anything nothing someone anyone everyone day days week weeks month months today right left take
    took come came give gave look looked feel felt sure let told tell put went done able around away
    another little big long high large small number part place point case fact end life world work
    best better bit far yes okay always never often sometimes maybe probably actually pretty quite
    did does doing mean means meant knew know thought try tried trying looking getting wanted started
    began seen heard asked happened showed based times different example old whole kind sort yeah
    fuck fucking fucked shit shitty damn crap ass bitch
    """.split()
)


def stop_words(lang: str = "en") -> frozenset[str]:
    """English: sklearn's list + generic extras. Arabic: the ``term_key`` forms of ``AR_STOP_WORDS``."""
    if lang == "ar":
        return AR_STOP_KEYS
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    return frozenset(ENGLISH_STOP_WORDS) | _EXTRA_STOP


# --------------------------------------------------------------------------- Arabic terms
#: Arabic letters only (no tatweel U+0640, no digits or diacritics), >= 3 letters
_LABEL_TERM_AR = re.compile("^[ء-غف-ي]{3,}$")
_AR_TOKEN = re.compile(r"[^\W\d_]{2,}")
_AR_PROCLITICS = re.compile("^(?:[وف]?[بكل]?ال|[وف]?لل)")
AR_MIN_GENRES = 3  # a generic Arabic label term occurs in at least this many genres of the pool
AR_MIN_GENRE_DF = 0.0005  # ... in at least this share of a genre's texts (and >= 2 texts)


#: words whose stem itself starts with ``وال`` (folded): ``والد`` (parent), ``والي`` (governor). Without
#: this ``والدين`` (parents) lost ``وال`` as if it were ``و + ال`` and became ``دين`` (name part: نور الدين).
_AR_WAL_STEMS = frozenset(
    pre + stem + suf
    for pre in ("", "و", "ف", "ب", "ل", "ك", "وب", "ول", "فب", "فل")
    for stem, sufs in (
        (
            "والد",
            (
                "",
                "ه",
                "ي",
                "ك",
                "ها",
                "هم",
                "كم",
                "نا",
                "ين",
                "يه",
                "يها",
                "يهم",
                "يك",
                "يكم",
                "ينا",
                "ان",
                "اي",
            ),
        ),
        ("والدت", ("ي", "ه", "ها", "ك", "هم", "كم", "نا")),
        ("والدات", ("", "هم", "نا")),
        ("والي", ("", "ه", "ات")),
    )
    for suf in sufs
)


def _clitic_len(bare: str) -> int:
    """Length of the proclitic + article prefix of an unfolded, diacritic-free Arabic word. Matched on the
    UNFOLDED spelling: the article is plain ``ال``, so a hamza alef (``ألوان`` colours, ``ألعاب`` games,
    ``إلهام`` inspiration) is a root letter, not an article (folding first turned ``ألوان`` into ``وان``)."""
    key = fold(bare, "ar")
    if key in _AR_WAL_STEMS:
        return 1 if key[0] in "وفبلك" and key[1:] in _AR_WAL_STEMS and key[:4] != "والد" else 0
    m = _AR_PROCLITICS.match(bare)
    return m.end() if m and len(bare) - m.end() >= 3 else 0


def _bare(token: str) -> str:
    """A token without diacritics and tatweel (unfolded spelling)."""
    return AR_DIACRITICS.sub("", token.replace(AR_TATWEEL, ""))


def term_key(token: str) -> str:
    """Comparison key of an Arabic word: folded, proclitics + article stripped (``والمدرسة`` -> ``مدرسه``)."""
    bare = _bare(token)
    return fold(bare[_clitic_len(bare) :], "ar")


def term_surface(token: str) -> str:
    """Display form of an Arabic word: unfolded, proclitics + article stripped (``والمدرسة`` -> ``مدرسة``)."""
    bare = _bare(token)
    return bare[_clitic_len(bare) :]


# particles that take attached pronouns (أنه، عليها، لكنهم ...) and the pronoun suffixes
_AR_SUFFIX_BASES = (
    "أن إن لأن كأن لكن عن من في على إلى الى مع عند لدى ل ب ك مثل بين حول بعد قبل دون غير كل بعض نفس ذات"
).split()
_AR_SUFFIXES = "ه ها هم هما هن ك كم كما كن ي ني نا".split()


def _ar_stop_forms() -> set[str]:
    base = set(AR_STOP_WORDS) | {b + s for b in _AR_SUFFIX_BASES for s in _AR_SUFFIXES}
    forms = set()
    for w in base:
        for pre in ("", "و", "ف"):  # conjunctions attach to every function word (ولا، فإن، وهو ...)
            forms.add(fold(pre + w, "ar"))
            forms.add(term_key(pre + w))
    return forms


AR_STOP_KEYS: frozenset[str] = frozenset(_ar_stop_forms())
AR_GAZETTEER_KEYS: frozenset[str] = frozenset(term_key(w) for w in AR_GAZETTEER)
_NISBA = re.compile("(?:يين|يون|يه|ي)$")


def ar_is_gazetteer(key: str) -> bool:
    """A gazetteer name, also as a nisba adjective (``مصريه`` -> ``مصر``)."""
    if key in AR_GAZETTEER_KEYS:
        return True
    base = _NISBA.sub("", key)
    return base != key and len(base) >= 3 and base in AR_GAZETTEER_KEYS


def ar_tokens(text: str) -> list[str]:
    """Raw Arabic word tokens (2+ letters) of a text, in order; diacritics and tatweel are removed first
    (``\\w`` does not match harakat, so ``الشّمس`` would split into ``الش`` + ``مس``)."""
    return _AR_TOKEN.findall(_bare(text))


def ar_analyzer(text: str) -> list[str]:
    """TF-IDF/count analyzer for Arabic: term keys of >= 3 letters, stop words removed."""
    out = []
    for t in ar_tokens(text):
        k = term_key(t)
        if len(k) >= 3 and k not in AR_STOP_KEYS:
            out.append(k)
    return out


def ar_surface_forms(texts: Iterable[str]) -> dict[str, str]:
    """Most frequent display spelling of every term key (ties: alphabetical) -- deterministic."""
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for text in texts:
        for t in ar_tokens(text):
            counts[term_key(t)][term_surface(t)] += 1
    return {k: min(c.items(), key=lambda kv: (-kv[1], kv[0]))[0] for k, c in counts.items()}


def ar_generic_ratios(
    texts_by_genre: Mapping[str, Sequence[str]],
    min_genres: int = AR_MIN_GENRES,
    min_df: float = AR_MIN_GENRE_DF,
) -> dict[str, float]:
    """Arabic counterpart of ``capitalization_ratios``: term key -> 0.0 (generic) or 1.0 (proper/specific).

    Generic = not in the gazetteer and spread: present in >= ``min(min_genres, number of genres)`` genres,
    each time in >= ``max(2, min_df * genre size)`` texts. Names, places and brands missing from the
    gazetteer are concentrated in few genres (a politician in news, a club in forums) and fail the rule."""
    need = min(min_genres, max(len(texts_by_genre), 1))
    spread: Counter[str] = Counter()
    for texts in texts_by_genre.values():
        df: Counter[str] = Counter()
        for t in texts:
            df.update(set(ar_analyzer(t)))
        floor = max(2, min_df * len(texts))
        spread.update(k for k, n in df.items() if n >= floor)
    named = ar_name_context(t for texts in texts_by_genre.values() for t in texts)
    keys = set(spread)
    for texts in texts_by_genre.values():
        for t in texts:
            keys.update(ar_analyzer(t))
    return {k: 0.0 if spread[k] >= need and not ar_is_gazetteer(k) and k not in named else 1.0 for k in keys}


#: words that introduce a person's name (titles, roles) -- the next word is a name
_AR_TITLES = frozenset(
    term_key(w)
    for w in """
    الرئيس الوزير الشيخ السيد السيدة الدكتور الدكتورة الملك الأمير الأميرة السلطان النائب المستشار
    الكاتب الكاتبة الروائي الروائية الشاعر الشاعرة الفنان الفنانة اللاعب اللاعبة المدرب الإمام المهندس
    الأستاذ الأستاذة الباحث الصحفي الصحفية المخرج الممثل الممثلة القائد اللواء العميد العقيد الفريق
    المشير الجنرال الحاج سمو معالي فخامة جلالة سماحة الأديب المفكر المؤرخ الزعيم المرشد الناطق المتحدث
    """.split()
)
#: given names as left context (broader than the gazetteer: common nouns that are also names count here)
_AR_GIVEN = frozenset(term_key(w) for w in AR_GAZETTEER + AR_GIVEN_NAMES)
#: person names only (no places): the byline rules of the news sources
AR_GIVEN_KEYS = frozenset(term_key(w) for w in AR_GIVEN_NAMES)
AR_NAME_CONTEXT_RATIO = 0.15
AR_NAME_CONTEXT_MIN = 5


def ar_name_context(texts: Iterable[str]) -> set[str]:
    """Term keys that follow a title (الرئيس، الكاتب ...) or a given name in >= ``AR_NAME_CONTEXT_RATIO``
    of their occurrences (and >= ``AR_NAME_CONTEXT_MIN`` times): surnames and other names that the
    gazetteer does not list (``الحريري``, ``عاشور``). The Arabic stand-in for "usually capitalized"."""
    total: Counter[str] = Counter()
    after_name: Counter[str] = Counter()
    for text in texts:
        prev = ""
        for tok in ar_tokens(text):
            k = term_key(tok)
            total[k] += 1
            if prev in _AR_TITLES or prev in _AR_GIVEN:
                after_name[k] += 1
            prev = k
    return {
        k
        for k, n in after_name.items()
        if n >= AR_NAME_CONTEXT_MIN and n / total[k] >= AR_NAME_CONTEXT_RATIO and k not in AR_STOP_KEYS
    }


# --------------------------------------------------------------------------- embedders
@runtime_checkable
class Embedder(Protocol):
    name: str

    def fit_transform(self, texts: Sequence[str]) -> np.ndarray: ...

    def transform(self, texts: Sequence[str]) -> np.ndarray: ...


class TfidfSvdEmbedder:
    """Local, dependency-light embedder: TF-IDF (sublinear, English stop words) -> TruncatedSVD -> L2."""

    name = "tfidf-svd"

    def __init__(
        self,
        n_components: int = 100,
        max_features: int = 50_000,
        min_df: int = 2,
        max_df: float = 0.5,
        seed: int = 0,
        lang: str = "en",
    ):
        self.lang = lang
        self.n_components = n_components
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.seed = seed
        self._tfidf = None
        self._svd = None

    def fit_transform(self, texts: Sequence[str]) -> np.ndarray:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize

        n = len(texts)
        tokens = (
            {"analyzer": ar_analyzer}
            if self.lang == "ar"
            else {"stop_words": sorted(stop_words()), "token_pattern": _TOKEN_PATTERN}
        )
        self._tfidf = TfidfVectorizer(
            sublinear_tf=True,
            **tokens,
            min_df=self.min_df if n >= 50 else 1,
            max_df=self.max_df if n >= 50 else 1.0,
            max_features=self.max_features,
        )
        x = self._tfidf.fit_transform(texts)
        k = min(self.n_components, x.shape[1] - 1, n - 1)
        if k < 2:
            self._svd = None
            return normalize(x.toarray())
        self._svd = TruncatedSVD(n_components=k, random_state=self.seed)
        return normalize(self._svd.fit_transform(x))

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        from sklearn.preprocessing import normalize

        if self._tfidf is None:
            raise RuntimeError("fit_transform first")
        x = self._tfidf.transform(texts)
        return normalize(self._svd.transform(x) if self._svd is not None else x.toarray())


# --------------------------------------------------------------------------- proper nouns
_WORD = re.compile(r"[A-Za-z]+")
_SENT_END = set(".!?:;\n")
_OPENERS = set(" \t\"'([{“‘*-")


def capitalization_ratios(texts: Iterable[str]) -> dict[str, float]:
    """For each lowercase word: share of its informative occurrences that are capitalized.

    Sentence-initial occurrences say nothing and are skipped -- except on short all-capitalized lines
    (greetings, sign-offs, signatures such as "Phillip Allen"), which are counted as capitalized: names
    in letters often appear only there.
    """
    total: Counter[str] = Counter()
    caps: Counter[str] = Counter()
    for t in texts:
        for line in t.split("\n"):
            words = _WORD.findall(line)
            if 1 <= len(words) <= 4 and all(w[0].isupper() for w in words):
                for w in words:
                    total[w.lower()] += 1
                    caps[w.lower()] += 1
                continue
            for m in _WORD.finditer(line):
                j = m.start() - 1
                while j >= 0 and line[j] in _OPENERS:
                    j -= 1
                if j < 0 or line[j] in _SENT_END:
                    continue  # sentence-initial: capitalization says nothing
                w = m.group()
                lw = w.lower()
                total[lw] += 1
                if w[0].isupper():
                    caps[lw] += 1
    return {w: caps[w] / c for w, c in total.items()}


def proper_from_ratios(ratios: Mapping[str, float], ratio: float = PROPER_RATIO) -> set[str]:
    return {w for w, r in ratios.items() if r >= ratio}


def proper_terms(texts: Iterable[str], ratio: float = PROPER_RATIO) -> set[str]:
    return proper_from_ratios(capitalization_ratios(texts), ratio)


# --------------------------------------------------------------------------- clustering
@dataclass
class ClusterInfo:
    id: str
    genre: str
    label: str
    size: int
    top_terms: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class GenreClusters:
    genre: str
    assignments: list[str]  # cluster id per input text (same order)
    clusters: list[ClusterInfo]
    embedder: str


def merge_small_clusters(x: np.ndarray, labels: np.ndarray, min_size: int) -> np.ndarray:
    """Dissolve the smallest cluster into the nearest other centroids until all are >= min_size."""
    labels = labels.copy()
    while True:
        ids, sizes = np.unique(labels, return_counts=True)
        if len(ids) <= 1 or sizes.min() >= min_size:
            return labels
        small = ids[np.argmin(sizes)]  # ties -> lowest id, deterministic
        others = [c for c in ids if c != small]
        cents = np.stack([x[labels == c].mean(axis=0) for c in others])
        norms = np.linalg.norm(cents, axis=1, keepdims=True)
        cents = cents / np.where(norms == 0, 1, norms)
        idx = np.where(labels == small)[0]
        nearest = np.argmax(x[idx] @ cents.T, axis=1)
        labels[idx] = np.array(others)[nearest]


def cluster_terms(
    texts: Sequence[str],
    labels: np.ndarray,
    n_top: int = 12,
    caps: Mapping[str, float] | None = None,
    lang: str = "en",
) -> dict[int, list[str]]:
    """Generic top terms per cluster by class-based TF-IDF (BERTopic-style), proper nouns excluded.

    ``caps``: capitalization ratios (``capitalization_ratios``), ideally over the whole pool; words never
    seen in an informative position count as proper (excluded). Arabic: ``ar_generic_ratios`` (keys of
    ``term_key``); the terms come back in their display spelling."""
    from sklearn.feature_extraction.text import CountVectorizer

    stops = stop_words(lang)
    arabic = lang == "ar"
    tokens = (
        {"analyzer": ar_analyzer}
        if arabic
        else {"lowercase": True, "token_pattern": _TOKEN_PATTERN, "stop_words": sorted(stops)}
    )
    cv = CountVectorizer(**tokens, min_df=2 if len(texts) >= 20 else 1)
    x = cv.fit_transform(texts).tocsr()
    vocab = cv.get_feature_names_out()
    if arabic:
        caps = caps if caps is not None else ar_generic_ratios({"_": texts})
        surface = ar_surface_forms(texts)
        allowed = np.array(
            [
                bool(_LABEL_TERM_AR.match(surface.get(t, "")))
                and t not in stops
                and not ar_is_gazetteer(t)
                and caps.get(t, 1.0) < PROPER_RATIO
                for t in vocab
            ]
        )
    else:
        caps = caps if caps is not None else capitalization_ratios(texts)
        allowed = np.array(
            [bool(_LABEL_TERM.match(t)) and t not in stops and caps.get(t, 1.0) < PROPER_RATIO for t in vocab]
        )
    ids = sorted(set(labels.tolist()))
    counts = np.vstack([np.asarray(x[labels == c].sum(axis=0)).ravel() for c in ids]).astype(float)
    dfs = np.vstack([np.asarray((x[labels == c] > 0).sum(axis=0)).ravel() for c in ids])
    sizes = np.array([(labels == c).sum() for c in ids])
    tf = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    avg = counts.sum() / max(len(ids), 1)
    idf = np.log1p(avg / np.maximum(counts.sum(axis=0), 1))
    score = tf * idf
    out: dict[int, list[str]] = {}
    for row, c in enumerate(ids):
        min_df = max(2, int(0.05 * sizes[row]))
        ok = allowed & (dfs[row] >= min_df)
        order = np.argsort(-score[row], kind="stable")
        out[c] = [str(surface[vocab[j]] if arabic else vocab[j]) for j in order if ok[j]][:n_top]
    return out


def make_labels(terms: Mapping[int, list[str]], n_terms: int = 3) -> dict[int, str]:
    """Join the first ``n_terms`` terms; if a label repeats within the genre, swap in the next terms."""
    used: set[str] = set()
    out: dict[int, str] = {}
    for c in sorted(terms):
        cand = terms[c]
        label = ", ".join(cand[:n_terms]) if cand else "general"
        extra = n_terms
        while label in used and extra < len(cand):
            label = ", ".join([*cand[: n_terms - 1], cand[extra]])
            extra += 1
        if label in used:
            label = f"{label}, misc" if label != "general" else "general, misc"
        used.add(label)
        out[c] = label
    return out


def cluster_genre(
    genre: str,
    texts: Sequence[str],
    *,
    min_size: int = 300,
    size_factor: int = 3,
    embedder: Embedder | None = None,
    seed: int = 0,
    n_label_terms: int = 3,
    caps: Mapping[str, float] | None = None,
    lang: str = "en",
) -> GenreClusters:
    """Cluster one genre's texts; every returned cluster has >= ``min_size`` texts when n >= min_size."""
    if not texts:
        raise ValueError(f"no texts for genre {genre!r}")
    emb = embedder or TfidfSvdEmbedder(seed=seed, lang=lang)
    x = emb.fit_transform(texts)
    n = len(texts)
    k = max(1, n // max(1, min_size * size_factor))
    if k == 1:
        raw = np.zeros(n, dtype=int)
    else:
        from sklearn.cluster import KMeans, MiniBatchKMeans

        algo = (
            MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=3, batch_size=4096)
            if n > 50_000
            else KMeans(n_clusters=k, random_state=seed, n_init=5)
        )
        raw = algo.fit_predict(x)
    raw = merge_small_clusters(x, raw, min_size)
    # renumber by size (desc), ties by first appearance -> stable ids
    sizes = Counter(raw.tolist())
    first = {c: i for i, c in reversed(list(enumerate(raw.tolist())))}
    order = sorted(sizes, key=lambda c: (-sizes[c], first[c]))
    remap = {c: i for i, c in enumerate(order)}
    labels = np.array([remap[c] for c in raw.tolist()])
    terms = cluster_terms(texts, labels, caps=caps, lang=lang)
    names = make_labels(terms, n_label_terms)
    clusters = [
        ClusterInfo(
            id=f"{genre}.c{c:02d}",
            genre=genre,
            label=names[c],
            size=int((labels == c).sum()),
            top_terms=terms[c][:10],
        )
        for c in range(len(order))
    ]
    return GenreClusters(
        genre=genre,
        assignments=[f"{genre}.c{c:02d}" for c in labels.tolist()],
        clusters=clusters,
        embedder=getattr(emb, "name", type(emb).__name__),
    )


# --------------------------------------------------------------------------- automatic checks
def check_label(label: str, proper: Iterable[str] = (), max_terms: int = 5, lang: str = "en") -> list[str]:
    """Violations of the 'generic label' rule (empty list = OK). Arabic terms are checked as Arabic
    letters only, against the Arabic stop list and gazetteer; ``proper`` then holds ``term_key`` forms."""
    if lang == "ar":
        return _check_label_ar(label, proper, max_terms)
    problems: list[str] = []
    if not label or not label.strip():
        return ["empty"]
    if any(ch.isdigit() for ch in label):
        problems.append("digit")
    if any(ch.isupper() for ch in label):
        problems.append("uppercase")
    terms = [t.strip() for t in label.split(",")]
    if len(terms) > max_terms:
        problems.append("too_many_terms")
    stops = stop_words() - {"misc", "general"}
    proper_set = set(proper)
    for t in terms:
        if t in {"misc", "general"}:
            continue
        if not _LABEL_TERM.match(t):
            problems.append(f"non_generic_term:{t}")
        elif t in proper_set:
            problems.append(f"proper_noun:{t}")
        elif t in stops:
            problems.append(f"stopword:{t}")
    return problems


def _check_label_ar(label: str, proper: Iterable[str], max_terms: int) -> list[str]:
    problems: list[str] = []
    if not label or not label.strip():
        return ["empty"]
    if any(ch.isdigit() for ch in label):
        problems.append("digit")
    if any(ch.isascii() and ch.isalpha() for ch in label):
        problems.append("latin")
    terms = [t.strip() for t in label.replace("،", ",").split(",")]
    if len(terms) > max_terms:
        problems.append("too_many_terms")
    stops = stop_words("ar")
    proper_set = set(proper)
    for t in terms:
        if t in {"misc", "general"}:
            continue
        k = term_key(t)
        if not _LABEL_TERM_AR.match(t):
            problems.append(f"non_generic_term:{t}")
        elif ar_is_gazetteer(k) or k in proper_set:
            problems.append(f"proper_noun:{t}")
        elif k in stops:
            problems.append(f"stopword:{t}")
    return problems


def check_clusters(
    rows: Iterable[Mapping],
    min_size: int,
    proper_by_genre: Mapping[str, Iterable[str]] | None = None,
) -> list[str]:
    """Check every (genre, cluster) in pool rows: size >= min_size, one consistent generic label per
    cluster, labels unique within a genre. Returns human-readable violations (empty = OK)."""
    sizes: Counter[tuple[str, str]] = Counter()
    labels: dict[tuple[str, str], set[str]] = defaultdict(set)
    lang_of: dict[tuple[str, str], str] = {}
    problems: list[str] = []
    for r in rows:
        g, cid = r["genre"], r.get("cluster_id") or ""
        if not cid:
            problems.append(f"unassigned:{r.get('text_id', '?')}")
            continue
        lang_of[(g, cid)] = r.get("lang") or "en"
        sizes[(g, cid)] += 1
        labels[(g, cid)].add(r.get("cluster_label") or "")
    seen: dict[str, dict[str, str]] = defaultdict(dict)
    for (g, cid), n in sorted(sizes.items()):
        if n < min_size:
            problems.append(f"size:{cid}={n}<{min_size}")
        labs = labels[(g, cid)]
        if len(labs) != 1:
            problems.append(f"inconsistent_label:{cid}")
            continue
        lab = next(iter(labs))
        proper = (proper_by_genre or {}).get(g, ())
        for p in check_label(lab, proper, lang=lang_of.get((g, cid), "en")):
            problems.append(f"label:{cid}:{p}")
        if lab in seen[g]:
            problems.append(f"duplicate_label:{cid}={seen[g][lab]}")
        seen[g][lab] = cid
    return problems
