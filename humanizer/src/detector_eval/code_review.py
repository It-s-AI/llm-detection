"""The code review of a detector bundle before its run (detector-spec DD-18).

Before any pod is rented, the bundle's code is read straight from the pinned commit (HTTP range reads of
the plain ``bundle.tar``: its headers and its small text members, never the weights) and given to Claude
Opus with the competition's rules (``configs/detector_code_review.md``). Three verdicts:

* ``clean``: the evaluation goes on as usual;
* ``violation``: the submission is closed before the run; the miner reads the verdict (with the quoted
  lines) in its own signed status; the owner is told;
* ``gray``: the submission waits for the owner (no time limit), who decides with
  ``scripts/detector_crown.py code-ok|code-reject <id>``; the miner reads the owner's comment either way.

Every quote of a finding is checked word for word against the files that were read: a finding whose quote
is not found does not count, and a violation without one verified quote is a gray zone. A bundle whose
code could not be read in full is never ``clean`` by the review alone. A wheel whose bytes are those of the
file of the same name on PyPI (its published sha256) is a public package as it is: it is listed as such and
needs no reading, so the review reads only the miner's own code. The miner pays the review (the tokens at
the price card's rate), whatever the verdict.

The code goes to Anthropic (through OpenRouter, pinned to Anthropic, no data collection); nothing else of
the bundle leaves the host, and nothing of the period's texts is ever in the prompt.
"""

from __future__ import annotations

import codecs
import hashlib
import io
import json
import logging
import re
import tarfile
import tokenize
import zipfile
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

log = logging.getLogger(__name__)

REVIEW_MODEL = "anthropic/claude-opus-5.6"
RULES_PATH = Path(__file__).resolve().parents[2] / "configs" / "detector_code_review.md"
VERDICTS = ("clean", "gray", "violation")

# what is read from the bundle: text members, and the Python inside small wheels
TEXT_SUFFIXES = {".py", ".pyi", ".pyx", ".pxd", ".json", ".yaml", ".yml", ".toml", ".cfg", ".ini", ".txt",
                 ".md", ".sh", ".c", ".h", ".cpp", ".cc", ".cu", ".rs", ".go", ".js", ".ts", ".jinja",
                 ".tmpl", ".spec"}  # fmt: skip
# importable: one not read means the code was not read in full (``.pth`` path hooks are not: the harness
# puts its install directory on sys.path directly, so they are never processed; a ``.pth`` is a checkpoint)
CODE_SUFFIXES = {".py", ".so", ".pyd", ".pyc", ".pyo", ".dylib", ".whl", ".egg", ".pyz"}
MAX_FILE_BYTES = 512 * 1024  # one text member (a bigger one is listed, not read)
MAX_WHEEL_BYTES = 4 * 2**20  # a wheel this small is opened and its Python read
MAX_CODE_CHARS = 600_000  # all the code given to the model, in UTF-8 bytes (~150k tokens of ASCII code)
FILE_OVERHEAD = 64  # budget bytes a file read costs besides its text (its name and heading in the prompt)
MAX_LISTED = 5_000  # members listed by name in the prompt besides the files read
MAX_MEMBERS = 200_000
MAX_NAME_SHOWN = 300  # a member's name in the prompt's listing is cut to this many characters
MAX_DUPLICATE_NOTES = 50  # members in the archive more than once, named in the notes (the rest counted)
MAX_LISTING_BYTES = 400_000  # the listing of members not read, in UTF-8 bytes (the rest only counted)
MAX_FETCH_BYTES = 512 * 2**20  # bytes read from the bundle's host for one review
MAX_FETCH_REQUESTS = 20_000  # range requests for one review
MAX_OUTPUT_TOKENS = 32_000
PYPI_URL = "https://pypi.org/pypi"
# PEP 503 indexes whose files are public builds too (CUDA builds of torch & co.), looked up when PyPI has no
# file of that name; an index without the project answers 403/404
EXTRA_INDEXES = ("https://download.pytorch.org/whl",)
# CUDA kernels published only as GitHub release assets (GitHub gives each asset's sha256): project -> repo
GITHUB_RELEASES = {"flash-attn": "Dao-AILab/flash-attention", "causal-conv1d": "Dao-AILab/causal-conv1d",
                   "mamba-ssm": "state-spaces/mamba"}  # fmt: skip
GITHUB_API = "https://api.github.com"
DATA_HEAD_BYTES = 16 * 1024  # a large text file outside the code (tokenizer, vocab): its head is read
MAX_HASH_BYTES = 8 * 2**30  # wheel bytes hashed against PyPI in one review (on top of MAX_FETCH_BYTES)
HASH_CHUNK = 8 * 2**20


class ReviewUnavailable(RuntimeError):
    """Our side (the bundle's host or the model) failed: the review is tried again later, never charged."""


class ReadLimit(Exception):
    """The bundle needs more transfer than one review allows: the rest is not read (the bundle's shape)."""


# --- wheels published on PyPI ---------------------------------------------------------------------


_WHEEL_NAME = re.compile(r"^(?P<dist>[^-]+)-(?P<ver>[^-]+)(-\d[^-]*)?-[^-]+-[^-]+-[^-]+\.whl$")


_HREF = re.compile(r'<a\s[^>]*href="(?P<url>[^"#]+)#sha256=(?P<sha>[0-9a-fA-F]{64})"')


class PypiIndex:
    """The sha256 (and size, -1 when the index does not give it) published for a wheel's file name: PyPI
    first, then the ``extra`` PEP 503 indexes, then the official GitHub releases of a few CUDA-kernel
    projects (``None``: no such file anywhere). An index unreachable is our
    side: ``ReviewUnavailable`` (the review is tried again later, never charged)."""

    def __init__(self, client: Any = None, base: str = PYPI_URL, extra: tuple[str, ...] = EXTRA_INDEXES,
                 github: dict[str, str] | None = None):  # fmt: skip
        self.client, self.base = client, base.rstrip("/")
        self.extra = tuple(x.rstrip("/") for x in extra)
        self.github = dict(GITHUB_RELEASES if github is None else github)
        self._cache: dict[tuple[str, str], dict[str, tuple[str, int]]] = {}
        self._simple: dict[tuple[str, str], dict[str, tuple[str, int]]] = {}
        self._releases: dict[tuple[str, str], dict[str, tuple[str, int]]] = {}

    def _release_files(self, dist: str, ver: str) -> dict[str, tuple[str, int]]:
        """The assets of the release ``v<version>`` (local label dropped) of the project's official repo."""
        repo = self.github.get(re.sub(r"[-_.]+", "-", dist).lower())
        if repo is None:
            return {}
        key = (repo, ver.split("+")[0])
        if key not in self._releases:
            r = self._get(f"{GITHUB_API}/repos/{repo}/releases/tags/v{key[1]}")
            if r.status_code == 404:
                self._releases[key] = {}
            elif r.status_code != 200:
                raise ReviewUnavailable(f"GitHub releases of {repo}: HTTP {r.status_code}")
            else:
                try:
                    self._releases[key] = {
                        str(a["name"]): (str(a["digest"]).split(":", 1)[1].lower(), int(a["size"]))
                        for a in r.json().get("assets") or []
                        if str(a.get("digest") or "").startswith("sha256:")}  # fmt: skip
                except (ValueError, KeyError, TypeError, AttributeError) as e:
                    raise ReviewUnavailable(f"GitHub releases of {repo}: unreadable ({type(e).__name__})") from e
        return self._releases[key]

    def _get(self, url: str) -> Any:
        if self.client is None:
            import httpx

            self.client = httpx.Client(follow_redirects=True, timeout=30.0)
        try:
            return self.client.get(url)
        except Exception as e:
            raise ReviewUnavailable(f"package index: {type(e).__name__}") from e

    def _simple_files(self, index: str, dist: str) -> dict[str, tuple[str, int]]:
        from urllib.parse import unquote

        project = re.sub(r"[-_.]+", "-", dist).lower()
        key = (index, project)
        if key not in self._simple:
            r = self._get(f"{index}/{project}/")
            if r.status_code in (403, 404):
                self._simple[key] = {}
            elif r.status_code != 200:
                raise ReviewUnavailable(f"package index {index}: HTTP {r.status_code}")
            else:
                self._simple[key] = {unquote(m["url"].rsplit("/", 1)[-1]): (m["sha"].lower(), -1)
                                     for m in _HREF.finditer(r.text)}  # fmt: skip
        return self._simple[key]

    def _files(self, dist: str, ver: str) -> dict[str, tuple[str, int]]:
        key = (dist.lower(), ver)
        if key not in self._cache:
            r = self._get(f"{self.base}/{dist}/{ver}/json")
            if r.status_code == 404:
                self._cache[key] = {}
            elif r.status_code != 200:
                raise ReviewUnavailable(f"PyPI: HTTP {r.status_code}")
            else:
                try:
                    urls = r.json().get("urls") or []
                    self._cache[key] = {str(u["filename"]): (str(u["digests"]["sha256"]).lower(), int(u["size"]))
                                        for u in urls if u.get("filename") and (u.get("digests") or {}).get("sha256")}  # fmt: skip
                except (ValueError, KeyError, TypeError, AttributeError) as e:
                    raise ReviewUnavailable(f"PyPI: an unreadable answer ({type(e).__name__})") from e
        return self._cache[key]

    def published(self, filename: str) -> tuple[str, int] | None:
        m = _WHEEL_NAME.match(filename)
        if m is None:
            return None
        pub = self._files(m["dist"], m["ver"]).get(filename)
        for index in self.extra:
            if pub is not None:
                break
            pub = self._simple_files(index, m["dist"]).get(filename)
        if pub is None:
            pub = self._release_files(m["dist"], m["ver"]).get(filename)
        return pub


def _sha256_member(f, m: tarfile.TarInfo, allowance: list[int]) -> str | None:
    """The sha256 of a member's bytes read straight from ``f`` in chunks (the hashed bytes have their own
    allowance per review); ``None`` past the allowance."""
    if m.size > allowance[0]:
        return None
    allowance[0] -= m.size
    pos = f.tell()
    if hasattr(f, "max_bytes"):  # HttpRangeFile: the hashed bytes do not count against the code's cap
        f.max_bytes += m.size
        f.max_requests += m.size // HASH_CHUNK + 2
    h, left = hashlib.sha256(), m.size
    f.seek(m.offset_data)
    while left > 0:
        b = f.read(min(HASH_CHUNK, left))
        if not b:
            raise EOFError("the archive ends inside a wheel")
        h.update(b)
        left -= len(b)
    f.seek(pos)
    return h.hexdigest()


def _pypi_wheel(f, m: tarfile.TarInfo, name: str, entry: dict[str, Any], pypi: PypiIndex | None,
                allowance: list[int]) -> bool:  # fmt: skip
    """Whether this wheel is, byte for byte, the PyPI file of its name (then it is not read)."""
    if pypi is None:
        return False
    pub = pypi.published(PurePosixPath(name).name)
    if pub is None or pub[1] not in (-1, m.size):
        return False
    if _sha256_member(f, m, allowance) != pub[0]:
        return False
    entry["read"] = "wheel, identical to the published file of this name (sha256 checked), not read"
    return True


# --- reading the bundle ----------------------------------------------------------------------------


class HttpRangeFile(io.RawIOBase):
    """A remote file read with HTTP range requests, seekable: tarfile reads the headers and skips every
    member's data with a seek. A read fetches exactly what it asks for, at least ``chunk`` bytes (a member's
    header and the byte before it cost one small request), and the last few fetches are kept; one review
    has a cap on the transfer and on the requests (``ReadLimit`` past it)."""

    def __init__(self, url: str, size: int, *, client: Any = None, chunk: int = 8 * 1024,
                 max_bytes: int = MAX_FETCH_BYTES, max_requests: int = MAX_FETCH_REQUESTS):  # fmt: skip
        import httpx

        self.url, self.size, self.chunk = url, int(size), chunk
        self.pos = 0
        self._spans: list[tuple[int, bytes]] = []
        self.client = client or httpx.Client(follow_redirects=True, timeout=60.0)
        self.fetched = 0
        self.requests = 0
        self.max_bytes, self.max_requests = max_bytes, max_requests

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def _fetch(self, start: int, n: int) -> bytes:
        end = min(self.size, start + max(n, self.chunk)) - 1
        if self.requests >= self.max_requests or self.fetched + (end - start + 1) > self.max_bytes:
            raise ReadLimit(f"more than {self.max_requests} range requests or {self.max_bytes} bytes")
        self.requests += 1
        try:
            r = self.client.get(self.url, headers={"Range": f"bytes={start}-{end}"})
        except Exception as e:
            raise ReviewUnavailable(f"reading the bundle: {type(e).__name__}") from e
        if r.status_code != 206:
            raise ReviewUnavailable(f"reading the bundle: HTTP {r.status_code} to a range request")
        b = r.content[: end - start + 1]
        self.fetched += len(b)
        self._spans = [*self._spans[-7:], (start, b)]
        return b

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n == 0:
            return b""
        for s0, b in reversed(self._spans):
            if s0 <= self.pos and self.pos + n <= s0 + len(b):
                out = b[self.pos - s0: self.pos - s0 + n]
                break
        else:
            out = self._fetch(self.pos, n)[:n]
        self.pos += len(out)
        return out

    def readinto(self, buf) -> int:
        b = self.read(len(buf))
        buf[: len(b)] = b
        return len(b)


@dataclass
class BundleCode:
    files: dict[str, str] = field(default_factory=dict)  # name -> text, what the model reads
    listing: list[dict[str, Any]] = field(default_factory=list)  # every member: name, size, read or why not
    notes: list[str] = field(default_factory=list)
    complete: bool = True  # every code member (src/, top level, any importable file, wheels/) was read

    def chars(self) -> int:
        return sum(len(t) for t in self.files.values())


def _is_text(name: str) -> bool:
    p = PurePosixPath(name)
    return p.suffix.lower() in TEXT_SUFFIXES or p.name in ("Dockerfile", "Makefile", "requirements.txt")


PY_SUFFIXES = {".py", ".pyw", ".pyi", ".pyx", ".pxd"}
NOT_UTF8 = "not read (declares a source encoding other than UTF-8)"


def _source_encoding_ok(raw: bytes) -> bool:
    """Whether Python reads these source bytes as the UTF-8 text the review shows (PEP 263 cookie)."""
    try:
        enc, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
        name = codecs.lookup(enc).name
    except (SyntaxError, LookupError):
        return False
    if name in ("utf-8", "utf-8-sig"):
        return True
    # an ASCII-compatible single-byte codec reads pure ASCII bytes as the same text
    return name in ("ascii", "iso8859-1", "latin-1") and raw.isascii()


def _decode(raw: bytes) -> str | None:
    if b"\x00" in raw[:8192]:
        return None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    # line ends as Python's tokenizer reads them (a lone CR ends a line)
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _decode_member(raw: bytes, name: str) -> tuple[str | None, str]:
    """The text the model reads and, when there is none, why it was not read."""
    if PurePosixPath(name).suffix.lower() in PY_SUFFIXES and not _source_encoding_ok(raw):
        return None, NOT_UTF8
    text = _decode(raw)
    return text, ("not read (binary)" if text is None else "read")


def _member_name(name: str) -> str:
    """A member's path as unpacking writes it (``PurePosixPath`` parts: ``./`` and ``//`` dropped)."""
    return "/".join(p for p in PurePosixPath(name).parts if p != "/")


def read_bundle_code(f, pypi: PypiIndex | None = None) -> BundleCode:
    """The code of a plain-tar bundle from a seekable file (``HttpRangeFile`` or a local file). With
    ``pypi``, a wheel identical to its PyPI file is listed as such and not read."""
    out = BundleCode()
    allowance = [MAX_HASH_BYTES]
    head = f.read(512)
    f.seek(0)
    if head[:2] == b"\x1f\x8b" or head[257:262] != b"ustar":
        out.complete = False
        out.notes.append("the bundle is not a plain .tar: its code can only be read by unpacking all of it")
        return out
    budget = MAX_CODE_CHARS
    dups: dict[str, None] = {}  # members in the archive more than once: each name once, in order
    try:
        with tarfile.open(fileobj=f, mode="r:") as tf:
            n = 0
            seen: set[str] = set()
            for m in tf:
                n += 1
                if n > MAX_MEMBERS:
                    out.complete = False
                    out.notes.append(f"more than {MAX_MEMBERS} members: the rest was not listed")
                    break
                name = _member_name(m.name)  # the path unpacking writes (runner/bundle.py)
                try:
                    name.encode("utf-8")
                except UnicodeEncodeError:  # bytes that are not UTF-8 (tarfile keeps them as surrogates)
                    name = name.encode("utf-8", "surrogateescape").decode("utf-8", "backslashreplace")
                    out.listing.append({"name": name, "size": m.size, "read": "not read (name not UTF-8)"})
                    out.complete = False
                    continue
                entry: dict[str, Any] = {"name": name, "size": m.size}
                out.listing.append(entry)
                if not m.isfile():
                    entry["read"] = "not a regular file" if not m.isdir() else "directory"
                    continue
                if name in seen:  # unpacking keeps the last copy: the review cannot tell which one runs
                    out.files.pop(name, None)
                    out.complete = False
                    dups[name] = None
                seen.add(name)
                in_src = name.startswith("src/") or "/" not in name
                # importable wherever it sits (src/ can put any directory on sys.path)
                code = PurePosixPath(name).suffix.lower() in CODE_SUFFIXES
                if name.startswith("wheels/"):
                    if name.endswith(".whl"):
                        if not _pypi_wheel(f, m, name, entry, pypi, allowance):
                            budget = _read_wheel(tf, m, name, entry, out, budget)
                    else:  # only wheels are installed; anything else there is code that was not read
                        entry["read"] = "not read (not a wheel)"
                        out.complete = False
                    continue
                if not _is_text(name):
                    entry["read"] = "not read (not a text file)"
                    if code:
                        out.complete = False
                    continue
                suffix = PurePosixPath(name).suffix.lower()
                if not in_src and not code and suffix not in PY_SUFFIXES and m.size > DATA_HEAD_BYTES:
                    budget = _read_data_head(tf, m, name, entry, out, budget)
                    continue
                if m.size > MAX_FILE_BYTES or m.size + len(name.encode()) + FILE_OVERHEAD > budget:
                    entry["read"] = "not read (too large)"
                    if in_src or code:
                        out.complete = False
                    continue
                src = tf.extractfile(m)
                text, why = _decode_member(src.read(m.size) if src is not None else b"\x00", name)
                if text is None:
                    entry["read"] = why
                    if code or why == NOT_UTF8:
                        out.complete = False
                    continue
                out.files[name] = text
                budget -= len(text.encode()) + len(name.encode()) + FILE_OVERHEAD
                entry["read"] = "read"
    except ReviewUnavailable:
        raise
    except ReadLimit as e:
        out.complete = False
        out.notes.append(f"the archive was not read to the end: {e}")
    except (tarfile.TarError, EOFError, OSError, ValueError, zipfile.BadZipFile, zlib.error,
            NotImplementedError, RuntimeError) as e:  # fmt: skip
        out.complete = False
        out.notes.append(f"the archive could not be read to the end ({type(e).__name__})")
    shown = list(dups)[:MAX_DUPLICATE_NOTES]
    out.notes += [f"{d[:MAX_NAME_SHOWN]} is in the archive more than once" for d in shown]
    if len(dups) > len(shown):
        out.notes.append(f"... and {len(dups) - len(shown)} more members in the archive more than once")
    return out


def _read_data_head(tf: tarfile.TarFile, m: tarfile.TarInfo, name: str, entry: dict[str, Any],
                    out: BundleCode, budget: int) -> int:  # fmt: skip
    """A large text file outside the code (never imported: a tokenizer, a vocabulary, a config): its first
    ``DATA_HEAD_BYTES`` are shown, enough to tell what it holds, and it does not make the review incomplete."""
    cost = DATA_HEAD_BYTES + len(name.encode()) + FILE_OVERHEAD
    if cost > budget:
        entry["read"] = "not read (too large)"
        return budget
    src = tf.extractfile(m)
    raw = src.read(DATA_HEAD_BYTES) if src is not None else b"\x00"
    text = None
    for cut in range(4):  # the head may end inside a UTF-8 character
        text = _decode(raw[: len(raw) - cut])
        if text is not None:
            break
    if text is None:
        entry["read"] = "not read (binary)"
        return budget
    out.files[name] = text
    entry["read"] = f"read, its first {len(raw)} bytes only (a data file, not code)"
    return budget - len(text.encode()) - len(name.encode()) - FILE_OVERHEAD


_UNZIP_ERRORS = (zipfile.BadZipFile, zlib.error, NotImplementedError, RuntimeError, ValueError, EOFError,
                 OSError)  # fmt: skip


def _read_wheel(tf: tarfile.TarFile, m: tarfile.TarInfo, name: str, entry: dict[str, Any], out: BundleCode,
                budget: int) -> int:  # fmt: skip
    if m.size > MAX_WHEEL_BYTES:
        entry["read"] = "wheel, not opened (too large)"
        out.complete = False
        return budget
    src = tf.extractfile(m)
    try:
        z = zipfile.ZipFile(io.BytesIO(src.read(m.size) if src is not None else b""))
    except (zipfile.BadZipFile, ValueError, EOFError, NotImplementedError, zlib.error):
        entry["read"] = "wheel, not a valid zip"
        out.complete = False
        return budget
    read = 0
    for zi in z.infolist():
        if zi.is_dir():
            continue
        code = PurePosixPath(zi.filename).suffix.lower() in CODE_SUFFIXES
        key = f"{name}!/{zi.filename}"
        cost = len(key.encode()) + FILE_OVERHEAD
        if not _is_text(zi.filename) or zi.file_size > MAX_FILE_BYTES or zi.file_size + cost > budget:
            if code:
                out.complete = False
            continue
        try:
            raw = z.read(zi)
        except _UNZIP_ERRORS:
            out.complete = False  # a member that cannot be unpacked (bad CRC, encrypted, an unknown method)
            continue
        text, why = _decode_member(raw, zi.filename)
        if text is None:
            if code or why == NOT_UTF8:
                out.complete = False
            continue
        out.files[key] = text
        budget -= len(text.encode()) + cost
        read += 1
    entry["read"] = f"wheel, {read} text files read of {len(z.infolist())}"
    return budget


# --- the model's verdict -------------------------------------------------------------------------


SCHEMA: dict[str, Any] = {
    "title": "code_review",
    "type": "object",
    "additionalProperties": False,
    "required": ["verdict", "summary", "findings"],
    "properties": {
        "verdict": {"type": "string", "enum": list(VERDICTS)},
        "summary": {"type": "string"},
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["file", "quote", "why"],
                "properties": {"file": {"type": "string"}, "quote": {"type": "string"},
                               "why": {"type": "string"}},
            },
        },
    },
}


@dataclass
class ReviewResult:
    verdict: str  # clean | gray | violation
    summary: str
    findings: list[dict[str, str]] = field(default_factory=list)  # verified quotes only
    dropped: list[dict[str, str]] = field(default_factory=list)  # quotes not found in the files
    notes: list[str] = field(default_factory=list)
    model: str = REVIEW_MODEL
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    listing: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ReviewResult:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    def for_miner(self) -> str:
        """What the miner reads in its status: the verdict's summary and each verified quote."""
        lines = [self.summary.strip()]
        for f in self.findings:
            lines.append(f"- {f['file']}: \"{f['quote'].strip()[:300]}\" ({f['why'].strip()})")
        return "\n".join(x for x in lines if x)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def verify_findings(findings: list[dict[str, str]], files: dict[str, str]) -> tuple[list, list]:
    """Split the findings into those whose quote is in the named file (whitespace aside) and the rest."""
    normed = {k: _norm(v) for k, v in files.items()}
    ok, bad = [], []
    for f in findings:
        q = _norm(str(f.get("quote", "")))
        text = normed.get(str(f.get("file", "")))
        (ok if q and text is not None and q in text else bad).append(f)
    return ok, bad


def _listed(code: BundleCode) -> tuple[list[dict[str, Any]], int]:
    """The members named in the prompt (every one read or opened, then up to ``MAX_LISTED`` others) and how
    many others are left out."""
    def key(e: dict[str, Any]) -> bool:  # a wheel with nothing read costs the budget nothing: listed as rest
        r = str(e.get("read", ""))
        return r == "read" or re.match(r"wheel, [1-9]\d* text files read", r) is not None

    shown = [e for e in code.listing if key(e)]
    rest = [e for e in code.listing if not key(e)]
    listed, size = [], 0
    for e in rest[:MAX_LISTED]:
        size += len(str(e["name"])[:MAX_NAME_SHOWN].encode("utf-8", "backslashreplace")) + 40
        if size > MAX_LISTING_BYTES:
            break
        listed.append(e)
    return shown + listed, len(rest) - len(listed)


def build_messages(code: BundleCode, rules: str) -> list[dict[str, str]]:
    shown, hidden = _listed(code)
    listing = "\n".join(f"{str(e['name'])[:MAX_NAME_SHOWN]}\t{e['size']}\t{e.get('read', '')}" for e in shown)
    if hidden:
        listing += f"\n... and {hidden} more members not read, not listed here"
    parts = [f"## Every member of the bundle (name, bytes, read)\n\n{listing}"]
    if code.notes:
        parts.append("## Notes of the reader\n\n" + "\n".join(f"- {n}" for n in code.notes))
    for name, text in code.files.items():
        parts.append(f"## File: {name}\n\n```\n{text}\n```")
    return [{"role": "system", "content": rules},
            {"role": "user", "content": "\n\n".join(parts)}]  # fmt: skip


class CodeReviewer:
    """One review: the bundle's code to the model, its verdict checked against the files."""

    def __init__(self, router: Any, *, model: str = REVIEW_MODEL, rules: str | None = None,
                 http_client: Any = None, pypi: PypiIndex | None = None):  # fmt: skip
        self.router, self.model = router, model
        self.rules = rules if rules is not None else RULES_PATH.read_text()
        self.http_client = http_client
        self.pypi = pypi if pypi is not None else PypiIndex()

    def read(self, url: str, size: int) -> BundleCode:
        return read_bundle_code(HttpRangeFile(url, size, client=self.http_client), pypi=self.pypi)

    def review_bundle(self, url: str, size: int) -> ReviewResult:
        return self.review(self.read(url, size))

    def review(self, code: BundleCode) -> ReviewResult:
        if not code.files:
            return ReviewResult("gray", "the bundle's code could not be read for the review",
                                notes=list(code.notes), model=self.model, listing=code.listing)  # fmt: skip
        from humanizer_eval.llm.openrouter import HIDDEN, pinned

        try:
            res = self.router.chat(self.model, build_messages(code, self.rules), max_tokens=MAX_OUTPUT_TOKENS,
                                   temperature=0.0, json_schema=SCHEMA, policy=pinned(HIDDEN, ("anthropic",)),
                                   purpose="detector-code-review")  # fmt: skip
        except Exception as e:
            raise ReviewUnavailable(f"the review model: {type(e).__name__}: {str(e)[:200]}") from e
        d = res.json if isinstance(res.json, dict) else None
        base = {"model": self.model, "tokens_in": res.prompt_tokens, "tokens_out": res.completion_tokens,
                "cost_usd": res.cost_usd, "listing": code.listing}  # fmt: skip
        if d is None or d.get("verdict") not in VERDICTS:
            return ReviewResult("gray", "the review gave no readable verdict", notes=list(code.notes), **base)
        ok, bad = verify_findings(list(d.get("findings") or []), code.files)
        verdict, notes = d["verdict"], list(code.notes)
        if verdict == "violation" and not ok:
            verdict = "gray"
            notes.append("a violation without one quote found in the files: decided by the owner")
        if verdict == "clean" and _listed(code)[1]:
            verdict = "gray"
            notes.append("more members than the review lists: decided by the owner")
        if verdict == "clean" and not code.complete:
            verdict = "gray"
            notes.append("the code was not read in full: decided by the owner")
        return ReviewResult(verdict, str(d.get("summary") or "")[:4000], ok, bad, notes, **base)


def card_review_line(card: Any, model: str) -> bool:
    """Whether the quote's card prices the review (a quote made before it was added is not charged)."""
    return model in (card.raw.get("judges") or {})


def dumps(r: ReviewResult) -> str:
    return json.dumps(r.to_dict(), indent=1)
