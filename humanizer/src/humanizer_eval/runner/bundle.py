"""Submission bundle format and safe inspection (D-60, D-61).

A bundle is a gzip/zstd-free plain `.tar` or `.tar.gz` with:

    submission.json      manifest (see `Manifest`)
    src/                 miner code; the entrypoint module lives here
    wheels/              optional: all Python dependencies as wheels (no network at run time)
    requirements.txt     optional: what to install from wheels/
    weights/             optional: model files

The orchestrator NEVER extracts a bundle; it only reads tar headers and the small
manifest member. Extraction happens inside the isolated evaluation pod.
"""

from __future__ import annotations

import hashlib
import json
import tarfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

ALLOWED_LICENSES = {"MIT", "Apache-2.0", "BSD-3-Clause", "OWNER-GRANT"}
MAX_BUNDLE_BYTES = 50 * 1024**3  # D-61 (100 GB until 2026-11-17)
MAX_HEADER_RECORD = 64 * 1024  # one pax/long-name record
MAX_HEADER_BYTES = 512 * 2**20  # all headers of the archive
MAX_MEMBERS = 200_000
#: with the archive's size known, what the members may unpack to past twice it (the pod's disk is checked for
#: twice the archive plus the base image's room: more than that leaves no room for the rest of the setup)
UNPACK_SLACK_BYTES = 512 * 2**20
MAX_MANIFEST_BYTES = 64 * 1024


class BundleError(ValueError):
    pass


@dataclass
class Manifest:
    name: str
    entrypoint: str = "humanize:humanize"  # module:function inside src/
    license: str = "MIT"
    batch_size: int = 16
    extra: dict = field(default_factory=dict)

    @classmethod
    def parse(cls, raw: bytes) -> Manifest:
        if len(raw) > MAX_MANIFEST_BYTES:
            raise BundleError("manifest too large")
        try:
            d = json.loads(raw)
        except ValueError as e:
            raise BundleError("manifest is not valid JSON") from e
        if not isinstance(d, dict) or not isinstance(d.get("name"), str):
            raise BundleError("manifest must be an object with a string 'name'")
        m = cls(
            name=d["name"][:64],
            entrypoint=str(d.get("entrypoint", "humanize:humanize")),
            license=str(d.get("license", "")),
            batch_size=int(d.get("batch_size", 16)),
        )
        mod, _, fn = m.entrypoint.partition(":")
        if not mod or not fn or not all(p.isidentifier() for p in [*mod.split("."), fn]):
            raise BundleError(f"bad entrypoint {m.entrypoint!r}")
        if m.license not in ALLOWED_LICENSES:
            raise BundleError(f"license {m.license!r} not in {sorted(ALLOWED_LICENSES)}")
        if not 1 <= m.batch_size <= 512:
            raise BundleError("batch_size out of range")
        return m


@dataclass
class BundleInfo:
    sha256: str
    size: int
    members: int
    manifest: Manifest
    unpacked: int = 0  # bytes of the members (what unpacking writes), summed from the tar headers


def _safe_name(name: str) -> bool:
    p = PurePosixPath(name)
    return (
        not p.is_absolute() and ".." not in p.parts and not name.startswith(("/", "\\")) and "\\" not in name
    )


class DiskFull(OSError):
    """Unpacking ran out of disk: the pod's, not the bundle's (an archive bomb is caught by its headers)."""


class TooBig(BundleError):
    pass


class Incomplete(BundleError):
    """Found wrong only at the end of the stream (no manifest): a cut-off download looks the same."""


class Truncated(Incomplete):
    """The archive ended inside a member: a cut-off download, or a truncated file."""


class _HashingReader:
    """The bundle's bytes as tarfile reads them: hashed, counted and capped on the way, so checking the
    sha256, the headers and unpacking take one pass over the archive (a 93 GB bundle took 3 passes, ~1.5 h
    on a pod's disk; 2026-12-14). ``prefix`` holds bytes already read to tell gzip from tar."""

    def __init__(self, f, max_bytes: int, prefix: bytes = b""):
        self.f, self.max_bytes, self.prefix = f, max_bytes, prefix
        self.h = hashlib.sha256(prefix)
        self.n = len(prefix)
        self.eof = False

    def read(self, size: int = -1) -> bytes:
        if self.prefix:
            out, self.prefix = (self.prefix, b"") if size < 0 or size >= len(self.prefix) else (
                self.prefix[:size], self.prefix[size:])  # fmt: skip
            return out
        b = self.f.read(size if size >= 0 else 1 << 20)
        while size < 0 and b:  # read() to the end
            more = self.f.read(1 << 20)
            if not more:
                break
            b += more
        if not b:
            self.eof = True
            return b
        self.n += len(b)
        if self.n > self.max_bytes:
            raise TooBig(f"bundle is more than {self.max_bytes} bytes")
        self.h.update(b)
        return b

    def drain(self) -> None:
        while self.read(1 << 20):
            pass


def _member_mode(m: tarfile.TarInfo) -> int:
    return 0o755 if m.isdir() or m.mode & 0o111 else 0o644


def _copy_member(tf: tarfile.TarFile, m: tarfile.TarInfo, write) -> None:
    """A member's data, all of it: in a stream tarfile returns a short read at the end of the input
    without an error, so a cut-off download would otherwise unpack as a shorter file."""
    src = tf.extractfile(m)
    left = m.size
    while src is not None and left > 0:
        chunk = src.read(min(left, 8 << 20))
        if not chunk:
            raise Truncated(f"the archive ended inside {m.name!r}")
        write(chunk)
        left -= len(chunk)


def _write_member(tf: tarfile.TarFile, m: tarfile.TarInfo, root: Path) -> None:
    """One checked member under ``root``: only directories and regular files exist there (no link is ever
    created, so no path can lead outside), every file readable by the run's unprivileged user."""
    import errno
    import os

    dest = root.joinpath(*PurePosixPath(m.name).parts)
    try:
        if m.isdir():
            dest.mkdir(parents=True, exist_ok=True)
            os.chmod(dest, 0o755)  # noqa: S103 (the run's unprivileged user must read the bundle)
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as out:
            _copy_member(tf, m, out.write)
            os.fchmod(out.fileno(), _member_mode(m))
    except OSError as e:
        if e.errno in (errno.ENOSPC, errno.EDQUOT):
            raise DiskFull(e.errno, "no space left on the pod's disk") from None
        # a file where the archive puts a directory (or the reverse): the archive's own contradiction
        raise BundleError(f"cannot unpack {m.name!r}: {e.strerror}") from None


def scan_bundle(f, max_bytes: int = MAX_BUNDLE_BYTES, extract_to: Path | str | None = None,
                archive_bytes: int | None = None) -> BundleInfo:  # fmt: skip
    """Check a bundle read from a stream (a file, a pipe from the download) in one pass: its sha256, its
    headers and its manifest; with ``extract_to``, each checked member is written there as it streams by.

    Nothing is trusted before the end: the caller compares the sha256 with the committed one and removes
    ``extract_to`` on a mismatch; nothing in it runs before that. Raises ``BundleError`` (the bundle's
    fault), ``Truncated`` (the stream ended inside the archive) or ``DiskFull`` (ours). With
    ``archive_bytes`` (the archive's size), members that unpack to more than twice that (the room the pod
    was checked for; ``UNPACK_SLACK_BYTES`` more at most, or any more when the disk fills) are the
    bundle's: ``TooBig``."""
    root = Path(extract_to) if extract_to is not None else None
    magic = b""
    while len(magic) < 512:  # plain tar or gzip only: bz2/xz decompress slowly enough to stall the pod
        b = f.read(512 - len(magic))
        if not b:
            break
        magic += b
    gz = magic[:2] == b"\x1f\x8b"
    if not gz and magic[257:262] != b"ustar":
        if len(magic) < 512 and not gz:
            raise Truncated("the archive ended early")
        raise BundleError("the bundle must be a plain .tar or a .tar.gz")
    r = _HashingReader(f, max_bytes, magic)
    manifest_raw = None
    n = 0
    total = 0
    try:
        # big reads (tarfile streams in 10 KB pieces by default)
        with tarfile.open(fileobj=r, mode="r|gz" if gz else "r|", bufsize=1 << 20) as tf:
            for m in tf:
                n += 1
                if n > MAX_MEMBERS:
                    raise BundleError("too many files in bundle")
                if not _safe_name(m.name):
                    raise BundleError(f"unsafe path in bundle: {m.name!r}")
                if not (m.isfile() or m.isdir()):
                    raise BundleError(f"only regular files and directories are allowed: {m.name!r}")
                total += m.size
                if total > max_bytes * 2:
                    raise BundleError("uncompressed size too large (possible archive bomb)")
                if root is not None and archive_bytes and total > 2 * archive_bytes + UNPACK_SLACK_BYTES:
                    raise TooBig(f"the bundle unpacks to more than twice its {archive_bytes} bytes")
                # header records (pax, GNU long names) count too: inflated and parsed, never in m.size
                if any(len(str(v)) > MAX_HEADER_RECORD for v in (m.pax_headers or {}).values()) or (
                    tf.offset - total > MAX_HEADER_BYTES
                ):
                    raise BundleError("archive headers too large (possible archive bomb)")
                is_manifest = PurePosixPath(m.name).parts == ("submission.json",) and m.isfile()
                if root is not None:
                    try:
                        _write_member(tf, m, root)
                    except DiskFull:
                        if archive_bytes and total > 2 * archive_bytes:
                            raise TooBig(f"the bundle unpacks to more than twice its {archive_bytes} bytes"
                                         ) from None  # fmt: skip
                        raise
                    if is_manifest:
                        manifest_raw = (root / "submission.json").read_bytes()[: MAX_MANIFEST_BYTES + 1]
                elif is_manifest:
                    buf = bytearray()
                    _copy_member(tf, m, lambda c, buf=buf: buf.extend(c[: MAX_MANIFEST_BYTES + 1 - len(buf)]))
                    manifest_raw = bytes(buf)
                elif m.isfile():
                    _copy_member(tf, m, lambda c: None)  # read through: a short member is a cut-off stream
        r.drain()  # bytes after the archive's end are part of the file (and of its sha256)
    except (tarfile.TarError, EOFError, zlib.error) as e:
        if r.eof or isinstance(e, EOFError):
            raise Truncated(f"the archive ended early: {e}") from None
        raise BundleError(f"not a valid archive: {e}") from None
    if manifest_raw is None:
        raise Incomplete("submission.json missing")
    return BundleInfo(r.h.hexdigest(), r.n, n, Manifest.parse(manifest_raw), unpacked=total)


def inspect_bundle(path: Path | str, max_bytes: int = MAX_BUNDLE_BYTES) -> BundleInfo:
    """Validate tar headers and the manifest without extracting anything (one pass over the file)."""
    path = Path(path)
    size = path.stat().st_size
    if size > max_bytes:
        raise BundleError(f"bundle is {size} bytes > {max_bytes}")
    with path.open("rb") as f:
        try:
            return scan_bundle(f, max_bytes)
        except Incomplete as e:  # a file on disk: nothing was cut off, the bundle is simply not valid
            raise BundleError(str(e)) from None


def pack_bundle(src_dir: Path | str, out_path: Path | str) -> Path:
    """Helper for miners/tests: pack a directory into a bundle (regular files only)."""
    src_dir, out_path = Path(src_dir), Path(out_path)
    with tarfile.open(out_path, "w:gz") as tf:
        for p in sorted(src_dir.rglob("*")):
            if p.is_symlink():
                raise BundleError(f"symlinks are not allowed: {p}")
            if p.is_file():
                tf.add(p, arcname=str(p.relative_to(src_dir)))
    return out_path


#: exit codes of the pod-side script. 1 (invalid) and 5 (too big) follow from bytes the server sent, the
#: miner's however the download ended; 2 (sha256) and 4 (incomplete) are known only at the end, the
#: download's fault when it did not complete; 3 (disk full) is ours
EXIT_INVALID, EXIT_SHA256, EXIT_DISK, EXIT_INCOMPLETE, EXIT_TOO_BIG = 1, 2, 3, 4, 5


def _main(argv: list[str]) -> int:
    """On the evaluation pod (stdlib only):

    python3 inspect_bundle.py bundle.tar                               check a file
    ... | python3 inspect_bundle.py - --extract DIR --sha256 HEX [--max-bytes N]
                                                                       check and unpack a stream
    """
    import argparse
    import sys

    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--extract")
    ap.add_argument("--sha256")
    ap.add_argument("--max-bytes", type=int, default=MAX_BUNDLE_BYTES)
    ap.add_argument("--archive-bytes", type=int, default=None, help="the archive's size, when known")
    a = ap.parse_args(argv)
    f = sys.stdin.buffer if a.path == "-" else open(a.path, "rb")  # noqa: SIM115
    try:
        info = scan_bundle(f, a.max_bytes, a.extract, archive_bytes=a.archive_bytes)
    except DiskFull as e:
        print(f"disk: {e}", file=sys.stderr)
        return EXIT_DISK
    except BundleError as e:
        print(f"invalid bundle: {e}", file=sys.stderr)
        if isinstance(e, TooBig):
            return EXIT_TOO_BIG
        return EXIT_INCOMPLETE if isinstance(e, Incomplete) else EXIT_INVALID
    except OSError as e:  # reading the input failed (not the archive's content)
        print(f"read: {e}", file=sys.stderr)
        return EXIT_INCOMPLETE
    if a.sha256 and info.sha256 != a.sha256:
        print(f"sha256 {info.sha256} is not the committed {a.sha256}", file=sys.stderr)
        return EXIT_SHA256
    print(json.dumps({"sha256": info.sha256, "size": info.size, "members": info.members,
                      "name": info.manifest.name, "unpacked": info.unpacked}))  # fmt: skip
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(_main(sys.argv[1:]))
