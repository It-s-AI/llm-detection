"""The kings of the detector competition: their outputs per period and their bundles (closed source).

* ``KingOutputs``: the current king's answers on a period, encrypted at rest. A challenger is compared with
  them (DD-01, D-11): the king is run once per period, never once per challenger.
* ``PrivateArchive`` (DD-03, DD-04): the crowned bundle, downloaded again from the pinned commit and kept
  **encrypted** under the owner's key, files mode 600 in a 700 directory. It is never mirrored or linked
  publicly (there is no publisher for this archive: ``public`` is False and ``publish_url`` refuses), the
  owner keeps the right to use it (the bundle's licence or ``OWNER-GRANT``), and king re-runs on later
  periods decrypt it to a temporary file.

The encryption is streamed in chunks (bundles reach 50 GB): ``[4-byte big-endian length][secretbox chunk]``
repeated, each chunk with its own random nonce (``period.crypto.encrypt_at_rest``); the sha256 of the
plaintext is checked when the bundle is stored and again when it is opened.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from humanizer_eval.intake.archive import Archive, ArchiveError
from humanizer_eval.period.crypto import decrypt_at_rest, encrypt_at_rest, write_private

CHUNK = 16 << 20
log = logging.getLogger(__name__)


@dataclass
class KingRunOutputs:
    period_id: str
    h_id: str  # the period's texts (DetectorPeriod.h_id)
    submission_id: str
    hotkey: str
    outputs: dict[str, str]
    pod_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


class KingOutputs:
    """``<root>/<period_id>/king_outputs.enc`` (the current king's), and a copy per king
    ``<root>/<period_id>/by_king/<submission_id>.enc``: when a king is dethroned (a ban, a lost registration)
    the previous king's answers are there, the owner's baseline included, without a pod run."""

    def __init__(self, root: Path | str, key: bytes):
        self.root = Path(root)
        self.key = key

    def path(self, period_id: str) -> Path:
        return self.root / period_id / "king_outputs.enc"

    def path_for(self, period_id: str, submission_id: str) -> Path:
        if not submission_id or "/" in submission_id or submission_id.startswith("."):
            raise ValueError("bad submission id")
        return self.root / period_id / "by_king" / f"{submission_id}.enc"

    def save(self, run: KingRunOutputs) -> None:
        blob = encrypt_at_rest(self.key, json.dumps(run.to_dict()).encode())
        for p in (self.path_for(run.period_id, run.submission_id), self.path(run.period_id)):
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(p.name + ".part")
            try:
                write_private(tmp, blob)
                os.replace(tmp, p)  # a kill mid-write leaves the previous file whole
            finally:
                tmp.unlink(missing_ok=True)

    def _load(self, p: Path) -> KingRunOutputs | None:
        if not p.exists():
            return None
        try:
            return KingRunOutputs(**json.loads(decrypt_at_rest(self.key, p.read_bytes())))
        except Exception as e:  # an unreadable file is as good as none: the king is run again
            log.error("king outputs %s unreadable (%s): treated as missing", p, type(e).__name__)
            return None

    def load_for(self, period_id: str, submission_id: str) -> KingRunOutputs | None:
        """The answers ``submission_id`` gave on the period while it was king, if stored."""
        return self._load(self.path_for(period_id, submission_id))

    def load(self, period_id: str) -> KingRunOutputs | None:
        return self._load(self.path(period_id))


def encrypt_file(key: bytes, src: Path, dest: Path) -> str:
    """``src`` -> ``dest`` encrypted in chunks; returns the plaintext's sha256."""
    h = hashlib.sha256()
    tmp = dest.with_suffix(dest.suffix + ".part")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with open(src, "rb") as f, os.fdopen(fd, "wb") as out:
            while chunk := f.read(CHUNK):
                h.update(chunk)
                blob = encrypt_at_rest(key, chunk)
                out.write(struct.pack(">I", len(blob)))
                out.write(blob)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return h.hexdigest()


def decrypt_file(key: bytes, src: Path, dest: Path) -> str:
    h = hashlib.sha256()
    fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with open(src, "rb") as f, os.fdopen(fd, "wb") as out:
        while head := f.read(4):
            (n,) = struct.unpack(">I", head)
            chunk = decrypt_at_rest(key, f.read(n))
            h.update(chunk)
            out.write(chunk)
    return h.hexdigest()


class PrivateArchive(Archive):
    """The crowned bundles, encrypted at rest; the same interface as ``intake.archive.Archive`` (``has``,
    ``store``, ``ids``, ``remove``), so the worker's crown rule (a crown counts once the bundle is here)
    is the humanizer's."""

    public = False

    def __init__(self, root: Path | str, key: bytes, **kw: Any):
        super().__init__(root, **kw)
        self.key = key

    def path(self, sid: str) -> Path:
        return self.root / sid / "bundle.tar.enc"

    def ids(self) -> list[str]:
        return sorted(p.parent.name for p in self.root.glob("*/bundle.tar.enc")) if self.root.exists() else []

    def remove_plaintext(self) -> list[str]:
        """Plaintext bundles (and partial downloads) left in the archive by a killed process: removed."""
        gone: list[str] = []
        if not self.root.exists():
            return gone
        for p in [*self.root.glob("*/bundle.tar"), *self.root.glob("*/bundle.part")]:
            p.unlink(missing_ok=True)
            gone.append(p.parent.name)
        return gone

    def has(self, sid: str) -> bool:
        """Archived in full: the encrypted bundle and its sha256 (written before the bundle lands)."""
        return self.path(sid).exists() and (self.path(sid).parent / "sha256").exists()

    def store(self, sid: str, url: str, sha256: str, max_bytes: int) -> Path:
        dest = self.path(sid)
        stray = self.root / sid / "bundle.tar"  # a plaintext left by a kill mid-store
        if self.has(sid):
            stray.unlink(missing_ok=True)
            return dest
        dest.unlink(missing_ok=True)  # an encrypted copy without its sha256: stored again
        self.root.mkdir(parents=True, exist_ok=True)
        os.chmod(self.root, 0o700)
        # the humanizer's download (https only, size cap, sha256 checked) to <root>/<sid>/bundle.tar
        plain = Archive(self.root, http=self.http).store(sid, url, sha256, max_bytes)
        sha_file = dest.parent / "sha256"
        try:
            os.chmod(plain.parent, 0o700)
            sha_file.write_text(sha256)  # before the bundle: has() never sees a bundle without it
            if encrypt_file(self.key, plain, dest) != sha256:
                dest.unlink(missing_ok=True)
                sha_file.unlink(missing_ok=True)
                raise ArchiveError("bundle changed while it was encrypted")
        finally:
            plain.unlink(missing_ok=True)  # the plaintext never stays on disk
        return dest

    def open_to(self, sid: str, dest: Path) -> Path:
        """Decrypt the king's bundle to ``dest`` (a temporary file of the caller) and check its sha256."""
        sha = (self.path(sid).parent / "sha256").read_text().strip()
        if decrypt_file(self.key, self.path(sid), dest) != sha:
            dest.unlink(missing_ok=True)
            raise ArchiveError(f"archived bundle of {sid} does not match its sha256")
        return dest

    def publish_url(self, sid: str) -> str:
        raise PermissionError("detector kings are closed source (DD-03): their bundles are never published")
