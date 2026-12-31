import io
import json
import tarfile

import pytest

from humanizer_eval.runner.bundle import BundleError, inspect_bundle, pack_bundle

MANIFEST = {"name": "t", "entrypoint": "humanize:humanize", "license": "MIT"}


def make_tar(tmp_path, members, name="b.tar.gz"):
    p = tmp_path / name
    with tarfile.open(p, "w:gz") as tf:
        for m in members:
            tf.addfile(*m) if isinstance(m, tuple) else tf.addfile(m)
    return p


def file_member(name, data: bytes):
    ti = tarfile.TarInfo(name)
    ti.size = len(data)
    return ti, io.BytesIO(data)


def test_good_bundle(tmp_path):
    p = make_tar(
        tmp_path,
        [
            file_member("submission.json", json.dumps(MANIFEST).encode()),
            file_member("src/humanize.py", b"def humanize(x): return x"),
        ],
    )
    info = inspect_bundle(p)
    assert info.manifest.name == "t" and info.members == 2 and len(info.sha256) == 64
    assert info.unpacked == len(json.dumps(MANIFEST).encode()) + len(b"def humanize(x): return x")


@pytest.mark.parametrize("bad", ["../evil.py", "/etc/passwd", "src/../../x", "a\\..\\b"])
def test_rejects_unsafe_paths(tmp_path, bad):
    p = make_tar(
        tmp_path, [file_member("submission.json", json.dumps(MANIFEST).encode()), file_member(bad, b"x")]
    )
    with pytest.raises(BundleError, match="unsafe path"):
        inspect_bundle(p)


@pytest.mark.parametrize("kind", [tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.CHRTYPE, tarfile.FIFOTYPE])
def test_rejects_links_and_devices(tmp_path, kind):
    ti = tarfile.TarInfo("src/link")
    ti.type = kind
    ti.linkname = "/etc/shadow"
    p = make_tar(tmp_path, [file_member("submission.json", json.dumps(MANIFEST).encode()), ti])
    with pytest.raises(BundleError, match="only regular files"):
        inspect_bundle(p)


@pytest.mark.parametrize(
    "manifest,err",
    [
        ({"entrypoint": "x:y", "license": "MIT"}, "name"),
        ({**MANIFEST, "license": "GPL-3.0"}, "license"),
        ({**MANIFEST, "entrypoint": "os.system;rm:x"}, "entrypoint"),
        ({**MANIFEST, "batch_size": 10_000}, "batch_size"),
    ],
)
def test_manifest_validation(tmp_path, manifest, err):
    p = make_tar(tmp_path, [file_member("submission.json", json.dumps(manifest).encode())])
    with pytest.raises(BundleError, match=err):
        inspect_bundle(p)


def test_missing_manifest_and_size_limit(tmp_path):
    p = make_tar(tmp_path, [file_member("src/a.py", b"x")])
    with pytest.raises(BundleError, match="missing"):
        inspect_bundle(p)
    p2 = make_tar(tmp_path, [file_member("submission.json", json.dumps(MANIFEST).encode())], "c.tar.gz")
    with pytest.raises(BundleError, match="bytes"):
        inspect_bundle(p2, max_bytes=10)


def test_pack_bundle_refuses_symlinks(tmp_path):
    d = tmp_path / "sub"
    (d / "src").mkdir(parents=True)
    (d / "submission.json").write_text(json.dumps(MANIFEST))
    (d / "src" / "humanize.py").write_text("x")
    out = pack_bundle(d, tmp_path / "ok.tar.gz")
    assert inspect_bundle(out).manifest.name == "t"
    (d / "src" / "ln").symlink_to("/etc/passwd")
    with pytest.raises(BundleError, match="symlink"):
        pack_bundle(d, tmp_path / "bad.tar.gz")


def _scan_cli(tmp_path, data: bytes, *args):
    import subprocess
    import sys

    from humanizer_eval.runner import bundle

    r = subprocess.run([sys.executable, "-I", bundle.__file__, "-", "--extract", str(tmp_path / "x"), *args],
                       input=data, capture_output=True, timeout=60)  # fmt: skip
    return r.returncode


def test_scan_unpacks_a_gzip_bundle_with_readable_modes(tmp_path):
    import hashlib

    from humanizer_eval.runner.bundle import scan_bundle

    exe = tarfile.TarInfo("src/run.sh")
    exe.size, exe.mode = 2, 0o700
    p = make_tar(tmp_path, [file_member("submission.json", json.dumps(MANIFEST).encode()),
                            (exe, io.BytesIO(b"hi")), file_member("weights/a.bin", b"w" * 5000)])  # fmt: skip
    with p.open("rb") as f:
        info = scan_bundle(f, extract_to=tmp_path / "x")
    assert info.sha256 == hashlib.sha256(p.read_bytes()).hexdigest() and info.size == p.stat().st_size
    assert (tmp_path / "x" / "weights" / "a.bin").read_bytes() == b"w" * 5000
    assert (tmp_path / "x" / "src" / "run.sh").stat().st_mode & 0o777 == 0o755
    assert (tmp_path / "x" / "weights" / "a.bin").stat().st_mode & 0o777 == 0o644


def test_scan_never_writes_an_unsafe_member(tmp_path):
    p = make_tar(tmp_path, [file_member("submission.json", json.dumps(MANIFEST).encode()),
                            file_member("../evil.py", b"x")], "b.tar")  # fmt: skip
    assert _scan_cli(tmp_path, p.read_bytes()) == 1
    assert not (tmp_path / "evil.py").exists()


def test_scan_exit_codes(tmp_path):
    """What the pod script decides by: 1 invalid, 2 sha256, 4 incomplete (ended early: a cut-off download
    looks the same), 5 too big; 0 with the matching sha256."""
    import hashlib
    import os

    p = make_tar(
        tmp_path,
        [
            file_member("submission.json", json.dumps(MANIFEST).encode()),
            file_member("weights/a.bin", os.urandom(100_000)),
        ],
    )  # fmt: skip (incompressible)
    data = p.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    assert _scan_cli(tmp_path, data, "--sha256", sha) == 0
    assert _scan_cli(tmp_path, data, "--sha256", "0" * 64) == 2
    assert _scan_cli(tmp_path, data[:50_000]) == 4  # inside a member
    assert _scan_cli(tmp_path, data[:100]) == 4  # inside the first header
    assert _scan_cli(tmp_path, data, "--max-bytes", "60000") == 5
    assert _scan_cli(tmp_path, b"PK\x03\x04" + b"\0" * 2000) == 1  # a zip
    no_manifest = make_tar(tmp_path, [file_member("src/a.py", b"x")], "c.tar").read_bytes()
    assert _scan_cli(tmp_path, no_manifest) == 4  # only known at the end


def test_inspect_reads_the_file_once_and_agrees_with_scan(tmp_path):
    import hashlib

    p = make_tar(tmp_path, [file_member("submission.json", json.dumps(MANIFEST).encode())])
    assert inspect_bundle(p).sha256 == hashlib.sha256(p.read_bytes()).hexdigest()
    cut = tmp_path / "cut.tar.gz"
    cut.write_bytes(p.read_bytes()[:40])
    with pytest.raises(BundleError):
        inspect_bundle(cut)


def test_a_full_disk_past_twice_the_archive_is_the_bundles(tmp_path, monkeypatch):
    import errno

    from humanizer_eval.runner import bundle as bmod

    p = make_tar(tmp_path, [file_member("submission.json", json.dumps(MANIFEST).encode()),
                            file_member("weights/zeros.bin", b"\x00" * 200_000)])  # fmt: skip
    size = p.stat().st_size
    real = bmod._write_member

    def full(tf, m, root):
        if m.name.startswith("weights/"):
            raise bmod.DiskFull(errno.ENOSPC, "no space")
        return real(tf, m, root)

    monkeypatch.setattr(bmod, "_write_member", full)
    with pytest.raises(bmod.TooBig):  # 200 kB of zeros from a ~1 kB gzip: past the room checked for
        bmod.scan_bundle(p.open("rb"), extract_to=tmp_path / "x1", archive_bytes=size)
    with pytest.raises(bmod.DiskFull):  # the archive's size unknown, or within twice it: ours
        bmod.scan_bundle(p.open("rb"), extract_to=tmp_path / "x2")
    with pytest.raises(bmod.DiskFull):
        bmod.scan_bundle(p.open("rb"), extract_to=tmp_path / "x3", archive_bytes=10**9)
    assert bmod._main([str(p), "--extract", str(tmp_path / "x4"), "--archive-bytes", str(size)]) == bmod.EXIT_TOO_BIG


def test_a_bundle_unpacking_far_past_twice_its_archive_is_too_big_with_room_left(tmp_path, monkeypatch):
    from humanizer_eval.runner import bundle as bmod

    p = make_tar(tmp_path, [file_member("submission.json", json.dumps(MANIFEST).encode()),
                            file_member("weights/zeros.bin", b"\x00" * 200_000)])  # fmt: skip
    size = p.stat().st_size
    monkeypatch.setattr(bmod, "UNPACK_SLACK_BYTES", 10_000)
    with pytest.raises(bmod.TooBig):  # the disk has room: still past what the pod was checked for
        bmod.scan_bundle(p.open("rb"), extract_to=tmp_path / "x1", archive_bytes=size)
    monkeypatch.setattr(bmod, "UNPACK_SLACK_BYTES", 10**6)  # within the slack: unpacked
    assert bmod.scan_bundle(p.open("rb"), extract_to=tmp_path / "x2", archive_bytes=size).unpacked > 2 * size
    assert bmod.scan_bundle(p.open("rb"), archive_bytes=size).members == 2  # a check without unpacking


def test_the_pod_scripts_pass_the_archive_size():
    from humanizer_eval.runner.evaluate import fetch_script, local_unpack_script

    url = "https://huggingface.co/a/b/resolve/" + "c" * 40 + "/bundle.tar"
    assert "--archive-bytes 123" in fetch_script(url, "a" * 64, archive_bytes=123)
    assert "--archive-bytes" not in fetch_script(url, "a" * 64)
    assert "--archive-bytes 9" in local_unpack_script("a" * 64, archive_bytes=9)
