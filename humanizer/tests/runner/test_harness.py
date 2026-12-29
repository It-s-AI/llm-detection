import json
import subprocess
import sys
from pathlib import Path

import pytest

from humanizer_eval.runner.evaluate import inner_docker_cmd, pod_script

ROOT = Path(__file__).parents[2]


def run_harness(tmp_path, src_code, items, manifest=None):
    sub, inp, out = tmp_path / "sub", tmp_path / "in", tmp_path / "out"
    (sub / "src").mkdir(parents=True)
    inp.mkdir()
    (sub / "submission.json").write_text(json.dumps(manifest or {"name": "t", "batch_size": 2}))
    (sub / "src" / "humanize.py").write_text(src_code)
    (inp / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    env = {
        "HUMEVAL_SUB": str(sub),
        "HUMEVAL_IN": str(inp),
        "HUMEVAL_OUT": str(out),
        "HUMEVAL_TIME_LIMIT": "20",
        "PATH": "/usr/bin:/bin",
    }
    subprocess.run([sys.executable, str(ROOT / "harness" / "run.py")], env=env, check=True, timeout=60)
    outs = [json.loads(line) for line in (out / "outputs.jsonl").read_text().splitlines()]
    return outs, json.loads((out / "meta.json").read_text())


ITEMS = [{"id": f"i{k}", "text": f"text {k}", "lang": "en", "genre": "essay"} for k in range(5)]


def test_identity_humanizer_roundtrip(tmp_path):
    outs, meta = run_harness(
        tmp_path, "def humanize(items):\n    return [i['text'].upper() for i in items]\n", ITEMS
    )
    assert [o["text"] for o in outs] == [f"TEXT {k}" for k in range(5)]
    assert meta["errors"] == [] and meta["n_outputs"] == 5


def test_crashing_entrypoint_is_recorded_and_outputs_empty(tmp_path):
    outs, meta = run_harness(tmp_path, "def humanize(items):\n    raise RuntimeError('boom')\n", ITEMS)
    assert all(o["text"] == "" for o in outs) and "boom" in meta["errors"][0]


def test_wrong_return_shape_is_an_error(tmp_path):
    outs, meta = run_harness(tmp_path, "def humanize(items):\n    return ['x']\n", ITEMS)
    assert meta["errors"] and all(o["text"] == "" for o in outs)


def test_time_limit_enforced(tmp_path):
    code = "import time\ndef humanize(items):\n    time.sleep(100)\n    return [i['text'] for i in items]\n"
    _outs, meta = run_harness(tmp_path, code, ITEMS[:1])
    assert "TimeoutError" in meta["errors"][0]


def test_inner_container_is_hardened():
    cmd = inner_docker_cmd(seed=7, time_limit_s=60)
    joined = " ".join(cmd)
    for flag in [
        "--network none",
        "--cap-drop ALL",
        "--security-opt no-new-privileges",
        "--read-only",
        "--user 65534:65534",
        "--pids-limit",
        "/work/sub:/sub:ro",
        "/work/in:/in:ro",
    ]:
        assert flag in joined, flag
    assert "--privileged" not in joined and "docker.sock" not in joined and "--network host" not in joined
    assert "HUMEVAL_SEED=7" in joined


def test_pod_script_runs_inner_container_with_timeout():
    s = pod_script(seed=1, time_limit_s=60)
    assert "timeout -k 15 180 docker run --name humeval-job --log-driver none --network none" in s
    assert "--entrypoint nvidia-smi" in s and "infra gpu" in s  # our GPU is checked before miner code


FAKE_DOCKER = """#!/bin/bash
# a bundle that switched its alarm off and ignores SIGTERM: only a kill by name stops it
case "$1" in
  run) case "$*" in *--entrypoint*) exit 0 ;; esac  # our probe container
       trap '' TERM; echo $$ > "$STATE/pid"; while true; do sleep 0.2; done ;;
  kill) kill -9 "$(cat "$STATE/pid")"; echo killed > "$STATE/killed" ;;
  version) echo 27.0 ;;
  inspect) echo 2026-12-01T20:00:00.1Z ;;
  *) exit 0 ;;
esac
"""


def test_a_bundle_that_ignores_the_time_limit_is_killed_from_outside(tmp_path):
    import os
    import tarfile

    work, bin_, state = tmp_path / "work", tmp_path / "bin", tmp_path / "state"
    for d in (work / "in", work / "harness", bin_, state):
        d.mkdir(parents=True)
    with tarfile.open(work / "bundle.tar", "w"):
        pass
    (bin_ / "docker").write_text(FAKE_DOCKER)
    (bin_ / "docker").chmod(0o755)
    s = pod_script(seed=1, time_limit_s=1, gpus=False, grace_s=1).replace("/work", str(work))
    s = s.replace("chown 65534:65534", "true")
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "STATE": str(state)}
    r = subprocess.run(["bash", "-c", s], env=env, timeout=60, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    info = json.loads((work / "pod.json").read_text())
    assert info["killed_at_limit"] is True and info["seconds"] < 30 and info["started"] is True
    assert (state / "killed").exists()


def test_a_container_docker_never_started_is_ours(tmp_path):
    """2026-12-01: docker could not mount /work into the container (exit 127) and the miner was charged for
    "container ended without results"; a container that never started is now reported as ours."""
    import os
    import tarfile

    work, bin_ = tmp_path / "work", tmp_path / "bin"
    for d in (work / "in", work / "harness", bin_):
        d.mkdir(parents=True)
    with tarfile.open(work / "bundle.tar", "w"):
        pass
    (bin_ / "docker").write_text("""#!/bin/bash
case "$1" in
  run) case "$*" in *--entrypoint*) exit 0 ;; esac
       echo 'docker: Error response from daemon: failed to create task for container' >&2; exit 127 ;;
  inspect) echo 0001-01-01T00:00:00Z ;;
  *) exit 0 ;;
esac
""")
    (bin_ / "docker").chmod(0o755)
    s = pod_script(seed=1, time_limit_s=5, gpus=False, grace_s=1).replace("/work", str(work))
    s = s.replace("chown 65534:65534", "true")
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}"}
    r = subprocess.run(["bash", "-c", s], env=env, timeout=60, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    info = json.loads((work / "pod.json").read_text())
    assert info["exit"] == 127 and info["started"] is False


@pytest.mark.parametrize(("http", "who"), [("404", "bundle_error"), ("403", "bundle_error"),
                                           ("503", "infra_error"), ("000", "infra_error")])  # fmt: skip
def test_a_failed_download_is_the_miners_only_for_a_4xx(tmp_path, http, who):
    """No answer, DNS trouble or a 5xx from Hugging Face is not the miner's fault: it must not be billed
    as a failed bundle (it used up the registration)."""
    import os

    from humanizer_eval.runner.evaluate import fetch_script

    work, bin_ = tmp_path / "work", tmp_path / "bin"
    work.mkdir()
    bin_.mkdir()
    (bin_ / "curl").write_text(f"#!/bin/bash\nprintf {http}\nexit 22\n")
    (bin_ / "curl").chmod(0o755)
    s = fetch_script("https://huggingface.co/a/b/resolve/" + "c" * 40 + "/bundle.tar", "a" * 64)
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}"}
    subprocess.run(["bash", "-c", s.replace("/work", str(work))], env=env, timeout=30, check=True)
    assert (work / f"{who}.json").exists()
    assert not (work / ("infra_error.json" if who == "bundle_error" else "bundle_error.json")).exists()


def _fetch(tmp_path, curl_body: str, sha: str = "a" * 64):
    """Run fetch_script with a fake curl (``curl_body``: bash, its output goes to "$OUT") and the real
    pod-side checker; returns the work dir."""
    import os

    from humanizer_eval.runner.evaluate import BUNDLE_PY, fetch_script

    work, bin_ = tmp_path / "work", tmp_path / "bin"
    work.mkdir()
    bin_.mkdir()
    (work / "inspect_bundle.py").write_bytes(BUNDLE_PY.read_bytes())
    (bin_ / "curl").write_text(
        '#!/bin/bash\nwhile [ $# -gt 0 ]; do [ "$1" = -o ] && OUT=$2; shift; done\n' + curl_body + "\n"
    )
    (bin_ / "curl").chmod(0o755)
    s = fetch_script("https://huggingface.co/a/b/resolve/" + "c" * 40 + "/bundle.tar", sha)
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}"}
    subprocess.run(["bash", "-c", s.replace("/work", str(work))], env=env, timeout=60, check=True)
    return work


def _bundle(tmp_path, extra: bytes = b"") -> tuple[Path, str]:
    import hashlib
    import io
    import tarfile

    p = tmp_path / "b.tar"
    with tarfile.open(p, "w") as tf:
        for name, data in (("submission.json", json.dumps({"name": "t", "license": "MIT"}).encode()),
                           ("src/humanize.py", b"def humanize(x): return x\n"),
                           ("weights/w.bin", b"w" * 300_000 + extra)):  # fmt: skip
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


def test_a_downloaded_bundle_is_checked_and_unpacked_in_one_pass(tmp_path):
    b, sha = _bundle(tmp_path)
    work = _fetch(tmp_path, f'cat {b} > "$OUT"; printf 200', sha)
    assert not (work / "bundle_error.json").exists() and not (work / "infra_error.json").exists()
    assert (work / "sub" / "src" / "humanize.py").read_text().startswith("def humanize")
    assert json.loads((work / "bundle_info.json").read_text())["sha256"] == sha
    assert not (work / "bundle.tar").exists()  # the archive itself is never stored


def test_a_wrong_sha256_is_the_miners_and_nothing_unpacked_stays(tmp_path):
    b, _ = _bundle(tmp_path)
    work = _fetch(tmp_path, f'cat {b} > "$OUT"; printf 200', "b" * 64)
    assert json.loads((work / "bundle_error.json").read_text())["error"] == "sha256"
    assert not (work / "sub").exists()


@pytest.mark.parametrize("cut", [512 * 3, 100_000])  # at a member's boundary, inside a member
def test_a_download_cut_off_midway_is_ours_not_a_bad_hash(tmp_path, cut):
    """curl 18/56 after part of the archive: the checker sees a short archive (or one that ends cleanly at
    a member, with a wrong sha256); either way the download failed, not the miner's bundle."""
    b, sha = _bundle(tmp_path)
    work = _fetch(tmp_path, f'head -c {cut} {b} > "$OUT"; printf 200; exit 18', sha)
    err = json.loads((work / "infra_error.json").read_text())
    assert err["error"] == "download" and err["http"] == "200/curl18"
    assert not (work / "bundle_error.json").exists() and not (work / "sub").exists()


def test_an_invalid_archive_is_the_miners_even_when_the_checker_stops_the_download(tmp_path):
    """The checker rejects a bad member at once and exits: curl then fails to write (23), which must not
    turn the miner's invalid bundle into our disk or download failure."""
    import io
    import tarfile

    p = tmp_path / "bad.tar"
    with tarfile.open(p, "w") as tf:
        ti = tarfile.TarInfo("../evil.py")
        ti.size = 1
        tf.addfile(ti, io.BytesIO(b"x"))
        big = tarfile.TarInfo("weights/w.bin")
        big.size = 2_000_000
        tf.addfile(big, io.BytesIO(b"w" * 2_000_000))
    work = _fetch(tmp_path, f'cat {p} > "$OUT"; r=$?; printf 200; [ $r -eq 0 ] || exit 23', "a" * 64)
    assert json.loads((work / "bundle_error.json").read_text())["error"] == "invalid"
    assert not (tmp_path / "work" / "evil.py").exists() and not (work / "sub").exists()


def test_a_download_that_fills_our_disk_is_ours_and_leaves_room_for_the_report(tmp_path):
    """No space left while unpacking is our failure, reported at once: what was unpacked is removed first,
    else the error report itself cannot be written and the run waits for its deadline."""
    b, sha = _bundle(tmp_path)
    work = _fetch(tmp_path, f'cat {b} > "$OUT"; printf 200', sha)
    (work / "inspect_bundle.py").write_text("import sys; sys.stdin.buffer.read(1); raise SystemExit(3)\n")
    for f in ("bundle_info.json",):
        (work / f).unlink()
    import os

    from humanizer_eval.runner.evaluate import fetch_script

    s = fetch_script("https://huggingface.co/a/b/resolve/" + "c" * 40 + "/bundle.tar", sha)
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"}
    subprocess.run(["bash", "-c", s.replace("/work", str(work))], env=env, timeout=60, check=True)
    err = json.loads((work / "infra_error.json").read_text())
    assert err["error"] == "disk" and not (work / "sub").exists()
    assert not (work / "bundle_error.json").exists()


def test_a_copied_bundle_is_unpacked_the_same_way(tmp_path):
    from humanizer_eval.runner.evaluate import BUNDLE_PY, local_unpack_script

    b, sha = _bundle(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    (work / "inspect_bundle.py").write_bytes(BUNDLE_PY.read_bytes())
    (work / "bundle.tar").write_bytes(b.read_bytes())
    subprocess.run(
        ["bash", "-c", local_unpack_script(sha).replace("/work", str(work))], timeout=60, check=True
    )
    assert (work / "sub" / "weights" / "w.bin").stat().st_size == 300_000
    assert not (work / "bundle.tar").exists() and not (work / "bundle_error.json").exists()


def test_workdir_goes_to_the_larger_filesystem():
    """Lium pods: a ~26 GB root overlay and a ~100 GB volume at /root; /work is put on the larger one."""
    from humanizer_eval.runner.evaluate import WORKDIR_SETUP

    assert (
        "mount -o loop /root/humeval-work.img /work" in WORKDIR_SETUP and "mount --bind" not in WORKDIR_SETUP
    )
    r = subprocess.run(["bash", "-n", "-c", WORKDIR_SETUP], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_a_pod_without_room_for_the_bundle_is_deleted_before_the_download(tmp_path, monkeypatch):
    """A pod whose disk cannot hold the bundle (Lium root disks vary 26-70 GB) is dropped after the setup:
    no download, no hour of pod time, deleted at once; the runner rents the next executor."""
    import subprocess
    from types import SimpleNamespace

    from humanizer_eval.runner import evaluate

    assert evaluate.disk_needed(None) is None and evaluate.disk_needed(0) is None
    assert evaluate.disk_needed(10 << 30) == (36 << 30)  # a download: the unpacked copy only
    assert evaluate.disk_needed(10 << 30, stored=True) == (46 << 30)
    ran, deleted = [], []

    class Sess:
        def __init__(self, *a):
            pass

        def run(self, script, timeout):
            ran.append(script)
            if script == evaluate.POLL_CMD:
                return subprocess.CompletedProcess([], 0, "D=0\nS=ours_collect\n", "")
            return subprocess.CompletedProcess([], 0, f"{30 << 30}\n", "")

        def put(self, *a, **k):
            ran.append("put")

    class Client:
        def rent(self, *a, **k):
            return SimpleNamespace(pod_id="p1")

        def pods(self):
            return [{"id": "p1", "status": "RUNNING", "ssh_connect_cmd": "ssh root@1.2.3.4 -p 22"}]

        def delete(self, pid):
            deleted.append(pid)
            return SimpleNamespace(actual_usd=0.05)

    monkeypatch.setattr(evaluate, "PodSession", Sess)
    monkeypatch.setattr(evaluate.time, "sleep", lambda s: None)
    key = tmp_path / "k"
    key.with_suffix(".pub").write_text("ssh-ed25519 AAAA x")
    r = evaluate.run_pod_job([], client=Client(), executor={"id": "e"}, ssh_key=key, workdir=tmp_path / "w",
                             purpose="eval-x", bundle_url="https://h/b.tar", bundle_sha256="a" * 64,
                             need_bytes=evaluate.disk_needed(10 << 30))  # fmt: skip
    assert r.status == "infra_error" and r.reason.startswith(evaluate.DISK_SMALL), r.reason
    assert "30 GB free, 36 GB needed" in r.reason
    assert ran == [evaluate.WORKDIR_SETUP] and deleted == ["p1"]
    ran.clear()
    r = evaluate.run_pod_job([], client=Client(), executor={"id": "e"}, ssh_key=key, workdir=tmp_path / "w",
                             purpose="eval-x", bundle_url="https://h/b.tar", bundle_sha256="a" * 64,
                             need_bytes=evaluate.disk_needed(1 << 30), poll_seconds=0, time_limit_s=0)  # fmt: skip
    assert "put" in ran  # room enough: the job goes on


def test_the_workdir_image_has_inodes_for_every_member_a_bundle_may_have():
    from humanizer_eval.runner.bundle import MAX_MEMBERS
    from humanizer_eval.runner.evaluate import WORKDIR_MIN_INODES, WORKDIR_SETUP

    assert WORKDIR_MIN_INODES >= 2 * MAX_MEMBERS
    assert "-N $n" in WORKDIR_SETUP and " -i " not in WORKDIR_SETUP
    calc = WORKDIR_SETUP.split("n=$(( ")[1].split("rm -f")[0]
    for size, want in ((30 << 30, WORKDIR_MIN_INODES), (400 << 30, (400 << 30) // 262144)):
        r = subprocess.run(["bash", "-c", f"s={size}; n=$(( {calc} echo $n"], capture_output=True, text=True)
        assert int(r.stdout) == want, r.stderr


def test_a_pod_job_leaves_no_period_texts_or_outputs_in_plaintext(tmp_path, monkeypatch):
    import json as _json
    from types import SimpleNamespace

    from humanizer_eval.runner import evaluate

    class Sess:
        def __init__(self, *a):
            pass

        def run(self, script, timeout):
            if script == evaluate.POLL_CMD:
                return subprocess.CompletedProcess([], 0, "D=0\nS=ours_collect\n", "")
            return subprocess.CompletedProcess([], 0, "", "")

        def put(self, *a, **k):
            pass

        def get(self, remote, local):
            if remote == "/work/result":
                (local / "result").mkdir()
                (local / "result" / "outputs.jsonl").write_text(_json.dumps({"id": "a", "text": "out"}) + "\n")
                (local / "result" / "meta.json").write_text("{}")

    class Client:
        def rent(self, *a, **k):
            return SimpleNamespace(pod_id="p1")

        def pods(self):
            return [{"id": "p1", "status": "RUNNING", "ssh_connect_cmd": "ssh root@1.2.3.4 -p 22"}]

        def delete(self, pid):
            return SimpleNamespace(actual_usd=0.05)

    monkeypatch.setattr(evaluate, "PodSession", Sess)
    monkeypatch.setattr(evaluate.time, "sleep", lambda s: None)
    key = tmp_path / "k"
    key.with_suffix(".pub").write_text("ssh-ed25519 AAAA x")
    w = tmp_path / "w"
    r = evaluate.run_pod_job([{"id": "a", "text": "secret"}], client=Client(), executor={"id": "e"}, ssh_key=key,
                             workdir=w, purpose="eval-x", bundle_url="https://h/b.tar", bundle_sha256="a" * 64,
                             poll_seconds=0)  # fmt: skip
    assert r.status == "ok" and r.outputs == {"a": "out"}
    assert not (w / "in").exists() and not (w / "result").exists()

    left = tmp_path / "periods" / "p1" / "submissions" / "s1" / "run"
    (left / "in").mkdir(parents=True)
    (left / "in" / "items.jsonl").write_text("secret")
    (left / "result").mkdir()
    evaluate.scrub_run_dirs(tmp_path / "periods")
    assert not (left / "in").exists() and not (left / "result").exists()
