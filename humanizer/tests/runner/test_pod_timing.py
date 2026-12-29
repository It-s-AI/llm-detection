"""The pod's download (parallel ranges, in order) and the job's two deadlines (our setup; the miner's window)."""

from __future__ import annotations

import contextlib
import hashlib
import http.server
import io
import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from humanizer_eval.runner import evaluate, pfetch

PFETCH = Path(pfetch.__file__)


class _Handler(http.server.BaseHTTPRequestHandler):
    data: bytes = b""
    ranges = True
    fail_left: dict = {}  # noqa: RUF012
    status = 200
    first_fail: list = []  # noqa: RUF012  # statuses for the first requests, in order (0: no answer)
    expire_at: float | None = None  # requests that start later get 403 (a signed link)
    requests: list = []  # noqa: RUF012

    def log_message(self, *a):
        pass

    def do_GET(self):
        self.requests.append(self.headers.get("Range"))
        if self.first_fail:
            st = self.first_fail.pop(0)
            if st == 0:
                self.close_connection = True
                return
            self.send_error(st)
            return
        if self.status != 200:
            self.send_error(self.status)
            return
        if self.expire_at is not None and time.time() > self.expire_at:
            self.send_error(403)
            return
        rng = self.headers.get("Range")
        if rng and self.ranges:
            a, b = rng.split("=", 1)[1].split("-")
            a = int(a)
            b = min(int(b) if b else len(self.data) - 1, len(self.data) - 1)
            if a > 0 and self.fail_left.get(a, 0) > 0:  # a range that fails a few times
                self.fail_left[a] -= 1
                self.send_error(500)
                return
            time.sleep(random.random() * 0.02)  # ranges finish out of order
            body = self.data[a : b + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/{len(self.data)}")
        else:
            body = self.data
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        with contextlib.suppress(BrokenPipeError):
            self.wfile.write(body)


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("HUMEVAL_PFETCH_ALLOW_HTTP", "1")

    def start(
        data: bytes, ranges=True, fail=None, status=200, first_fail=(), expire_at=None, path="bundle.tar"
    ):
        h = type("H", (_Handler,), {"data": data, "ranges": ranges, "fail_left": dict(fail or {}),
                                     "status": status, "first_fail": list(first_fail), "expire_at": expire_at,
                                     "requests": []})  # fmt: skip
        handlers.append(h)
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return f"http://127.0.0.1:{srv.server_address[1]}/{path}"

    servers: list = []
    handlers: list = []
    start.handlers = handlers
    yield start
    for s in servers:
        s.shutdown()


def _run(tmp_path, url, *extra, max_bytes=1 << 30):
    out, code = tmp_path / "out.bin", tmp_path / "code"
    rc = pfetch.main([url, "--max-bytes", str(max_bytes), "--code-file", str(code), "-o", str(out),
                      "--chunk-mb", "1", *extra])  # fmt: skip
    return rc, out, code.read_text()


def test_ranges_arrive_out_of_order_and_are_written_in_order(server, tmp_path):
    data = os.urandom(5 * 2**20 + 12345)
    rc, out, code = _run(tmp_path, server(data), "--connections", "6")
    assert rc == 0 and code == "206"
    assert hashlib.sha256(out.read_bytes()).digest() == hashlib.sha256(data).digest()


def test_a_server_without_ranges_is_read_in_one_stream(server, tmp_path):
    data = os.urandom(3 * 2**20)
    rc, out, code = _run(tmp_path, server(data, ranges=False))
    assert rc == 0 and code == "200" and out.read_bytes() == data


def test_too_big_is_63_before_any_byte(server, tmp_path):
    rc, out, code = _run(tmp_path, server(os.urandom(2 * 2**20)), max_bytes=2**20)
    assert rc == 63 and code == "206" and out.read_bytes() == b""
    rc, out, code = _run(tmp_path, server(os.urandom(2 * 2**20), ranges=False), max_bytes=2**20)
    assert rc == 63 and code == "200"


@pytest.mark.parametrize("status", [404, 403, 503])
def test_an_http_error_reports_its_code(server, tmp_path, monkeypatch, status):
    monkeypatch.setattr(pfetch.time, "sleep", lambda s: None)
    rc, _, code = _run(tmp_path, server(b"x", status=status))
    assert rc == 22 and code == str(status)
    # a miner's 403/404 is final at once; a server error is asked again, as curl --retry 3 did
    assert len(server.handlers[-1].requests) == (pfetch.RESOLVE_ATTEMPTS if status == 503 else 1)


@pytest.mark.parametrize("first", [[503], [429, 502], [0, 504, 0]])
def test_a_passing_error_on_the_first_request_is_retried(server, tmp_path, monkeypatch, first):
    slept: list = []
    monkeypatch.setattr(pfetch.time, "sleep", slept.append)
    data = os.urandom(3 * 2**20)
    rc, out, code = _run(tmp_path, server(data, first_fail=first), "--connections", "2")
    assert rc == 0 and code == "206" and out.read_bytes() == data
    assert slept[: len(first)] == [2, 4, 8][: len(first)]


def test_the_signed_link_expiry_is_read_from_the_url():
    assert pfetch._expires_at("https://cdn/x?Expires=1767000000&Signature=s") == 1767000000
    assert pfetch._expires_at("https://s3/x?X-Amz-Date=20261229T120000Z&X-Amz-Expires=3600") == 1798549200
    assert pfetch._expires_at("https://huggingface.co/u/r/resolve/abc/bundle.tar") is None


def test_a_signed_link_near_its_expiry_reads_the_rest_over_one_connection(server, tmp_path, monkeypatch):
    # the link expires 1.5 s after the start; ranges stop 1 s before that, one stream opened in time ends it
    expires = time.time() + 1.5
    monkeypatch.setattr(pfetch, "EXPIRY_MARGIN_S", 1.0)
    data = os.urandom(40 * 2**20)
    url = server(data, expire_at=expires, path=f"bundle.tar?Expires={int(expires) + 1}")
    real_open = pfetch._open

    def slow_open(*a, **k):  # ranges slow enough that the switch comes before the end
        time.sleep(0.1)
        return real_open(*a, **k)

    monkeypatch.setattr(pfetch, "_open", slow_open)
    f = pfetch.Fetcher(url, 1 << 30, 2, 2**20)
    f.switch_at = expires - 1.0
    out = io.BytesIO()
    _, final, total, resp = f.resolve()
    resp.close()
    f.final_url = final
    f.run_ranges(total, out)
    assert out.getvalue() == data
    reqs = server.handlers[-1].requests
    a, b = (int(x) for x in reqs[-1].split("=", 1)[1].split("-"))
    assert b == len(data) - 1 and b - a + 1 > 2**20 and a % 2**20 == 0  # the tail came in one request


def test_no_answer_is_code_000(tmp_path, monkeypatch):
    monkeypatch.setenv("HUMEVAL_PFETCH_ALLOW_HTTP", "1")
    rc, _, code = _run(tmp_path, "http://127.0.0.1:9/bundle.tar")
    assert rc == 7 and code == "000"


def test_a_failing_range_is_retried(server, tmp_path, monkeypatch):
    monkeypatch.setattr(pfetch.time, "sleep", lambda s: None)
    data = os.urandom(4 * 2**20)
    rc, out, _ = _run(tmp_path, server(data, fail={2**20: 2, 3 * 2**20: 3}), "--connections", "3")
    assert rc == 0 and out.read_bytes() == data


def test_a_range_that_keeps_failing_is_a_broken_transfer(server, tmp_path, monkeypatch):
    monkeypatch.setattr(pfetch.time, "sleep", lambda s: None)
    data = os.urandom(4 * 2**20)
    rc, out, code = _run(tmp_path, server(data, fail={2 * 2**20: 99}), "--connections", "2")
    assert rc == 18 and code == "206"
    assert out.read_bytes() == data[: 2 * 2**20]  # what came before the gap, in order, never past it


def test_a_closed_stdout_is_23(server, tmp_path):
    url = server(os.urandom(4 * 2**20))
    r = subprocess.run(["bash", "-c", f'{sys.executable} {PFETCH} {url} --max-bytes {1 << 30} '
                        f'--code-file {tmp_path}/c --chunk-mb 1 | head -c 10 >/dev/null; '
                        'echo ${PIPESTATUS[0]}'], capture_output=True, text=True, timeout=60,
                       env={**os.environ, "HUMEVAL_PFETCH_ALLOW_HTTP": "1"})  # fmt: skip
    assert r.stdout.strip() == "23"


def test_only_https_without_the_test_switch(monkeypatch):
    monkeypatch.delenv("HUMEVAL_PFETCH_ALLOW_HTTP", raising=False)
    assert pfetch._allowed("https://huggingface.co/x") and not pfetch._allowed("http://huggingface.co/x")
    assert not pfetch._allowed("file:///etc/passwd")
    assert pfetch.main(["http://x/b.tar", "--max-bytes", "1", "--code-file", "/dev/null"]) == 90


def _bundle(tmp_path) -> tuple[bytes, str]:
    import io
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, data in (("submission.json", json.dumps({"name": "t", "license": "MIT"}).encode()),
                           ("src/humanize.py", b"def humanize(x): return x\n"),
                           ("weights/w.bin", os.urandom(3 * 2**20))):  # fmt: skip
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    raw = buf.getvalue()
    return raw, hashlib.sha256(raw).hexdigest()


def _fetch_script_run(tmp_path, url: str, sha: str, with_pfetch: bool = True):
    work = tmp_path / "work"
    work.mkdir()
    (work / "inspect_bundle.py").write_bytes(evaluate.BUNDLE_PY.read_bytes())
    if with_pfetch:
        (work / "pfetch.py").write_bytes(PFETCH.read_bytes())
    https = "https://huggingface.co/a/b/resolve/" + "c" * 40 + "/bundle.tar"
    s = evaluate.fetch_script(https, sha).replace(https, url).replace("/work", str(work))
    s = s.replace("--connections 8", "--connections 4 --chunk-mb 1")
    subprocess.run(
        ["bash", "-c", s], timeout=120, check=True, env={**os.environ, "HUMEVAL_PFETCH_ALLOW_HTTP": "1"}
    )
    return work


def test_the_pod_streams_a_parallel_download_into_the_checker(server, tmp_path):
    raw, sha = _bundle(tmp_path)
    work = _fetch_script_run(tmp_path, server(raw), sha)
    assert not (work / "bundle_error.json").exists() and not (work / "infra_error.json").exists()
    assert (work / "sub" / "src" / "humanize.py").read_text().startswith("def humanize")
    assert "pfetch: rc=0" in (work / "fetch.log").read_text()
    assert (work / "STAGES").read_text().startswith("ours_download ")


def test_a_wrong_hash_over_the_parallel_download_is_still_the_miners(server, tmp_path):
    raw, _ = _bundle(tmp_path)
    work = _fetch_script_run(tmp_path, server(raw), "b" * 64)
    assert json.loads((work / "bundle_error.json").read_text())["error"] == "sha256"


def test_a_404_over_the_parallel_download_is_the_miners(server, tmp_path):
    work = _fetch_script_run(tmp_path, server(b"", status=404), "a" * 64)
    assert json.loads((work / "bundle_error.json").read_text())["error"] == "download"


def test_the_stage_marker_never_stops_the_job_under_set_e(tmp_path):
    s = evaluate.STAGE_FN.replace("/work", str(tmp_path / "missing")) + "set -e\nstage x\necho ok\n"
    assert subprocess.run(["bash", "-c", s], capture_output=True, text=True).stdout.strip() == "ok"


def test_stage_timings_and_the_brief(tmp_path):
    d = tmp_path / "diag"
    d.mkdir()
    (d / "STAGES").write_text("ours_download 1000\nours_setup 4000\nours_build 4300\nminer_run 4400\n")
    (d / "fetch.log").write_text("pfetch: rc=0 http=206 bytes=46880389120 seconds=600 MBps=78.1 "
                                 "connections=8 retries=2\n")  # fmt: skip
    t = evaluate.stage_timings(d)
    assert t["ours_download_s"] == 3000 and t["ours_setup_s"] == 300 and t["ours_build_s"] == 100
    assert t["last_stage"] == "miner_run" and t["downloads"][0]["MBps"] == "78.1"
    assert "ours_download 50 min" in evaluate._brief(t) and "78.1 MB/s" in evaluate._brief(t)


class _Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += s


def _job(tmp_path, monkeypatch, stage_at):
    """run_pod_job against a fake pod; ``stage_at(elapsed)`` -> (done or None, stage)."""
    clock = _Clock()
    monkeypatch.setattr(evaluate, "time", SimpleNamespace(time=clock.time, sleep=clock.sleep))
    start = {}

    class Sess:
        def __init__(self, *a):
            pass

        def run(self, script, timeout):
            if script == evaluate.POLL_CMD:
                done, stage = stage_at(clock.t - start["t"])
                return subprocess.CompletedProcess(
                    [], 0, f"D={'' if done is None else done}\nS={stage}\n", ""
                )
            if script.startswith("cat /work/STAGE"):
                return subprocess.CompletedProcess([], 0, stage_at(clock.t - start["t"])[1], "")
            if "nohup bash" in script:
                start["t"] = clock.t
            return subprocess.CompletedProcess([], 0, f"{500 << 30}\n", "")

        def put(self, *a, **k):
            pass

        def get(self, remote, local):
            if remote == "/work/result":
                (local / "result").mkdir(parents=True, exist_ok=True)
                (local / "result" / "outputs.jsonl").write_text('{"id": "a", "text": "x"}\n')
                (local / "result" / "meta.json").write_text("{}")
            # other files: absent on this pod (copied as nothing, no retry delay in the elapsed time)

    class Client:
        def rent(self, *a, **k):
            return SimpleNamespace(pod_id="p1")

        def pods(self):
            return [{"id": "p1", "status": "RUNNING", "ssh_connect_cmd": "ssh root@1.2.3.4 -p 22"}]

        def delete(self, pid):
            return SimpleNamespace(actual_usd=1.0)

    monkeypatch.setattr(evaluate, "PodSession", Sess)
    key = tmp_path / "k"
    key.with_suffix(".pub").write_text("ssh-ed25519 AAAA x")
    r = evaluate.run_pod_job([{"id": "a", "text": "t"}], client=Client(), executor={"id": "e"}, ssh_key=key,
                             workdir=tmp_path / "w", purpose="eval-x", bundle_url="https://h/b.tar",
                             bundle_sha256="a" * 64, time_limit_s=3600)  # fmt: skip
    return r, clock.t - start["t"]


def test_a_slow_setup_never_shortens_the_miners_hour(tmp_path, monkeypatch):
    """90 min of download (over the old 60 min setup budget), then a 58 min run: it finishes and is scored."""

    def stage_at(t):
        if t < 90 * 60:
            return None, "ours_download"
        if t < (90 + 58) * 60:
            return None, "miner_run"
        return 0, "ours_collect"

    r, _ = _job(tmp_path, monkeypatch, stage_at)
    assert r.status == "ok", r.reason


def test_a_setup_that_never_ends_stops_at_the_setup_deadline(tmp_path, monkeypatch):
    r, elapsed = _job(tmp_path, monkeypatch, lambda t: (None, "ours_download"))
    assert r.status == "infra_error" and r.reason.startswith(
        "job did not finish in time (stage ours_download"
    )
    assert evaluate.SETUP_SECONDS <= elapsed < evaluate.SETUP_SECONDS + evaluate.POLL_SECONDS + 1


def test_the_miners_window_starts_with_its_run_and_is_bounded(tmp_path, monkeypatch):
    window = 3600 + evaluate.KILL_GRACE_S + evaluate.OVER_LIMIT_SLACK_S + evaluate.COLLECT_SECONDS
    r, elapsed = _job(tmp_path, monkeypatch, lambda t: (None, "ours_setup" if t < 600 else "miner_run"))
    assert r.reason.startswith("job did not finish in time (stage miner_run")
    assert 600 + window <= elapsed <= 600 + window + 2 * evaluate.POLL_SECONDS
    # a run seen starting only at the very end of the setup budget still gets its whole window, no more
    r, elapsed = _job(
        tmp_path,
        monkeypatch,
        lambda t: (None, "ours_setup" if t < evaluate.SETUP_SECONDS - 1 else "miner_run"),
    )
    assert (
        evaluate.SETUP_SECONDS + window - evaluate.POLL_SECONDS <= elapsed <= evaluate.SETUP_SECONDS + window
    )
    assert elapsed + 15 * 60 < 4 * 3600  # inside the pod's 4 h lifetime with the rent wait


def test_a_worker_dying_of_an_unexpected_error_never_hangs_the_writer(server, tmp_path, monkeypatch):
    calls = {"n": 0}
    real = pfetch.Fetcher.get_range

    def flaky(self, start, end):
        calls["n"] += 1
        if start == 2**20:
            raise RuntimeError("unexpected")
        return real(self, start, end)

    monkeypatch.setattr(pfetch.Fetcher, "get_range", flaky)
    data = os.urandom(3 * 2**20)
    rc, out, _ = _run(tmp_path, server(data), "--connections", "2")
    got = out.read_bytes()
    assert rc == 18 and data.startswith(got) and len(got) <= 2**20  # in order, never past the gap


def test_only_the_summary_line_counts_as_a_download(tmp_path):
    d = tmp_path / "diag"
    d.mkdir()
    (d / "fetch.log").write_text("pfetch: range 0-1 failed: OSError\npfetch: rc=0 http=206 bytes=10 seconds=1 "
                                 "MBps=0.0 connections=8 retries=1\n")  # fmt: skip
    assert len(evaluate.stage_timings(d)["downloads"]) == 1
