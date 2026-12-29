"""Parallel ranged download to stdout, in order (stdlib only: runs on the pod as a script).

The pod streams a bundle into the checker (runner/bundle.py) in one pass. One curl connection to HF got
~10 MB/s on Lium executors in December 2026 (a 47 GB bundle needed ~80 min of a 60 min setup budget), so
the archive is fetched over several connections, in fixed-size ranges, and written to stdout strictly in
order: the checker sees exactly the byte stream curl would have given it.

curl-compatible results, so the pod script reads both the same way:

- the first HTTP status goes to ``--code-file`` (``000`` when no answer came);
- exit 0: done; 22: an HTTP error (the code says whose); 63: larger than ``--max-bytes``;
  18: the transfer broke off after retries; 23: stdout closed (the checker stopped reading);
  7: no answer at all;
- exit 90: this script cannot run here (before any byte was written): the caller falls back to curl.

Only https (redirects included); plain http only with HUMEVAL_PFETCH_ALLOW_HTTP=1 (tests).
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time

EXIT_HTTP, EXIT_PARTIAL, EXIT_WRITE, EXIT_CONNECT, EXIT_TOO_BIG, EXIT_FALLBACK = 22, 18, 23, 7, 63, 90

try:
    import urllib.error
    import urllib.request
except Exception:  # pragma: no cover - a broken python on the pod: curl takes over
    sys.exit(EXIT_FALLBACK)


def _allowed(url: str) -> bool:
    return url.startswith("https://") or (
        os.environ.get("HUMEVAL_PFETCH_ALLOW_HTTP") == "1" and url.startswith("http://")
    )


class _HttpsOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _allowed(newurl):
            raise urllib.error.HTTPError(newurl, 400, "redirect to a non-https url", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_opener = urllib.request.build_opener(_HttpsOnly)


class Fatal(Exception):
    def __init__(self, code: int, http: str = ""):
        super().__init__(code, http)
        self.code, self.http = code, http


def _open(url: str, start: int | None = None, end: int | None = None, timeout: float = 60):
    if not _allowed(url):
        raise urllib.error.URLError("only https")
    req = urllib.request.Request(url, headers={"User-Agent": "humeval-pod/1", "Accept-Encoding": "identity"})  # noqa: S310
    if start is not None:
        req.add_header("Range", f"bytes={start}-{'' if end is None else end}")
    return _opener.open(req, timeout=timeout)


def _total(resp) -> int | None:
    cr = resp.headers.get("Content-Range") or ""  # bytes 0-0/12345
    if "/" in cr and cr.rsplit("/", 1)[1].strip().isdigit():
        return int(cr.rsplit("/", 1)[1])
    return None


class Fetcher:
    def __init__(self, url: str, max_bytes: int, connections: int, chunk: int, retries: int = 6):
        self.url, self.max_bytes, self.connections, self.chunk, self.retries = (
            url, max_bytes, connections, chunk, retries)  # fmt: skip
        self.final_url = url
        self.lock = threading.Lock()
        self.retried = 0
        self.streamed = 0

    def resolve(self) -> tuple[int, str, int | None, object]:
        """First request (a 1-byte range): the status, the final (CDN) url, the size if ranges work."""
        try:
            resp = _open(self.url, 0, 0)
        except urllib.error.HTTPError as e:
            raise Fatal(EXIT_HTTP, str(e.code)) from None
        except Exception:
            raise Fatal(EXIT_CONNECT, "000") from None
        status = resp.status
        return status, resp.geturl(), (_total(resp) if status == 206 else None), resp

    def refresh(self) -> None:
        """A signed CDN url can expire during a long download: ask the origin again."""
        with self.lock:
            try:
                resp = _open(self.url, 0, 0)
                self.final_url = resp.geturl()
                resp.close()
            except Exception as e:  # the old url is tried again
                print(f"pfetch: refresh failed: {type(e).__name__}", file=sys.stderr)

    def get_range(self, start: int, end: int) -> bytes:
        want = end - start + 1
        for attempt in range(self.retries):
            try:
                with _open(self.final_url, start, end) as resp:
                    if resp.status != 206:
                        raise OSError(f"status {resp.status} for a range")
                    data = resp.read()
                if len(data) == want:
                    return data
                raise OSError(f"short range {len(data)}/{want}")
            except urllib.error.HTTPError as e:
                if e.code in (401, 403, 410):
                    self.refresh()
            except Exception as e:  # retried below
                print(f"pfetch: range {start}-{end} failed: {type(e).__name__}", file=sys.stderr)
            with self.lock:
                self.retried += 1
            time.sleep(min(30, 2**attempt))
        raise Fatal(EXIT_PARTIAL)

    def run_ranges(self, size: int, out) -> None:
        n = (size + self.chunk - 1) // self.chunk
        window = max(2, 2 * self.connections)
        done: dict[int, bytes] = {}
        cond = threading.Condition()
        state = {"next_job": 0, "next_write": 0, "error": None}

        def worker():
            while True:
                with cond:
                    while (state["error"] is None and state["next_job"] < n
                           and state["next_job"] >= state["next_write"] + window):  # fmt: skip
                        cond.wait()
                    if state["error"] is not None or state["next_job"] >= n:
                        return
                    i = state["next_job"]
                    state["next_job"] += 1
                start = i * self.chunk
                try:
                    data = self.get_range(start, min(size, start + self.chunk) - 1)
                except Fatal as e:
                    with cond:
                        state["error"] = state["error"] or e
                        cond.notify_all()
                    return
                with cond:
                    done[i] = data
                    cond.notify_all()

        threads = [threading.Thread(target=worker, daemon=True) for _ in range(min(self.connections, n))]
        for t in threads:
            t.start()
        while True:
            with cond:
                while state["error"] is None and state["next_write"] not in done and state["next_write"] < n:
                    cond.wait()
                if state["next_write"] >= n:
                    break
                if state["next_write"] not in done:  # an error and the next chunk will never come
                    raise state["error"]
                data = done.pop(state["next_write"])
            _write(out, data)
            with cond:
                state["next_write"] += 1
                cond.notify_all()

    def run_stream(self, resp, out) -> None:
        """The server ignored the range (200): one connection, the whole body, size-capped."""
        length = resp.headers.get("Content-Length")
        if length and length.isdigit() and int(length) > self.max_bytes:
            raise Fatal(EXIT_TOO_BIG)
        got = 0
        while True:
            try:
                buf = resp.read(1 << 20)
            except Exception:
                raise Fatal(EXIT_PARTIAL) from None
            if not buf:
                break
            got += len(buf)
            if got > self.max_bytes:
                raise Fatal(EXIT_TOO_BIG)
            _write(out, buf)
        self.streamed = got
        if length and length.isdigit() and got != int(length):
            raise Fatal(EXIT_PARTIAL)


def _write(out, data: bytes) -> None:
    try:
        out.write(data)
    except (BrokenPipeError, OSError):
        raise Fatal(EXIT_WRITE) from None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--max-bytes", type=int, required=True)
    ap.add_argument("--code-file", required=True)
    ap.add_argument("--connections", type=int, default=8)
    ap.add_argument("--chunk-mb", type=int, default=32)
    ap.add_argument("-o", "--output", default="-")
    a = ap.parse_args(argv)
    if not _allowed(a.url):
        return EXIT_FALLBACK
    f = Fetcher(a.url, a.max_bytes, max(1, a.connections), max(1, a.chunk_mb) << 20)
    t0 = time.time()
    code, size, rc = "000", 0, 0
    out = sys.stdout.buffer if a.output == "-" else open(a.output, "wb")  # noqa: SIM115
    try:
        status, final, total, resp = f.resolve()
        code = str(status)
        f.final_url = final
        if status == 206 and total is not None:
            resp.close()
            size = total
            if total > a.max_bytes:
                raise Fatal(EXIT_TOO_BIG)
            f.run_ranges(total, out)
        elif status == 200:
            f.run_stream(resp, out)
            size = f.streamed
        elif status == 206:  # a range answer without the total size: nothing written yet, curl does it
            resp.close()
            rc = EXIT_FALLBACK
        else:
            raise Fatal(EXIT_HTTP)
        out.flush()
    except Fatal as e:
        rc = e.code
        if e.http:
            code = e.http
    except BrokenPipeError:
        rc = EXIT_WRITE
    finally:
        with open(a.code_file, "w") as cf:
            cf.write(code)
        secs = max(time.time() - t0, 1e-6)
        print(f"pfetch: rc={rc} http={code} bytes={size} seconds={secs:.0f} "
              f"MBps={size / secs / 1e6:.1f} connections={f.connections} retries={f.retried}",
              file=sys.stderr)  # fmt: skip
        if out is not sys.stdout.buffer:
            out.close()
    return rc


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BrokenPipeError:
        sys.exit(EXIT_WRITE)
