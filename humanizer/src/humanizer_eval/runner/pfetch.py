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

The first request is retried like ``curl --retry`` (a timeout, no answer, 408/425/429/5xx); any other HTTP
error is final. A signed link that expires (an ``Expires`` or ``X-Amz-Expires`` query, the private-repo
case) cannot be renewed by asking it again, and the CDN checks it only when a request starts: shortly
before it expires the rest is read over one connection opened while it is still valid, as curl would.

Only https (redirects included); plain http only with HUMEVAL_PFETCH_ALLOW_HTTP=1 (tests).
"""

from __future__ import annotations

import argparse
import calendar
import os
import sys
import threading
import time
from urllib.parse import parse_qs, urlsplit

EXIT_HTTP, EXIT_PARTIAL, EXIT_WRITE, EXIT_CONNECT, EXIT_TOO_BIG, EXIT_FALLBACK = 22, 18, 23, 7, 63, 90
#: statuses of the first request that are tried again (curl --retry's set, plus 425)
RETRY_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})
RESOLVE_ATTEMPTS = 4  # the first try and 3 more, as curl --retry 3
#: a signed link switches to one connection this long before it expires
EXPIRY_MARGIN_S = 600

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


def _expires_at(url: str) -> float | None:
    """When a signed link stops being accepted (epoch seconds), or None for a url without an expiry."""
    q = parse_qs(urlsplit(url).query)
    if (q.get("Expires") or [""])[0].isdigit():
        return float(q["Expires"][0])
    date, ttl = (q.get("X-Amz-Date") or [""])[0], (q.get("X-Amz-Expires") or [""])[0]
    if ttl.isdigit():
        try:
            return float(calendar.timegm(time.strptime(date, "%Y%m%dT%H%M%SZ")) + int(ttl))
        except ValueError:
            return None
    return None


def _retry_after(e) -> float:
    v = (e.headers.get("Retry-After") or "").strip() if e.headers is not None else ""
    return min(60.0, float(v)) if v.isdigit() else 0.0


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
        # a link that cannot be renewed: ranges stop this long before it expires, one stream reads the rest
        exp = _expires_at(url)
        self.switch_at = None if exp is None else exp - EXPIRY_MARGIN_S
        self.lock = threading.Lock()
        self.retried = 0
        self.streamed = 0

    def resolve(self) -> tuple[int, str, int | None, object]:
        """First request (a 1-byte range): the status, the final (CDN) url, the size if ranges work."""
        for attempt in range(RESOLVE_ATTEMPTS):
            last = attempt == RESOLVE_ATTEMPTS - 1
            try:
                resp = _open(self.url, 0, 0)
                break
            except urllib.error.HTTPError as e:
                if e.code not in RETRY_STATUSES or last:
                    raise Fatal(EXIT_HTTP, str(e.code)) from None
                wait = max(_retry_after(e), 2 ** (attempt + 1))
                print(f"pfetch: first request got {e.code}, again in {wait:.0f}s", file=sys.stderr)
            except Exception as e:
                if last:
                    raise Fatal(EXIT_CONNECT, "000") from None
                wait = 2 ** (attempt + 1)
                print(f"pfetch: first request failed: {type(e).__name__}, again in {wait}s", file=sys.stderr)
            with self.lock:
                self.retried += 1
            time.sleep(wait)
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

        def late() -> bool:  # a signed link close to its expiry: no new ranges
            return self.switch_at is not None and time.time() >= self.switch_at

        def worker():
            while True:
                with cond:
                    while (state["error"] is None and state["next_job"] < n and not late()
                           and state["next_job"] >= state["next_write"] + window):  # fmt: skip
                        cond.wait(1)
                    if state["error"] is not None or state["next_job"] >= n or late():
                        cond.notify_all()
                        return
                    i = state["next_job"]
                    state["next_job"] += 1
                start = i * self.chunk
                try:
                    data = self.get_range(start, min(size, start + self.chunk) - 1)
                except BaseException as e:  # anything else too: the writer must never wait for a dead worker
                    with cond:
                        state["error"] = state["error"] or (
                            e if isinstance(e, Fatal) else Fatal(EXIT_PARTIAL)
                        )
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
                while (state["error"] is None and state["next_write"] not in done and state["next_write"] < n
                       and not (late() and state["next_write"] >= state["next_job"])):  # fmt: skip
                    cond.wait(1)
                if state["next_write"] >= n:
                    break
                if state["next_write"] not in done:
                    if state["error"] is not None:  # the next chunk will never come
                        raise state["error"]
                    break  # every range started is written: one stream reads the rest

                data = done.pop(state["next_write"])
            _write(out, data)
            with cond:
                state["next_write"] += 1
                cond.notify_all()
        if state["next_write"] < n:
            self.stream_rest(state["next_write"] * self.chunk, size, out)

    def stream_rest(self, offset: int, size: int, out) -> None:
        """The rest of the file over one connection (a signed link about to expire): a request that starts
        while the link is valid may run past its expiry. A break before then resumes from the next byte."""
        print(f"pfetch: one stream from byte {offset} (signed link expires soon)", file=sys.stderr)
        for attempt in range(self.retries):
            try:
                with _open(self.final_url, offset, size - 1, timeout=120) as resp:
                    if resp.status != 206:
                        raise OSError(f"status {resp.status} for a range")
                    while offset < size:
                        buf = resp.read(min(1 << 20, size - offset))
                        if not buf:
                            raise OSError(f"stream ended at {offset}/{size}")
                        _write(out, buf)
                        offset += len(buf)
                return
            except Fatal:
                raise
            except Exception as e:  # resumed below while the link is still accepted
                print(f"pfetch: stream at {offset} failed: {type(e).__name__}", file=sys.stderr)
            with self.lock:
                self.retried += 1
            exp = self.switch_at + EXPIRY_MARGIN_S if self.switch_at is not None else None
            if exp is not None and time.time() >= exp:
                break
            time.sleep(min(30, 2**attempt))
        raise Fatal(EXIT_PARTIAL)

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
