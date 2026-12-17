"""The OpenRouter proxy of the period builder: the pod calls it through an ssh tunnel, never holding a key.

``POST /chat`` with ``{"model", "messages", "max_tokens", "temperature", "top_p", "reasoning"?}`` returns
``{"text"}``. Only the models of the plan are allowed, ``max_tokens`` is capped by the plan, and every call
goes through ``OpenRouter.chat`` (the spend ledger: a reservation before, the actual cost after) under the
``HIDDEN`` routing policy (the generated texts are the period's secret). A run cap (``max_usd``) stops the
run on top of the ledger's own caps. Refusals: 403 (model not in the plan), 402 (budget), 502 (provider).
"""

from __future__ import annotations

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from humanizer_eval.budget import BudgetExceededError
from humanizer_eval.llm.openrouter import HIDDEN, OpenRouter

log = logging.getLogger(__name__)


class Proxy:
    def __init__(self, client: OpenRouter, allowed: dict[str, int], max_usd: float):
        """``allowed``: model id -> the largest ``max_tokens`` a call may ask for."""
        self.client = client
        self.allowed = dict(allowed)
        self.max_usd = float(max_usd)
        self.spent = 0.0
        self.calls = 0
        self.by_model: dict[str, dict[str, float]] = {}
        self._inflight = 0.0  # worst-case cost of the calls under way (the pod sends several at once)
        self._lock = threading.Lock()

    def _estimate(self, model: str, messages: list[dict[str, Any]], max_tokens: int) -> float:
        pricing = getattr(self.client, "pricing", None)
        if pricing is None:
            return 0.0
        try:
            return float(pricing.estimate(model, sum(len(m["content"]) for m in messages), max_tokens))
        except Exception:  # unknown price: the client refuses the call itself
            return 0.0

    def handle(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        model = body.get("model")
        if model not in self.allowed:
            return 403, {"error": f"model {model!r} is not in the plan"}
        messages = body.get("messages")
        if not isinstance(messages, list) or not all(
            isinstance(m, dict) and isinstance(m.get("content"), str) for m in messages
        ):
            return 400, {"error": "messages must be a list of {role, content}"}
        max_tokens = min(int(body.get("max_tokens") or 900), self.allowed[model])
        est = self._estimate(model, messages, max_tokens)
        with self._lock:  # the cap counts the calls under way too: checked and reserved in one step
            if self.spent >= self.max_usd or self.spent + self._inflight + est > self.max_usd:
                return 402, {"error": f"run cap ${self.max_usd:.2f} reached"}
            self._inflight += est
        kw: dict[str, Any] = {}
        if isinstance(body.get("reasoning"), dict):
            kw["reasoning"] = body["reasoning"]
        if isinstance(body.get("top_p"), (int, float)):
            kw["top_p"] = float(body["top_p"])
        try:
            r = self.client.chat(model, messages, max_tokens=max_tokens,
                                 temperature=float(body.get("temperature") or 0.0), policy=HIDDEN,
                                 purpose="detector-period", **kw)  # fmt: skip
        except BudgetExceededError as e:
            with self._lock:
                self._inflight -= est
            return 402, {"error": str(e)}
        except Exception as e:  # a provider error: the pod retries a few times, then skips the text
            with self._lock:
                self._inflight -= est
            return 502, {"error": f"{type(e).__name__}: {e}"[:500]}
        with self._lock:
            self._inflight -= est
            self.spent += r.cost_usd
            self.calls += 1
            m = self.by_model.setdefault(model, {"calls": 0, "usd": 0.0, "completion_tokens": 0})
            m["calls"] += 1
            m["usd"] += r.cost_usd
            m["completion_tokens"] += r.completion_tokens
        return 200, {"text": r.text, "provider": r.provider}

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "spent_usd": round(self.spent, 4),
                "calls": self.calls,
                "max_usd": self.max_usd,
                "by_model": {k: {**v, "usd": round(v["usd"], 4)} for k, v in self.by_model.items()},
            }


def serve(proxy: Proxy, port: int, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/chat":
                return self._send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(min(n, 1 << 20)) or b"{}")
            except ValueError:
                return self._send(400, {"error": "bad json"})
            code, out = proxy.handle(body if isinstance(body, dict) else {})
            self._send(code, out)

        def do_GET(self):
            self._send(200, proxy.stats()) if self.path == "/stats" else self._send(
                404, {"error": "not found"}
            )

        def _send(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):  # quiet
            pass

    srv = ThreadingHTTPServer((host, port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
