"""Local OpenRouter-compatible shim in front of the Vercel AI Gateway.

The harness (commentary/run.py, order_stream.py) speaks the OpenRouter Chat Completions dialect. The Vercel AI Gateway
accepts the same request body (model ids, `provider` routing, `reasoning`, `response_format`, `tools`) and returns the
same usage shape, so the shim forwards requests unchanged and only:

- answers GET /key (the harness preflight) from Vercel's GET /v1/credits;
- sets usage.cost to Vercel's gateway_cost (market cost + per-request surcharges), so the harness budget counts what
  the gateway bills; the original value stays in usage.market_cost;
- marks replies with provider "vercel-ai-gateway" (Vercel does not name the serving provider);
- talks TLS upstream with the default trust store but without VERIFY_X509_STRICT (an intercepting proxy on this
  network presents certificates without an Authority Key Identifier).

Key: AI_GATEWAY_API_KEY from the environment or a KEY=VALUE line in ~/.env (never printed or logged). Incoming
Authorization headers are ignored.

Usage:
  uv run python -I -B scripts/vercel_gateway_shim.py [--port 18787] [--log FILE] [--cafile CA.pem]
  OPENROUTER_API_BASE=http://127.0.0.1:18787/v1 OPENROUTER_API_KEY=vercel-shim \\
    uv run python -I run.py run ... --allow-custom-base
"""
import argparse
import http.server
import json
import os
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

UPSTREAM = "https://ai-gateway.vercel.sh/v1"
PROVIDER_LABEL = "vercel-ai-gateway"


def load_key():
    key = os.environ.get("AI_GATEWAY_API_KEY")
    env = Path.home() / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("AI_GATEWAY_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("'\"")
    if not key:
        raise SystemExit("AI_GATEWAY_API_KEY not set (environment or ~/.env)")
    return key


def tls_context(cafile=None):
    ctx = ssl.create_default_context(cafile=cafile or os.environ.get("SSL_CERT_FILE") or None)
    ctx.verify_flags &= ~ssl.VERIFY_X509_STRICT
    return ctx


class Shim(http.server.BaseHTTPRequestHandler):
    key = ""
    ctx = None
    log_path = None
    lock = threading.Lock()
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _record(self, **row):
        if self.log_path:
            with self.lock, open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": round(time.time(), 3), **row}) + "\n")

    def _upstream(self, method, path, body=None):
        req = urllib.request.Request(UPSTREAM + path, data=body, method=method,
                                     headers={"Authorization": f"Bearer {self.key}",
                                              "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180, context=self.ctx) as r:
                return r.status, r.read(), dict(r.headers)
        except urllib.error.HTTPError as e:
            return e.code, e.read(), dict(e.headers or {})

    def _reply(self, status, payload, headers=None):
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for k, v in (headers or {}).items():
            if k.lower() in ("retry-after", "x-vercel-id", "date"):
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/") not in ("/v1/key", "/api/v1/key"):
            return self._reply(404, {"error": {"message": f"shim: no route {self.path}"}})
        try:
            status, raw, hdrs = self._upstream("GET", "/credits")
        except (OSError, ssl.SSLError) as e:
            return self._reply(502, {"error": {"message": f"shim upstream: {type(e).__name__}: {e}"[:300]}})
        if status != 200:
            return self._reply(status, raw, hdrs)
        c = json.loads(raw)
        self._reply(200, {"data": {"label": PROVIDER_LABEL, "is_free_tier": False, "limit_remaining": None,
                                   "usage": float(c.get("total_used") or 0), "balance": c.get("balance")}})

    def do_POST(self):
        if self.path.rstrip("/") not in ("/v1/chat/completions", "/api/v1/chat/completions"):
            return self._reply(404, {"error": {"message": f"shim: no route {self.path}"}})
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        model = (json.loads(body) or {}).get("model") if body else None
        t0 = time.perf_counter()
        try:
            status, raw, hdrs = self._upstream("POST", "/chat/completions", body)
        except (OSError, ssl.SSLError) as e:  # upstream unreachable or reset: the harness sees a 502
            self._record(model=model, status=502, error=f"{type(e).__name__}: {e}"[:300])
            return self._reply(502, {"error": {"message": f"shim upstream: {type(e).__name__}: {e}"[:300]}})
        latency = round(time.perf_counter() - t0, 3)
        out = raw
        cost = None
        if status == 200:
            try:
                resp = json.loads(raw)
                u = resp.get("usage") or {}
                if u.get("gateway_cost") is not None:
                    u["market_cost"] = u.get("market_cost", u.get("cost"))
                    u["cost"] = u["gateway_cost"]
                cost = u.get("cost")
                resp["provider"] = PROVIDER_LABEL
                out = json.dumps(resp).encode()
            except ValueError:
                pass
        self._record(model=model, status=status, latency_s=latency, cost=cost)
        self._reply(status, out, hdrs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=18787)
    ap.add_argument("--log", help="JSONL of request status, latency and cost (no bodies, no key)")
    ap.add_argument("--cafile", help="CA bundle for the upstream TLS check (default: $SSL_CERT_FILE, else the "
                                     "interpreter's default trust store)")
    a = ap.parse_args(argv)
    Shim.key, Shim.ctx, Shim.log_path = load_key(), tls_context(a.cafile), a.log
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), Shim)
    print(f"vercel shim on http://127.0.0.1:{a.port}/v1 -> {UPSTREAM}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
