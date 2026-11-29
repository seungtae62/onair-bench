"""Backends with one interface: Gemini API direct (google-genai SDK), OpenRouter (Chat Completions), offline mock.

generate(system, context, turn, media) -> dict(raw_text, response_id, model_version, usage, cost_usd, latency_s, ...)
media: None (text only), {"kind": "video", "data": mp4 bytes, "seconds": s} or {"kind": "frames", "data": [jpeg bytes]}.

Sources (read 2026-11-20):
- Gemini prices: https://ai.google.dev/gemini-api/docs/pricing (Standard paid tier, USD per 1M tokens).
- Gemini 3 tokens per video frame 70 (default/low/medium) / 280 (high); per image 280 / 560 / 1120, default 1120:
  https://ai.google.dev/gemini-api/docs/generate-content/media-resolution
- OpenRouter: docs guides/overview/multimodal/videos (Chat Completions `video_url` part, base64 data URL; Vertex takes
  no video URLs), guides/features/structured-outputs (response_format json_schema, strict),
  guides/routing/provider-selection (provider.only / require_parameters / data_collection),
  guides/features/zdr (Google on Vertex: Safety Retention since 2026-10-18, flagged prompts kept up to 90 days for
  abuse monitoring, never used for training), api_reference/overview (usage.cost always returned), api/v1/key.
  Endpoint list https://openrouter.ai/api/v1/models/google/gemini-3.5-flash-lite/endpoints: google-vertex/global
  $0.30/$2.50 per 1M, supported parameters include reasoning, max_tokens, response_format, structured_outputs.
- OpenRouter (read 2026-11-21): guides/routing/provider-selection (provider.zdr: route only to Zero Data Retention
  endpoints; ORed with account-wide ZDR), guides/best-practices/reasoning-tokens (reasoning.effort one of max, xhigh,
  high, medium, low, minimal, none; non-reasoning models expose no reasoning field, so the parameter is omitted
  for them: with require_parameters an unsupported parameter leaves no endpoint).
"""

import base64
import hashlib
import http.client
import importlib
import json
import math
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

BACKENDS = ("gemini", "openrouter")
DEFAULT_MODELS = {"gemini": "gemini-3.5-flash-lite", "openrouter": "google/gemini-3.5-flash-lite"}
DEFAULT_MODEL = DEFAULT_MODELS["gemini"]
KEY_NAMES = {"gemini": "GEMINI_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
KEY_NAME = KEY_NAMES["gemini"]
PAID_ONLY_PROBE_MODEL = "gemini-3.1-pro-preview"  # no free tier in the Gemini API: a success proves a billed project
PRICES = {  # model: (input, output incl. thinking) per 1M tokens, Standard tier, prompts <= 200k
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.1-pro-preview": (2.00, 12.00),
}
MAX_OUTPUT_TOKENS = 512  # max_tokens / max_output_tokens of every request (reasoning included)
FRAME_TOKENS = {"low": 70, "medium": 70, "high": 280}
IMAGE_TOKENS = {"low": 280, "medium": 560, "high": 1120}
SCHEMA = {"type": "object", "properties": {"commentary": {"type": "string"}}, "required": ["commentary"]}
SCHEMA_CONFIDENCE = {"type": "object", "properties": {"commentary": {"type": "string"}, "confidence": {"type": "number"}},
                     "required": ["commentary", "confidence"]}  # run.py --confidence
OPENROUTER_BASE = "https://openrouter.ai/api/v1"
GEMINI_BASE = "https://generativelanguage.googleapis.com"
DEFAULT_BASES = {"openrouter": OPENROUTER_BASE, "gemini": GEMINI_BASE}
BASE_ENV = {"openrouter": "OPENROUTER_API_BASE", "gemini": "GEMINI_API_BASE"}


def api_base(backend):
    """The base URL a backend will use: $OPENROUTER_API_BASE / $GEMINI_API_BASE if set, else the default."""
    return os.environ.get(BASE_ENV[backend]) or DEFAULT_BASES[backend]
OPENROUTER_PROVIDER = {"only": ["google-vertex"], "require_parameters": True, "data_collection": "deny"}
REASONING_EFFORTS = ("omit", "none", "minimal", "low", "medium", "high", "xhigh", "max")  # omit = no reasoning field


def openrouter_provider(only=None, zdr=False):
    """Provider routing: only these provider slugs, every request parameter supported, no data collection; zdr
    adds zero-data-retention endpoints only. The default is OPENROUTER_PROVIDER, key for key and in the same order."""
    out = {**OPENROUTER_PROVIDER, "only": list(only or OPENROUTER_PROVIDER["only"])}
    if zdr:
        out["zdr"] = True
    return out
RETRY_CODES = (408, 429, 500, 502, 503, 504)
SAFE_HEADER_PREFIXES = ("content-type", "date", "retry-after", "x-request-id", "x-generation-id", "x-openrouter",
                        "x-ratelimit", "x-gemini", "server-timing", "cf-ray")  # kept per attempt; never auth/cookies


def attach_attempts(exc, log):
    """Give an exception the attempt log (also KeyboardInterrupt during a retry sleep) unless it has one."""
    if not getattr(exc, "attempts", None):
        try:
            exc.attempts = list(log)
        except (AttributeError, TypeError):
            pass


SENT = "sent; may be billed"
INTERRUPTED = "interrupted; may be billed"  # Ctrl-C / SIGTERM while a request was in flight: worst case
COMPLETED_UNRECORDED = "completed; record not written"  # a paid reply arrived, then the run stopped
FLAGGED = "flagged by the provider's output classifier"  # HTTP 200, choices[0].error "... flagged as potentially ..."
FLAG_MARKER = "flagged as potentially"
FLAG_RETRIES = 2  # a flagged reply is re-sent up to this many more times
DEFAULT_SCHEMA_NAME = "commentary"
NOT_SENT = "not sent (connect/send failed)"


def _transport_entry(attempt, t0, exc, sent):
    """A transport error: before the request was fully sent (retried) or after (may be billed; never retried)."""
    return {"attempt": attempt, "status": None, "latency_s": round(time.perf_counter() - t0, 3),
            "error": f"{type(exc).__name__}: {exc}"[:300], "outcome": SENT if sent else NOT_SENT, "body": None}


SDK_ENDPOINT_ENV = ("GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_GEMINI_BASE_URL", "GOOGLE_CLOUD_PROJECT",
                    "GOOGLE_CLOUD_LOCATION")  # read by google-genai; overridden by explicit client arguments


def sdk_endpoint_env():
    return {k: os.environ[k] for k in SDK_ENDPOINT_ENV if os.environ.get(k)}


def connect_errors():
    """Errors of the HTTP stack google-genai uses (httpx or its fork httpx2) raised before the request body was
    fully sent (connect, connect timeout, write): nothing reached the server, safe to retry."""
    out = []
    for name in ("httpx", "httpx2"):
        try:
            mod = importlib.import_module(name)
        except ImportError:
            continue
        out += [mod.ConnectError, mod.ConnectTimeout, mod.WriteError, mod.WriteTimeout]
    return tuple(out)


def maybe_billed(exc):
    """The attempt entry of a request that reached the server but returned no usable response, if any."""
    return next((a for a in getattr(exc, "attempts", None) or [] if a.get("outcome") == SENT), None)


def safe_headers(headers):
    return {k.lower(): v for k, v in dict(headers or {}).items() if k.lower().startswith(SAFE_HEADER_PREFIXES)}


def load_api_key(env_path=None, name=KEY_NAME):
    """Environment first, then KEY=VALUE lines in ~/.env. Returns None when absent. Never printed."""
    val = os.environ.get(name)
    if val:
        return val.strip()
    env_path = env_path or Path.home() / ".env"
    if not env_path.exists():
        return None
    for line in env_path.read_text().splitlines():
        m = re.match(rf"^\s*(?:export\s+)?{re.escape(name)}\s*=\s*(.*)$", line)
        if m:
            v = m.group(1).strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
                v = v[1:-1]
            return v or None
    return None


def price(model):
    """(input, output) USD per 1M tokens; OpenRouter ids ("google/<id>") use the Google list price."""
    return PRICES[model.split("/")[-1]]


def cost_usd(model, usage, prices=None):
    """usage: dict with prompt_token_count, candidates_token_count, thoughts_token_count (None = 0).
    prices: (input, output) USD per 1M tokens for a model not in PRICES (run.py --price-in / --price-out)."""
    p_in, p_out = prices if prices is not None else price(model)
    out = (usage.get("candidates_token_count") or 0) + (usage.get("thoughts_token_count") or 0)
    return ((usage.get("prompt_token_count") or 0) * p_in + out * p_out) / 1e6


def estimate_tokens(text_chars, video_s=0.0, fps=0.0, media_resolution="high", out_tokens=120, n_images=0,
                    image_tokens=None):
    """Rough per-request estimate: ~4 chars per text token, video frames = video_s * fps, plus still images."""
    frames = round(video_s * fps)
    img = IMAGE_TOKENS[media_resolution] if image_tokens is None else image_tokens
    return {"prompt_token_count": text_chars // 4 + frames * FRAME_TOKENS[media_resolution] + n_images * img,
            "candidates_token_count": out_tokens, "thoughts_token_count": 0}


def parse_commentary(text):
    """(commentary, json_ok). A truncated JSON reply keeps only the string value, never the JSON syntax."""
    try:
        return str(json.loads(text)["commentary"]).strip(), True
    except (ValueError, KeyError, TypeError):
        pass
    m = re.match(r'\s*\{\s*"commentary"\s*:\s*"((?:[^"\\]|\\.)*)', text or "")
    if m:
        try:
            return json.loads(f'"{m.group(1)}"').strip(), False
        except ValueError:
            return m.group(1).strip(), False
    return (text or "").strip(), False


def parse_confidence(text):
    """The reply's "confidence" as a float in [0, 1], else None (missing, not a number, out of range). A truncated JSON
    reply keeps a confidence that was written out in full."""
    try:
        c = json.loads(text).get("confidence")
    except (ValueError, TypeError, AttributeError):
        m = re.search(r'"confidence"\s*:\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*[,}]', text or "")
        c = float(m.group(1)) if m else None
    if isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(c) or not 0 <= c <= 1:
        return None
    return float(c)


def trailing_text(text):
    """What follows the first JSON value of a reply, stripped ("" when nothing does or the reply is not JSON first)."""
    s = (text or "").lstrip()
    try:
        _, end = json.JSONDecoder().raw_decode(s)
    except ValueError:
        return ""
    return s[end:].strip()


def is_flagged(choice):
    """A choice whose error says the provider's classifier flagged the request or reply."""
    err = choice.get("error") if isinstance(choice, dict) else None
    msg = err.get("message") if isinstance(err, dict) else err
    return FLAG_MARKER in str(msg or "")


def media_summary(media):
    if media is None:
        return None
    n = len(media["data"]) if media["kind"] == "frames" else 1
    size = sum(len(x) for x in media["data"]) if media["kind"] == "frames" else len(media["data"])
    return {"kind": media["kind"], "n": n, "bytes": size}


def media_items(media):
    """[(bytes, mime)] in the order they are sent."""
    if not media:
        return []
    if media["kind"] == "video":
        return [(media["data"], "video/mp4")]
    return [(x, "image/jpeg") for x in media["data"]]


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def response_content(body_text):
    """The model's text from a saved raw response body (OpenRouter / mock chat shape, or Gemini API shape)."""
    body = json.loads(body_text)
    if "choices" in body:
        return (body["choices"][0].get("message") or {}).get("content") or ""
    parts = ((body.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
    return "".join(p.get("text", "") for p in parts if not p.get("thought"))


def _usage_dict(u):
    if u is None:
        return {}
    d = {k: getattr(u, k, None) for k in ("prompt_token_count", "candidates_token_count", "thoughts_token_count",
                                         "cached_content_token_count", "total_token_count")}
    d["prompt_tokens_details"] = {str(getattr(x.modality, "value", x.modality)): x.token_count
                                  for x in (u.prompt_tokens_details or [])}
    return d


class GeminiBackend:
    """One generate_content call per chunk; media goes inline (chunks are a few MB, far below the 20 MB limit)."""

    name = "gemini"

    def __init__(self, api_key, model=DEFAULT_MODEL, fps=4.0, media_resolution="high", thinking_level="minimal",
                 max_output_tokens=MAX_OUTPUT_TOKENS, retries=3, schema=None):
        from google import genai
        from google.genai import types
        self.types, self.model = types, model
        # explicit base and vertexai=False: the SDK's own GOOGLE_GEMINI_BASE_URL / GOOGLE_GENAI_USE_VERTEXAI
        # cannot redirect the run away from the recorded endpoint
        self.base_url = api_base("gemini")
        self.client = genai.Client(api_key=api_key, vertexai=False, http_options=types.HttpOptions(base_url=self.base_url))
        self.fps, self.retries = fps, retries
        self.config = dict(
            response_mime_type="application/json", response_json_schema=SCHEMA if schema is None else schema,
            media_resolution=getattr(types.MediaResolution, f"MEDIA_RESOLUTION_{media_resolution.upper()}"),
            thinking_config=types.ThinkingConfig(thinking_level=thinking_level),
            max_output_tokens=max_output_tokens)  # service_tier omitted = standard (docs: flex/priority are opt-in)

    def request_record(self, system, context, turn, media=None):
        """The request as sent, media bytes replaced by their sha256 (no key, no headers)."""
        parts = [{"text": context}]
        for data, mime in media_items(media):
            part = {"inline_data": {"mime_type": mime, "data": f"sha256:{sha256_bytes(data)}"}}
            if mime == "video/mp4":
                part["video_metadata"] = {"fps": self.fps}
            parts.append(part)
        parts.append({"text": turn})
        cfg = self.types.GenerateContentConfig(system_instruction=system, **self.config)
        return {"model": self.model, "contents": [{"role": "user", "parts": parts}],
                "config": cfg.model_dump(mode="json", exclude_none=True)}

    def generate(self, system, context, turn, media=None):
        t = self.types
        parts = [t.Part(text=context)]
        if media and media["kind"] == "video":
            parts.append(t.Part(inline_data=t.Blob(data=media["data"], mime_type="video/mp4"),
                                video_metadata=t.VideoMetadata(fps=self.fps)))
        elif media and media["kind"] == "frames":
            parts += [t.Part(inline_data=t.Blob(data=jpg, mime_type="image/jpeg")) for jpg in media["data"]]
        parts.append(t.Part(text=turn))
        cfg = t.GenerateContentConfig(system_instruction=system, **self.config)
        from google.genai import errors
        log = []
        try:
            for attempt in range(1, self.retries + 1):
                t0 = time.perf_counter()
                try:
                    r = self.client.models.generate_content(
                        model=self.model, contents=[t.Content(role="user", parts=parts)], config=cfg)
                except errors.APIError as e:
                    log.append({"attempt": attempt, "status": e.code, "latency_s": round(time.perf_counter() - t0, 3),
                                "body": json.dumps({"status": e.status, "message": e.message, "details": e.details},
                                                   default=str)})
                    if attempt < self.retries and e.code in RETRY_CODES:
                        time.sleep(2 ** attempt)
                        continue
                    raise
                except connect_errors() as e:  # nothing reached the server: retry
                    log.append(_transport_entry(attempt, t0, e, sent=False))
                    if attempt < self.retries:
                        time.sleep(2 ** attempt)
                        continue
                    raise
                except Exception as e:  # after sending (reset, read timeout, unparseable 200): no retry
                    log.append(_transport_entry(attempt, t0, e, sent=True))
                    raise
                break
        except BaseException as e:
            attach_attempts(e, log)
            raise
        latency = time.perf_counter() - t0
        cand = (r.candidates or [None])[0]
        headers = getattr(r.sdk_http_response, "headers", None) or {}
        body = getattr(r.sdk_http_response, "body", None)
        log.append({"attempt": attempt, "status": 200, "latency_s": round(latency, 3),
                    "headers": safe_headers(headers)})
        return {"raw_text": r.text or "", "response_id": r.response_id, "model_version": r.model_version,
                "raw_response": body if body else r.model_dump_json(exclude_none=True),
                "response_kind": "http_body" if body else "sdk_reserialized (google-genai model_dump_json)",
                "attempts_log": log,
                "service_tier": headers.get("x-gemini-service-tier"), "provider": "google-ai-studio",
                "finish_reason": str(getattr(getattr(cand, "finish_reason", None), "value", None)),
                "usage": _usage_dict(r.usage_metadata), "cost_usd": None, "latency_s": round(latency, 3),
                "attempts": attempt}

    def preflight(self):
        """Tiny text call to a model without a free tier. Returns (ok, detail); detail never contains the key."""
        from google.genai import errors
        t = self.types
        try:
            r = self.client.models.generate_content(
                model=PAID_ONLY_PROBE_MODEL, contents="Reply with the single word OK.",
                config=t.GenerateContentConfig(thinking_config=t.ThinkingConfig(thinking_level="low"),
                                               max_output_tokens=256))
        except errors.APIError as e:
            return False, {"check": "paid-tier probe", "code": e.code, "status": e.status,
                           "message": (e.message or "")[:300]}
        except connect_errors() as e:  # base unreachable: nothing was sent
            return False, {"check": "paid-tier probe", "code": None, "status": "unreachable",
                           "message": f"{type(e).__name__}: {e}"[:300]}
        u = _usage_dict(r.usage_metadata)
        return True, {"check": "paid-tier probe", "probe_model": PAID_ONLY_PROBE_MODEL, "response_id": r.response_id,
                      "model_version": r.model_version, "usage": u, "cost_usd": cost_usd(PAID_ONLY_PROBE_MODEL, u)}

    probe_paid_tier = preflight

    def check_model(self):
        m = self.client.models.get(model=self.model)
        return {"name": m.name, "display_name": m.display_name, "version": getattr(m, "version", None)}


def _http_json(method, url, headers, body=None, timeout=120):
    """(status, parsed JSON or {"raw": text}, body text, response headers). HTTP error statuses are returned."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status, text, hdrs = r.status, r.read().decode("utf-8", "replace"), dict(r.headers)
    except urllib.error.HTTPError as e:
        status, text, hdrs = e.code, e.read().decode("utf-8", "replace"), dict(e.headers or {})
    try:
        return status, json.loads(text), text, hdrs
    except ValueError:
        return status, {"raw": text[:500]}, text, hdrs


def _or_usage(resp):
    """OpenRouter usage in the Gemini-style keys used everywhere (reasoning tokens split from the output)."""
    u = resp.get("usage") or {}
    reasoning = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    return {"prompt_token_count": u.get("prompt_tokens"),
            "candidates_token_count": (u.get("completion_tokens") or 0) - reasoning,
            "thoughts_token_count": reasoning, "total_token_count": u.get("total_tokens"),
            "prompt_tokens_details": u.get("prompt_tokens_details"), "cost_details": u.get("cost_details")}


def tool_calls_of(choice):
    """[{id, name, arguments}] of a chat reply's message.tool_calls (OpenAI format; arguments kept as the JSON string)."""
    out = []
    for c in ((choice or {}).get("message") or {}).get("tool_calls") or []:
        fn = c.get("function") or {}
        args = fn.get("arguments")
        out.append({"id": c.get("id"), "name": fn.get("name"),
                    "arguments": args if isinstance(args, str) else json.dumps(args or {})})
    return out


def response_tool_calls(body_text):
    """tool_calls_of the first choice of a saved raw response body ([] when there is none)."""
    body = json.loads(body_text)
    return tool_calls_of((body.get("choices") or [{}])[0]) if isinstance(body, dict) else []


class OpenRouterError(RuntimeError):
    def __init__(self, status, body, attempts=None):
        err = body.get("error") if isinstance(body, dict) else None
        msg = err.get("message") if isinstance(err, dict) else str(body)[:300]
        super().__init__(f"OpenRouter HTTP {status}: {msg}")
        self.status, self.attempts = status, attempts or []


class OpenRouterBackend:
    """Chat Completions on OpenRouter with no-data-collection routing, pinned to Google Vertex by default (provider:
    see openrouter_provider). reasoning_effort None sends no reasoning field."""

    name = "openrouter"

    def __init__(self, api_key, model=DEFAULT_MODELS["openrouter"], reasoning_effort="minimal", max_tokens=MAX_OUTPUT_TOKENS,
                 retries=3, base_url=None, transport=_http_json, timeout=120, provider=None, schema=None,
                 schema_name=DEFAULT_SCHEMA_NAME):
        if "/" not in model:
            raise ValueError(f"OpenRouter model ids look like <vendor>/<model>, got {model!r}")
        self.model, self.reasoning_effort, self.max_tokens = model, reasoning_effort, max_tokens
        self.provider = provider if provider is not None else OPENROUTER_PROVIDER
        self.schema, self.schema_name = (SCHEMA if schema is None else schema), schema_name
        base_url = base_url or os.environ.get("OPENROUTER_API_BASE") or OPENROUTER_BASE  # env: tests only
        self.retries, self.base_url, self.transport, self.timeout = retries, base_url.rstrip("/"), transport, timeout
        self._headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    def payload(self, system, context, turn, media=None):
        content = [{"type": "text", "text": context}]
        if media and media["kind"] == "video":
            url = "data:video/mp4;base64," + base64.b64encode(media["data"]).decode()
            content.append({"type": "video_url", "video_url": {"url": url}})
        elif media and media["kind"] == "frames":
            content += [{"type": "image_url",
                         "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpg).decode()}}
                        for jpg in media["data"]]
        content.append({"type": "text", "text": turn})
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
            "max_tokens": self.max_tokens,
            "reasoning": {"effort": self.reasoning_effort},
            "response_format": {"type": "json_schema", "json_schema": {
                "name": self.schema_name, "strict": True, "schema": {**self.schema, "additionalProperties": False}}},
            "provider": self.provider,
        }
        if self.reasoning_effort is None:
            del body["reasoning"]
        return body

    def request_record(self, system, context, turn, media=None):
        """The request body as sent, data URLs replaced by sha256 of the bytes (no key, no headers)."""
        body = self.payload(system, context, turn)
        content = body["messages"][1]["content"]
        refs = []
        for data, mime in media_items(media):
            ref = f"sha256:{sha256_bytes(data)}"
            refs.append({"type": "video_url", "video_url": {"url": f"data:{mime};{ref}"}} if mime == "video/mp4"
                        else {"type": "image_url", "image_url": {"url": f"data:{mime};{ref}"}})
        body["messages"][1]["content"] = [content[0], *refs, content[-1]]
        return {"endpoint": f"{self.base_url}/chat/completions", "body": body}

    def generate(self, system, context, turn, media=None, log=None, may_resend=None):
        """Every attempt is logged (status, latency, safe headers); failed attempts keep their raw body. log: a
        caller-owned list the attempts are appended to (kept by the caller if the call is abandoned mid-flight).
        A reply the provider's classifier flagged (200 with choices[0].error) is re-sent up to FLAG_RETRIES more times
        while may_resend(flagged attempts so far) allows it (the budget); each such attempt keeps its usage.cost and
        usage (the caller charges list price x usage, else its estimate, when the cost is absent). If no try gives a
        reply, the result has flagged True and no text. HTTP / connect retries (up to retries - 1) are counted apart
        from flag re-sends (flag_resends)."""
        return self._send(self.payload(system, context, turn, media), log, may_resend)

    def chat_payload(self, messages, tools=None, tool_choice=None, schema=None, max_tokens=None, refs=False):
        """Body of one sys-mode round (run.py mode sys:<name>): messages in the systems/base.py format (image parts
        carry raw JPEG bytes), OpenAI-style tools / tool_choice, response_format json_schema (named schema_name) only
        when a schema is given. refs: image data URLs replaced by the sha256 of the bytes (request records)."""
        msgs = []
        for m in messages:
            if isinstance(m.get("content"), list):
                parts = []
                for p in m["content"]:
                    if p["type"] == "image":
                        url = (f"data:image/jpeg;sha256:{sha256_bytes(p['data'])}" if refs
                               else "data:image/jpeg;base64," + base64.b64encode(p["data"]).decode())
                        parts.append({"type": "image_url", "image_url": {"url": url}})
                    else:
                        parts.append(dict(p))
                msgs.append({**m, "content": parts})
            else:
                msgs.append(dict(m))
        body = {"model": self.model, "messages": msgs, "max_tokens": max_tokens or self.max_tokens}
        if self.reasoning_effort is not None:
            body["reasoning"] = {"effort": self.reasoning_effort}
        if schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": self.schema_name, "strict": True, "schema": {**schema, "additionalProperties": False}}}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = tool_choice or "auto"
        body["provider"] = self.provider
        return body

    def chat_record(self, messages, tools=None, tool_choice=None, schema=None, max_tokens=None):
        """The round's request body as sent, image data URLs replaced by sha256 (no key, no headers)."""
        return {"endpoint": f"{self.base_url}/chat/completions",
                "body": self.chat_payload(messages, tools, tool_choice, schema, max_tokens, refs=True)}

    def chat(self, messages, tools=None, tool_choice=None, schema=None, max_tokens=None, log=None, may_resend=None):
        """One sys-mode round with the retry / flag handling of generate(); the result also has tool_calls
        [{id, name, arguments (JSON string)}] from the reply message."""
        return self._send(self.chat_payload(messages, tools, tool_choice, schema, max_tokens), log, may_resend)

    def _send(self, body, log=None, may_resend=None):
        log = [] if log is None else log
        attempt, n_http, n_flag = 0, 0, 0
        try:
            while True:
                attempt += 1
                t0 = time.perf_counter()
                try:
                    res = self.transport("POST", f"{self.base_url}/chat/completions", self._headers, body,
                                         self.timeout)
                except urllib.error.URLError as e:  # urllib wraps only connect/send errors this way: retry
                    log.append(_transport_entry(attempt, t0, e, sent=False))
                    if n_http < self.retries - 1:
                        n_http += 1
                        time.sleep(2 ** n_http)
                        continue
                    raise OpenRouterError(None, {"error": {"message": log[-1]["error"]}}, log) from e
                except (OSError, http.client.HTTPException) as e:  # after sending (reset, read timeout): no retry
                    log.append(_transport_entry(attempt, t0, e, sent=True))
                    raise OpenRouterError(None, {"error": {"message": log[-1]["error"]}}, log) from e
                latency = time.perf_counter() - t0
                status, resp = res[0], res[1]
                raw = res[2] if len(res) > 2 else json.dumps(resp)
                entry = {"attempt": attempt, "status": status, "latency_s": round(latency, 3),
                         "headers": safe_headers(res[3] if len(res) > 3 else {})}
                choices = resp.get("choices") if isinstance(resp, dict) else None
                first = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
                ok = status == 200 and "error" not in resp and first is not None and not first.get("error")
                log.append(entry if ok else {**entry, "body": raw})  # logged before anything else is parsed
                if ok:
                    break
                if status == 200 and is_flagged(first):
                    log[-1].update(outcome=FLAGGED, cost_usd=(resp.get("usage") or {}).get("cost"),
                                   usage=_or_usage(resp) if resp.get("usage") else None)
                    flagged = [a for a in log if a.get("outcome") == FLAGGED]
                    if n_flag < FLAG_RETRIES and (may_resend is None or may_resend(flagged)):
                        n_flag += 1
                        continue
                    refused = n_flag < FLAG_RETRIES  # the budget stopped the re-sends
                    return {**self._result(resp, raw, first, log, latency, attempt, n_flag), "raw_text": "",
                            "flagged": True, "cost_usd": None, "usage": {}, "finish_reason": "flagged",
                            **({"resend_refused": "budget"} if refused else {})}
                if n_http < self.retries - 1 and status in RETRY_CODES:
                    n_http += 1
                    time.sleep(2 ** n_http)
                    continue
                err = {"error": first["error"]} if first and first.get("error") else \
                    resp if isinstance(resp, dict) else {"raw": str(resp)[:300]}
                raise OpenRouterError(status, err, log)
            return self._result(resp, raw, first, log, latency, attempt, n_flag)
        except BaseException as e:
            attach_attempts(e, log)
            raise

    @staticmethod
    def _result(resp, raw, choice, log, latency, attempt, n_flag=0):
        u = resp.get("usage") or {}
        return {"raw_text": (choice.get("message") or {}).get("content") or "", "response_id": resp.get("id"),
                "raw_response": raw, "response_kind": "http_body", "attempts_log": log,
                "model_version": resp.get("model"), "provider": resp.get("provider"), "service_tier": None,
                "finish_reason": choice.get("finish_reason"),
                "native_finish_reason": choice.get("native_finish_reason"),
                "usage": _or_usage(resp), "cost_usd": u.get("cost"), "latency_s": round(latency, 3),
                "attempts": attempt, "flag_resends": n_flag,
                "flagged_costs": [a.get("cost_usd") for a in log if a.get("outcome") == FLAGGED],
                "tool_calls": tool_calls_of(choice)}

    def preflight(self):
        """GET /key (no inference, no charge): the key must be valid. Key label is not kept.
        is_free_tier=true only warns: paid Vertex calls were billed on such a key (lead, 2026-11-20); a missing
        balance shows up as a 402 on the first call, which stops the run."""
        try:
            status, resp = self.transport("GET", f"{self.base_url}/key", self._headers, None, self.timeout)[:2]
        except (OSError, http.client.HTTPException) as e:  # unreachable: no inference was sent
            return False, {"check": "openrouter key", "code": None, "message": f"{type(e).__name__}: {e}"[:300]}
        d = resp.get("data") if isinstance(resp, dict) else None
        if status != 200 or not isinstance(d, dict):
            return False, {"check": "openrouter key", "code": status, "message": str(resp)[:300]}
        info = {"check": "openrouter key", "is_free_tier": d.get("is_free_tier"),
                "limit_remaining": d.get("limit_remaining"), "usage": d.get("usage"), "cost_usd": 0.0}
        if d.get("is_free_tier"):
            info["warning"] = "is_free_tier=true (no credit purchase on record); first paid call decides"
        return True, info


class MockBackend:
    """Offline stand-in: records each request, answers with a numbered line and estimated usage. latency_s / jitter_s
    make each call take latency_s + uniform(-jitter_s, jitter_s) seconds (seeded per call number; thread-safe)."""

    name = "mock"

    def __init__(self, model=DEFAULT_MODEL, fps=4.0, media_resolution="high", reply=None, record_as=None,
                 latency_s=0.0, jitter_s=0.0, seed=0, confidence=False, chat_reply=None):
        self.model, self.fps, self.media_resolution, self.record_as = model, fps, media_resolution, record_as
        self.chat_reply = chat_reply or mock_chat_reply
        self.reply = reply or ((lambda i, req: json.dumps({"commentary": f"mock line {i}",
                                                           "confidence": round((i * 37 % 101) / 100, 2)}))
                               if confidence else (lambda i, req: json.dumps({"commentary": f"mock line {i}"})))
        self.requests = []
        self.latency_s, self.jitter_s, self.seed = latency_s, jitter_s, seed
        self._lock = threading.Lock()

    def delay(self, i):
        if not self.latency_s and not self.jitter_s:
            return 0.0
        return max(0.0, self.latency_s + random.Random(self.seed * 1_000_003 + i).uniform(-self.jitter_s, self.jitter_s))

    def request_record(self, system, context, turn, media=None):
        """What the real backend would have sent (record_as), else a plain record; marked as mock."""
        if self.record_as is not None:
            return {**self.record_as.request_record(system, context, turn, media), "mock": True}
        return {"backend": "mock", "model": self.model, "system": system, "context": context, "turn": turn,
                "media": [f"sha256:{sha256_bytes(d)}" for d, _ in media_items(media)], "mock": True}

    def generate(self, system, context, turn, media=None):
        req = {"system": system, "context": context, "turn": turn, "media": media_summary(media)}
        with self._lock:
            self.requests.append(req)
            i = len(self.requests)
        latency, d = 0.0, self.delay(i)
        if d > 0:
            t0 = time.perf_counter()
            time.sleep(d)
            latency = round(time.perf_counter() - t0, 3)
        video_s = media["seconds"] if media and media["kind"] == "video" else 0.0
        n_img = len(media["data"]) if media and media["kind"] == "frames" else 0
        u = estimate_tokens(len(system) + len(context) + len(turn), video_s, self.fps, self.media_resolution,
                            out_tokens=20, n_images=n_img)
        text = self.reply(i, req)
        raw = json.dumps({"id": f"mock-{i:04d}", "model": f"mock/{self.model}",
                          "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
                          "usage": u})
        return {"raw_text": text, "raw_response": raw, "response_kind": "mock", "attempts_log": [],
                "response_id": f"mock-{i:04d}",
                "model_version": f"mock/{self.model}", "provider": "mock", "service_tier": None,
                "finish_reason": "STOP", "usage": u, "cost_usd": None, "latency_s": latency, "attempts": 1}

    def chat_record(self, messages, tools=None, tool_choice=None, schema=None, max_tokens=None):
        """What the real backend would have sent for a sys-mode round (record_as), else a plain record; marked mock."""
        if self.record_as is not None:
            return {**self.record_as.chat_record(messages, tools, tool_choice, schema, max_tokens), "mock": True}
        return {"backend": "mock", "model": self.model, "messages": message_refs(messages), "tools": tools,
                "tool_choice": tool_choice, "schema": schema, "max_tokens": max_tokens, "mock": True}

    def chat(self, messages, tools=None, tool_choice=None, schema=None, max_tokens=None, **_):
        """Sys-mode round: chat_reply(i, request) -> str | {"text", "tool_calls": [{"name", "arguments", "id"?}]}
        (default mock_chat_reply: a tool call when tools are offered with tool_choice auto, else schema-shaped JSON or
        a plain line). Same latency model and usage estimate as generate()."""
        req = {"messages": messages, "tools": tools, "tool_choice": tool_choice, "schema": schema,
               "max_tokens": max_tokens}
        with self._lock:
            self.requests.append(req)
            i = len(self.requests)
        latency, d = 0.0, self.delay(i)
        if d > 0:
            t0 = time.perf_counter()
            time.sleep(d)
            latency = round(time.perf_counter() - t0, 3)
        chars, n_img = 0, 0
        for m in messages:
            parts = m["content"] if isinstance(m.get("content"), list) else [{"type": "text", "text": m.get("content")
                                                                              or ""}]
            chars += sum(len(p.get("text") or "") for p in parts)
            n_img += sum(p["type"] == "image" for p in parts)
        u = estimate_tokens(chars, out_tokens=20, n_images=n_img, media_resolution=self.media_resolution)
        r = self.chat_reply(i, req)
        r = {"text": r} if isinstance(r, str) else r
        calls = [{"id": c.get("id") or f"call_mock_{i}_{j}", "type": "function",
                  "function": {"name": c["name"], "arguments": c["arguments"] if isinstance(c.get("arguments"), str)
                               else json.dumps(c.get("arguments") or {})}} for j, c in enumerate(r.get("tool_calls")
                                                                                                or [])]
        msg = {"role": "assistant", "content": r.get("text") or ("" if not calls else None),
               **({"tool_calls": calls} if calls else {})}
        choice = {"finish_reason": "tool_calls" if calls else "stop", "message": msg}
        raw = json.dumps({"id": f"mock-{i:04d}", "model": f"mock/{self.model}", "choices": [choice], "usage": u})
        return {"raw_text": msg["content"] or "", "raw_response": raw, "response_kind": "mock", "attempts_log": [],
                "response_id": f"mock-{i:04d}", "model_version": f"mock/{self.model}", "provider": "mock",
                "service_tier": None, "finish_reason": choice["finish_reason"].upper(), "usage": u, "cost_usd": None,
                "latency_s": latency, "attempts": 1, "tool_calls": tool_calls_of(choice)}

    def preflight(self):
        return True, {"check": "mock", "cost_usd": 0.0}


def message_refs(messages):
    """Messages with image bytes replaced by their sha256 (plain mock records)."""
    return [{**m, "content": [{"type": "image", "sha256": sha256_bytes(p["data"])} if p["type"] == "image" else p
                              for p in m["content"]]} if isinstance(m.get("content"), list) else m for m in messages]


def schema_example(schema, i, key=""):
    """A small deterministic value fitting a JSON schema (mock replies): strings "mock line <i>." (commentary-like
    keys) or "mock", numbers 0.5, integers 0, arrays of minItems increasing numbers / examples, objects of their
    required (else all) properties."""
    t = (schema or {}).get("type")
    if "enum" in (schema or {}):
        return schema["enum"][0]
    if t == "object":
        props = schema.get("properties") or {}
        keys = schema.get("required") or list(props)
        return {k: schema_example(props.get(k) or {}, i, k) for k in keys}
    if t == "array":
        n = max(schema.get("minItems") or 0, 0)
        item = schema.get("items") or {}
        if item.get("type") == "number":
            return [round(0.1 * (j + 1), 3) for j in range(n)]
        return [schema_example(item, i, key) for _ in range(n)]
    if t == "number":
        lo, hi = schema.get("minimum"), schema.get("maximum")
        return 0.5 if lo is None or hi is None else round((lo + hi) / 2, 6)
    if t == "integer":
        return schema.get("minimum") or 0
    if t == "boolean":
        return False
    return f"mock line {i}." if key in ("commentary", "text", "line") else "mock"


def mock_chat_reply(i, req):
    """Default mock sys-mode reply: the first offered tool (schema-shaped arguments) when tool_choice is auto; with a
    schema, schema-shaped JSON; else a plain line, "<WAIT>" on every third request."""
    tools = req.get("tools") or []
    if tools and req.get("tool_choice") == "auto":
        fn = tools[0]["function"]
        return {"text": "", "tool_calls": [{"name": fn["name"], "arguments": schema_example(fn.get("parameters"), i)}]}
    if req.get("schema") is not None:
        return json.dumps(schema_example(req["schema"], i))
    return "<WAIT>" if i % 3 == 0 else f"Mock line {i}, they are racing."
