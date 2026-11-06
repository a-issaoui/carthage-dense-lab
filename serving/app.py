"""ROADMAP P1: single-slot OpenAI-compatible server on the native engine and the native tokenizer (no PyTorch,
transformers, tokenizers or jinja2 at serving time).

Lookup speculation (S6, exact) is not exposed by this server (N5 A8). It is available as NativeDense.stream(...,
lookup=runtime.native_dense.RECOMMENDED_LOOKUP) and in the C++ server as `carthage-server --lookup -7 --lookup-ngram 0`,
or with a draft model through the recorded per-GPU-and-model policy `--spec-policy tools/hardware_profiles/spec_policy.json`
(N5 G163).

Endpoints: POST /v1/chat/completions, POST /v1/completions (both with SSE streaming), GET /v1/models, GET /healthz,
GET /metrics (Prometheus). One request runs on the engine at a time and up to `max_queue` wait; a request is admitted
(a place reserved) before its prompt is tokenized and before any 200 is sent, so a full server answers 429 with
Retry-After. Errors use OpenAI's shape ({"error": {"message", "type", "param", "code"}}); a 500 says nothing more.

Security defaults (ROADMAP P1): a bearer key is required unless the server was started with --insecure-local on a
loopback address; keys are compared in constant time; request bodies are bounded (read before the app sees them);
requests are rate-limited per client (bounded state); X-Forwarded-For is honoured only from a configured trusted
proxy; a client that stops reading a stream has its generation stopped once its buffer is full; a disconnect stops
generation at the next token. Sampling (ROADMAP P2): temperature, top_p, top_k, min_p, repetition / presence /
frequency penalties, logit_bias, seed, max_tokens, stop, n (sequential choices), logprobs; the model's
generation_config defaults apply unless the request sets them; the steps' order is native/sampling.h's. Other OpenAI
options and message fields are refused with 400 until implemented (P5: tools, response_format, names, developer
messages; best_of, echo, suffix), never silently ignored or rewritten.

Single-slot serving passed ROADMAP P7's hardening gate (tools/hardening_gate.py, reports/hardening/); it is rerun after P3 / P6.
"""
import asyncio
import hmac
import json
import logging
import os
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.exceptions import HTTPException as StarletteHTTPException

from serving.textstream import IncrementalDetokenizer, StopMatcher

log = logging.getLogger("carthage.serve")
MAX_STOPS, MAX_STOP_CHARS = 8, 256
ROUTES = ("/v1/chat/completions", "/v1/completions", "/v1/models", "/healthz", "/metrics")


class Backend(Protocol):
    """The engine side: runtime.native_dense.NativeDense satisfies it."""
    max_len: int
    vocab: int

    def stream(self, ids: List[int], max_new: int, stop_ids: List[int] = ..., temperature: float = ...,
               top_p: float = ..., seed: int = ..., on_token: Callable[[int], bool] = ..., *,
               prediction: Optional[List[int]] = ...) -> Tuple[int, Dict[str, Any]]:
        ...

    def stream_ex(self, ids: List[int], max_new: int, stop_ids: List[int] = ..., temperature: float = ...,
                  top_p: float = ..., top_k: int = ..., min_p: float = ..., repetition_penalty: float = ...,
                  presence_penalty: float = ..., frequency_penalty: float = ..., logit_bias: Optional[Dict[int, float]] = ...,
                  seed: int = ..., top_logprobs: int = ...,
                  on_token: Callable[[int, float, List[Tuple[int, float]]], bool] = ...) -> Tuple[int, Dict[str, Any]]:
        ...


class Tokenizer(Protocol):
    """runtime.native_tokenizer.NativeTokenizer satisfies it."""
    vocab_size: int

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]: ...
    def chat_ids(self, messages: List[Dict[str, Any]], tools: Any = None, add_generation_prompt: bool = True,
                 **kwargs: Any) -> List[int]: ...
    def token_bytes(self, token_id: int) -> bytes: ...
    def is_special(self, token_id: int) -> bool: ...


@dataclass
class ServerConfig:
    model_id: str
    api_key: Optional[str]                  # None only with insecure_local on a loopback address (checked by the CLI)
    stop_ids: List[int]                     # the model's end-of-generation ids (generation_config eos_token_id)
    defaults: Dict[str, float] = field(default_factory=dict)  # generation_config: temperature, top_p, top_k, min_p,
    #                                                           repetition_penalty
    max_n: int = 8
    max_tokens_cap: int = 4096
    max_queue: int = 8                      # requests waiting while one runs (0: one at a time, no waiting)
    max_body_bytes: int = 1 << 20
    max_messages: int = 256
    rate_per_minute: int = 120              # per client; 0 = unlimited
    rate_clients: int = 10000               # clients the rate limiter remembers (least recently seen evicted)
    trusted_proxies: Tuple[str, ...] = ()
    retry_after_s: int = 2
    stream_buffer_bytes: int = 1 << 20      # text a streaming client may leave unread before its generation stops


class APIError(Exception):
    def __init__(self, status: int, message: str, type_: str = "invalid_request_error", param: Optional[str] = None,
                 code: Optional[str] = None, headers: Optional[Dict[str, str]] = None):
        super().__init__(message)
        self.status, self.message, self.type, self.param, self.code, self.headers = status, message, type_, param, code, headers


def _err_body(message: str, type_: str, param: Optional[str] = None, code: Optional[str] = None) -> Dict:
    return {"error": {"message": message, "type": type_, "param": param, "code": code}}


# ---- request schemas (unknown fields are refused: a silently ignored option would change what the client gets)

# Unions are written with | (types.UnionType): typing.Union objects are cached by equality, which ignores member order,
# so Union[str, List[str]] can come back as an earlier Union[List[str], str] from another module - and pydantic's error
# locations follow the member order, which must match carthage-server's.
class Part(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)  # JSON types only, as carthage-server (no "0.5" -> 0.5)
    type: str
    text: Optional[str] = None


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)  # JSON types only, as carthage-server (no "0.5" -> 0.5)
    role: str
    content: str | list[Part]
    name: Optional[str] = None

    @field_validator("role")
    @classmethod
    def _role(cls, v):
        if v not in ("system", "user", "assistant"):
            raise ValueError("role must be system, user or assistant (developer and tool messages: ROADMAP P5)")
        return v

    @field_validator("name")
    @classmethod
    def _name(cls, v):
        if v is not None:
            raise ValueError("message names are not supported yet (ROADMAP P5)")
        return v

    def as_template(self) -> Dict[str, Any]:
        if isinstance(self.content, str):
            text = self.content
        else:
            if any(p.type != "text" or p.text is None for p in self.content):
                raise APIError(400, "only text content parts are supported", param="messages")
            text = "".join(p.text or "" for p in self.content)
        return {"role": self.role, "content": text}


UNSUPPORTED = {  # option: (value meaning "not used", where it lands)
    "best_of": (None, "later"), "echo": (False, "later"), "suffix": (None, "later"), "tools": (None, "P5"),
    "tool_choice": (None, "P5"), "functions": (None, "P5"), "function_call": (None, "P5"),
    "response_format": (None, "P5"), "parallel_tool_calls": (None, "P5"),
}


class Sampling(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)  # JSON types only, as carthage-server (no "0.5" -> 0.5)
    model: str
    max_tokens: Optional[int] = Field(None, ge=1)
    max_completion_tokens: Optional[int] = Field(None, ge=1)
    temperature: Optional[float] = Field(None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(None, gt=0.0, le=1.0)
    seed: Optional[int] = Field(None, ge=0, lt=2**63)
    stop: str | list[str] | None = None
    stream: bool = False
    stream_options: Optional[Dict[str, bool]] = None
    n: int = Field(1, ge=1)
    user: Optional[str] = None  # OpenAI's caller identifier: changes nothing generated
    top_k: Optional[int] = Field(None, ge=0)
    min_p: Optional[float] = Field(None, ge=0.0, le=1.0)
    repetition_penalty: Optional[float] = Field(None, ge=0.01, le=100.0)  # a float, finite after scaling any logit
    presence_penalty: Optional[float] = Field(None, ge=-2.0, le=2.0)
    frequency_penalty: Optional[float] = Field(None, ge=-2.0, le=2.0)
    logit_bias: Optional[Dict[str, float]] = None
    logprobs: bool | int | None = None
    top_logprobs: Optional[int] = Field(None, ge=0, le=20)
    # X5 predicted output (OpenAI's `prediction`): {"type": "content", "content": str | [{"type": "text", "text": str}]}
    prediction: Optional[Dict[str, Any]] = None
    # options not implemented: accepted by the schema so the refusal can name them (see UNSUPPORTED)
    best_of: Optional[int] = None
    echo: Optional[bool] = False
    suffix: Optional[str] = None
    tools: Optional[List[Any]] = None
    tool_choice: Optional[Any] = None
    functions: Optional[List[Any]] = None
    function_call: Optional[Any] = None
    response_format: Optional[Any] = None
    parallel_tool_calls: Optional[bool] = None

    @field_validator("temperature")
    @classmethod
    def _temperature(cls, v):
        if v is not None and 0.0 < v < 1e-3:  # a near-zero temperature overflows the softmax
            raise ValueError("temperature must be 0 (greedy) or >= 0.001")
        return v

    def check_supported(self) -> None:
        for k, (unused, item) in UNSUPPORTED.items():
            v = getattr(self, k)
            if v is not None and v != unused and not (k == "logprobs" and v is False):
                raise APIError(400, f"{k} is not supported by this server yet (ROADMAP {item})", param=k)
        if self.logit_bias is not None:
            if len(self.logit_bias) > 300:
                raise APIError(400, "logit_bias: at most 300 tokens", param="logit_bias")
            for k, v in self.logit_bias.items():
                if not (k.isascii() and k.isdigit()) or not -100.0 <= v <= 100.0:
                    raise APIError(400, "logit_bias maps token ids (digits) to values in [-100, 100]", param="logit_bias")
        if self.max_tokens is not None and self.max_completion_tokens is not None and self.max_tokens != self.max_completion_tokens:
            raise APIError(400, "max_tokens and max_completion_tokens disagree", param="max_tokens")
        if self.stream_options and (set(self.stream_options) - {"include_usage"}):
            raise APIError(400, "stream_options supports include_usage only", param="stream_options")
        if self.stream_options and not self.stream:
            raise APIError(400, "stream_options requires stream=true", param="stream_options")

    def prediction_text(self) -> Optional[str]:
        """The predicted output's text, or None. Exact drafts only: generated tokens never change. Refused with tools /
        functions (as OpenAI's predicted outputs) and with n > 1; used by greedy requests on the plain path, ignored
        (with no effect on the output) by sampled or shaped ones."""
        p = self.prediction
        if p is None:
            return None
        if any(getattr(self, k) is not None for k in ("tools", "tool_choice", "functions", "function_call")):
            raise APIError(400, "prediction is not supported together with tools or functions", param="prediction")
        if self.n != 1:
            raise APIError(400, "prediction requires n=1", param="prediction")
        if set(p) != {"type", "content"} or p.get("type") != "content":
            raise APIError(400, 'prediction must be {"type": "content", "content": ...}', param="prediction")
        c = p["content"]
        if isinstance(c, list) and all(isinstance(x, dict) and x.get("type") == "text" and isinstance(x.get("text"), str)
                                       and set(x) == {"type", "text"} for x in c):
            c = "".join(x["text"] for x in c)
        if not isinstance(c, str):
            raise APIError(400, "prediction content is a string or a list of text parts", param="prediction")
        return c

    def stops(self) -> List[str]:
        s = [self.stop] if isinstance(self.stop, str) else list(self.stop or [])
        if len(s) > MAX_STOPS or any(not x or len(x) > MAX_STOP_CHARS for x in s):
            raise APIError(400, f"stop: 1..{MAX_STOPS} strings of 1..{MAX_STOP_CHARS} characters", param="stop")
        return s


class ChatRequest(Sampling):
    messages: List[Message]
    chat_template_kwargs: dict[str, bool | int | float | str] | None = None  # e.g. {"enable_thinking": false}

    def top_logprobs_n(self) -> int:
        """-1 = no logprobs; chat: logprobs is a bool, top_logprobs (0..20) needs it."""
        if self.logprobs is not None and not isinstance(self.logprobs, bool):
            raise APIError(400, "logprobs is a boolean for chat completions", param="logprobs")
        if self.top_logprobs is not None and not self.logprobs:
            raise APIError(400, "top_logprobs requires logprobs=true", param="top_logprobs")
        return (self.top_logprobs or 0) if self.logprobs else -1


class CompletionRequest(Sampling):
    prompt: str

    def top_logprobs_n(self) -> int:
        """-1 = no logprobs; completions: logprobs is the number of alternatives (0..5)."""
        if self.top_logprobs is not None:
            raise APIError(400, "top_logprobs is a chat option; completions use logprobs=N", param="top_logprobs")
        if self.logprobs is None or self.logprobs is False:
            return -1
        if isinstance(self.logprobs, bool) or not 0 <= self.logprobs <= 5:
            raise APIError(400, "logprobs must be an integer in [0, 5] for completions", param="logprobs")
        return int(self.logprobs)


# ---- the server

@dataclass
class _Result:
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str
    ttft_s: float
    seconds: float
    overflow: bool = False  # a streaming client stopped reading and its buffer filled
    logprobs: Optional[List[Tuple[int, float, List[Tuple[int, float]]]]] = None  # (token, logprob, top) per token


class Server:
    def __init__(self, cfg: ServerConfig, backend: Backend, tok: Tokenizer):
        self.cfg, self.backend, self.tok = cfg, backend, tok
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="engine")  # the engine is single-threaded
        self.slot = asyncio.Lock()
        self.admitted = 0  # running + waiting requests (reserved on the event loop, so check-and-add is atomic)
        self.rates: "OrderedDict[str, List[float]]" = OrderedDict()
        self.rate_lock = threading.Lock()
        reg = self.registry = CollectorRegistry()
        self.m_requests = Counter("carthage_requests", "HTTP requests", ["endpoint", "status"], registry=reg)
        self.m_tokens = Counter("carthage_generated_tokens", "generated tokens", registry=reg)
        self.m_prompt = Counter("carthage_prompt_tokens", "prompt tokens", registry=reg)
        self.m_ttft = Histogram("carthage_ttft_seconds", "time to first token", registry=reg,
                                buckets=(0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30))
        self.m_admitted = Gauge("carthage_admitted", "requests running or waiting for the engine", registry=reg)

    # ---- policy

    def client(self, request: Request) -> str:
        peer = request.client.host if request.client else "?"
        if peer in self.cfg.trusted_proxies:
            xff = request.headers.get("x-forwarded-for", "")
            hops = [h.strip() for h in xff.split(",") if h.strip()]
            if hops:
                return hops[-1]  # the address the trusted proxy saw
        return peer

    def authorize(self, request: Request) -> None:
        if self.cfg.api_key is None:
            return
        got = request.headers.get("authorization", "")
        if not hmac.compare_digest(got.encode(), f"Bearer {self.cfg.api_key}".encode()):
            raise APIError(401, "invalid or missing API key", "authentication_error", code="invalid_api_key")

    def rate_limit(self, who: str) -> None:
        if self.cfg.rate_per_minute <= 0:
            return
        now = time.monotonic()
        with self.rate_lock:
            q = [t for t in self.rates.pop(who, []) if now - t < 60.0]
            limited = len(q) >= self.cfg.rate_per_minute
            if not limited:
                q.append(now)
            self.rates[who] = q  # most recently seen last
            while len(self.rates) > self.cfg.rate_clients:  # hard bound: forget the least recently seen client
                self.rates.popitem(last=False)
            if limited:
                raise APIError(429, "rate limit exceeded", "rate_limit_error",
                               headers={"Retry-After": str(max(1, int(60 - (now - q[0])) + 1))})

    def admit(self) -> None:
        """Reserves a place (running or waiting) or raises 429; the caller must release() exactly once."""
        if self.admitted >= 1 + self.cfg.max_queue:
            raise APIError(429, "the server is busy; retry later", "rate_limit_error",
                           headers={"Retry-After": str(self.cfg.retry_after_s)})
        self.admitted += 1
        self.m_admitted.set(self.admitted)

    def release(self) -> None:
        self.admitted -= 1
        self.m_admitted.set(self.admitted)

    # ---- request -> prompt ids and parameters

    def prepare(self, req: Sampling, ids: List[int]) -> Dict[str, Any]:
        if not ids:
            raise APIError(400, "the prompt is empty", param="prompt")
        V = self.backend.vocab
        if max(ids) >= V or min(ids) < 0:
            raise APIError(400, f"the prompt has token ids outside the model's {V}-token vocabulary", param="prompt")
        room = self.backend.max_len - len(ids)
        if room < 1:
            raise APIError(400, f"the prompt is {len(ids)} tokens; the context limit is {self.backend.max_len}",
                           param="messages", code="context_length_exceeded")
        want = req.max_completion_tokens or req.max_tokens
        if want is not None and want > room:
            raise APIError(400, f"max_tokens {want} + the {len(ids)}-token prompt exceed the {self.backend.max_len}-token "
                           "context", param="max_tokens", code="context_length_exceeded")
        max_new = min(want or self.cfg.max_tokens_cap, room, self.cfg.max_tokens_cap)
        d = self.cfg.defaults

        def pick(name: str, default: float) -> float:
            v = getattr(req, name)
            return float(v) if v is not None else float(d.get(name, default))
        bias = {}
        for k, v in (req.logit_bias or {}).items():
            if int(k) >= V:
                raise APIError(400, f"logit_bias token {k} is outside the {V}-token vocabulary", param="logit_bias")
            bias[int(k)] = float(v)
        if req.n > self.cfg.max_n:
            raise APIError(400, f"n must be at most {self.cfg.max_n}", param="n")
        seed = req.seed if req.seed is not None else int.from_bytes(os.urandom(8), "little") & (2**63 - 1)
        ptext = req.prediction_text()
        pred = self.tok.encode(ptext, add_special_tokens=False) if ptext else []
        if len(pred) > self.backend.max_len:
            raise APIError(400, f"prediction is {len(pred)} tokens; the context limit is {self.backend.max_len}",
                           param="prediction")
        return {"ids": ids, "max_new": max_new, "seed": seed, "stops": req.stops(), "n": req.n, "prediction": pred,
                "top_logprobs": req.top_logprobs_n(),  # type: ignore[attr-defined]  (both request kinds define it)
                "sampling": {"temperature": float(pick("temperature", 1.0)), "top_p": float(pick("top_p", 1.0)),
                             # top_k >= the vocabulary keeps every token: no cut (and no c_int overflow)
                             "top_k": 0 if pick("top_k", 0) >= V else int(pick("top_k", 0)),
                             "min_p": float(pick("min_p", 0.0)),
                             "repetition_penalty": float(pick("repetition_penalty", 1.0)),
                             "presence_penalty": float(pick("presence_penalty", 0.0)),
                             "frequency_penalty": float(pick("frequency_penalty", 0.0)), "logit_bias": bias}}

    # ---- running an admitted request

    async def run(self, params: Dict[str, Any], on_text: Optional[Callable[[str, List[Any]], bool]],
                  stopped: Callable[[], bool]) -> _Result:
        """Waits for the engine, then runs the request on the engine thread. on_text (event-loop side is not needed:
        it is called on the engine thread) returns False to stop generation."""
        cancel = {"v": False}
        async with self.slot:
            loop = asyncio.get_running_loop()
            fut = loop.run_in_executor(self.pool, self._generate, params, on_text, lambda: cancel["v"] or stopped())
            try:
                return await asyncio.shield(fut)
            except asyncio.CancelledError:
                # the engine thread cannot be interrupted: ask it to stop, and keep the slot (and so the caller's
                # admission) until it really has, so cancelled requests never pile work beyond the queue bound
                cancel["v"] = True
                while not fut.done():
                    try:
                        await asyncio.wait({fut})
                    except asyncio.CancelledError:
                        continue
                raise

    def _generate(self, params, on_text, stopped) -> _Result:
        detok = IncrementalDetokenizer(self.tok.token_bytes, self.tok.is_special)
        stops = StopMatcher(params["stops"])
        parts: List[str] = []
        state = {"stop": False, "first": None, "overflow": False, "sent": 0, "out_bytes": 0}
        lps: List[Tuple[int, float, List[Tuple[int, float]]]] = []
        ends: List[int] = []  # per logprob entry: the byte offset in the output where its token's text ends
        t0 = time.perf_counter()

        def emit(text: str, final: bool = False) -> None:
            """on_text(text, the logprob entries of the tokens whose text is now out) on the engine thread; a token
            whose text is still held back (a possible stop string) waits, and one inside a stop string never goes."""
            state["out_bytes"] += len(text.encode("utf-8"))
            k = state["sent"]
            while k < len(lps) and (final or ends[k] <= state["out_bytes"]):
                k += 1
            new = lps[state["sent"]:k]
            state["sent"] = k
            if text:
                parts.append(text)
            if (text or new) and on_text is not None and not on_text(text, new):
                state["overflow"] = True

        def on_token(token: int) -> bool:
            if state["first"] is None:
                state["first"] = time.perf_counter() - t0
            out, hit = stops.feed(detok.add(token))
            emit(out)
            if hit:
                state["stop"] = True
                return False
            return not (state["overflow"] or stopped())

        sp = params["sampling"]
        greedy = sp["temperature"] <= 0.0
        plain = (params["top_logprobs"] < 0 and not sp["logit_bias"] and sp["repetition_penalty"] == 1.0 and
                 sp["presence_penalty"] == 0.0 and sp["frequency_penalty"] == 0.0 and
                 (greedy or (sp["top_k"] == 0 and sp["min_p"] == 0.0)))
        if plain:  # the certified path (speculation-capable): temperature / top_p only
            kw = {"prediction": params["prediction"]} if greedy and params.get("prediction") else {}
            n, stats = self.backend.stream(params["ids"], params["max_new"], stop_ids=self.cfg.stop_ids,
                                           temperature=sp["temperature"], top_p=sp["top_p"], seed=params["seed"],
                                           on_token=on_token, **kw)
        else:
            def on_token_ex(token: int, lp: float, top: List[Tuple[int, float]]) -> bool:
                if params["top_logprobs"] >= 0:
                    lps.append((token, lp, top))
                    size = 0 if self.tok.is_special(token) else len(self.tok.token_bytes(token))
                    ends.append((ends[-1] if ends else 0) + size)
                return on_token(token)
            n, stats = self.backend.stream_ex(params["ids"], params["max_new"], stop_ids=self.cfg.stop_ids,
                                              seed=params["seed"], top_logprobs=params["top_logprobs"],
                                              on_token=on_token_ex, **sp)
        if not state["stop"]:  # text held back as a possible stop-string start, and an unfinished UTF-8 tail
            out, hit = stops.feed(detok.flush())
            emit(out)
            if hit:
                state["stop"] = True
            else:
                emit(stops.flush())
        if not state["stop"]:
            emit("", final=True)  # every token's text is out: the rest of the entries go too
        del lps[state["sent"]:]  # a stop string's tokens are not part of the answer
        finish = "stop" if state["stop"] or stats.get("finish") == "stop" else "length"
        self.m_tokens.inc(n)
        if params.get("choice", 0) == 0:  # the prompt once per request, not per choice
            self.m_prompt.inc(len(params["ids"]))
        if state["first"] is not None:
            self.m_ttft.observe(state["first"])
        return _Result("".join(parts), len(params["ids"]), n, finish, state["first"] or 0.0, time.perf_counter() - t0,
                       state["overflow"], lps if params["top_logprobs"] >= 0 else None)


def _sse(obj: Dict) -> str:
    return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"


async def _watch_disconnect(request: Request, flag: Dict[str, bool]) -> None:
    """Sets flag["gone"] the moment the client disconnects (the body was read already: the next ASGI message is the
    disconnect)."""
    while True:
        message = await request.receive()
        if message["type"] == "http.disconnect":
            flag["gone"] = True
            return


def create_app(cfg: ServerConfig, backend: Backend, tok: Tokenizer) -> "Guard":
    srv = Server(cfg, backend, tok)
    app = FastAPI(title="Carthage", version="p1", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.server = srv

    @app.exception_handler(APIError)
    async def api_error(_: Request, e: APIError):
        return JSONResponse(_err_body(e.message, e.type, e.param, e.code), status_code=e.status, headers=e.headers)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, e: RequestValidationError):
        first = e.errors()[0] if e.errors() else {}
        loc = ".".join(str(x) for x in first.get("loc", ())[1:]) or None
        return JSONResponse(_err_body(f"{loc}: {first.get('msg', 'invalid request')}" if loc else "invalid request",
                                      "invalid_request_error", loc), status_code=400)

    @app.exception_handler(StarletteHTTPException)  # router 404 / 405 included
    async def http_error(_: Request, e: StarletteHTTPException):
        return JSONResponse(_err_body(str(e.detail), "invalid_request_error"), status_code=e.status_code)

    @app.exception_handler(Exception)
    async def internal(_: Request, e: Exception):
        log.exception("internal error", exc_info=e)
        return JSONResponse(_err_body("internal server error", "server_error"), status_code=500)

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    @app.get("/metrics")
    async def metrics():
        return PlainTextResponse(generate_latest(srv.registry).decode(), media_type="text/plain; version=0.0.4")

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": cfg.model_id, "object": "model", "created": 0, "owned_by": "carthage",
                                            "context_length": backend.max_len}]}

    def check_model(req: Sampling) -> None:
        if req.model != cfg.model_id:
            raise APIError(404, f"model {req.model!r} does not exist; this server serves {cfg.model_id!r}",
                           param="model", code="model_not_found")

    def tok_text(t: int) -> str:
        return tok.token_bytes(t).decode("utf-8", errors="replace")

    def chat_logprobs(entries) -> Dict[str, Any]:
        def one(t: int, lp: float) -> Dict[str, Any]:
            return {"token": tok_text(t), "logprob": lp, "bytes": list(tok.token_bytes(t))}
        return {"content": [dict(one(t, lp), top_logprobs=[one(a, b) for a, b in top]) for t, lp, top in entries]}

    def text_logprobs(entries, offset: int = 0) -> Dict[str, Any]:
        toks, offs = [], []
        for t, _, _ in entries:
            offs.append(offset)
            toks.append(tok_text(t))
            offset += len(toks[-1])
        return {"tokens": toks, "token_logprobs": [lp for _, lp, _ in entries],
                "top_logprobs": [{tok_text(a): b for a, b in top} for _, _, top in entries], "text_offset": offs}

    async def respond(request: Request, req: Sampling, kind: str, tokenize: Callable[[], List[int]]):
        """Admission first (before tokenizing and before any 200), then prompt ids, then the generation; n choices run
        one after another on the one place (choice i uses seed + i)."""
        check_model(req)
        srv.admit()
        handed_over = False
        try:
            try:
                ids = await asyncio.to_thread(tokenize)
            except APIError:
                raise
            except (ValueError, UnicodeEncodeError) as e:  # a refused template / text
                raise APIError(400, str(e), param="messages" if kind == "chat" else "prompt") from None
            params = srv.prepare(req, ids)
            choices = [dict(params, seed=params["seed"] + i, choice=i) for i in range(params["n"])]  # seed: fits u64
            rid = ("chatcmpl-" if kind == "chat" else "cmpl-") + uuid.uuid4().hex[:24]
            created = int(time.time())
            obj = "chat.completion.chunk" if kind == "chat" else "text_completion"
            flag = {"gone": False}
            watcher = asyncio.ensure_future(_watch_disconnect(request, flag))
            want_lp = params["top_logprobs"] >= 0

            def usage(rs: List[_Result]) -> Dict[str, int]:
                done = sum(r.completion_tokens for r in rs)
                return {"prompt_tokens": len(ids), "completion_tokens": done, "total_tokens": len(ids) + done}

            if not req.stream:
                rs: List[_Result] = []
                try:
                    for c in choices:
                        rs.append(await srv.run(c, None, lambda: flag["gone"]))
                        if flag["gone"]:
                            break
                finally:
                    watcher.cancel()
                out = []
                for i, r in enumerate(rs):
                    if kind == "chat":
                        out.append({"index": i, "message": {"role": "assistant", "content": r.text},
                                    "logprobs": chat_logprobs(r.logprobs) if want_lp else None,
                                    "finish_reason": r.finish_reason})
                    else:
                        out.append({"index": i, "text": r.text, "finish_reason": r.finish_reason,
                                    "logprobs": text_logprobs(r.logprobs) if want_lp else None})
                return {"id": rid, "object": "chat.completion" if kind == "chat" else "text_completion",
                        "created": created, "model": cfg.model_id, "choices": out, "usage": usage(rs)}

            include_usage = bool(req.stream_options and req.stream_options.get("include_usage"))
            loop = asyncio.get_running_loop()
            q: asyncio.Queue = asyncio.Queue()
            buffered = {"bytes": 0}
            buf_lock = threading.Lock()

            def on_text_for(index: int):
                def on_text(text: str, entries) -> bool:  # engine thread: False = the client is not reading; stop
                    # the serialized size: each entry and alternative carries its token text and byte list
                    size = len(text.encode("utf-8")) + sum(
                        96 + 6 * len(tok.token_bytes(t)) + sum(96 + 6 * len(tok.token_bytes(a)) for a, _ in top)
                        for t, _, top in entries)
                    with buf_lock:
                        if buffered["bytes"] + size > cfg.stream_buffer_bytes:
                            return False
                        buffered["bytes"] += size
                    loop.call_soon_threadsafe(q.put_nowait, (index, text, entries, size))
                    return True
                return on_text

            def chunk(index: int, text: Optional[str], finish: Optional[str], entries=None, role: bool = False,
                      offset: int = 0) -> Dict:
                if kind == "chat":
                    delta = {"role": "assistant", "content": ""} if role else ({"content": text} if text else {})
                    c = {"index": index, "delta": delta, "finish_reason": finish}
                    if want_lp and not role:
                        c["logprobs"] = chat_logprobs(entries or [])
                else:
                    c = {"index": index, "text": text or "", "finish_reason": finish,
                         "logprobs": text_logprobs(entries or [], offset) if want_lp else None}
                out = {"id": rid, "object": obj, "created": created, "model": cfg.model_id, "choices": [c]}
                if include_usage:
                    out["usage"] = None
                return out

            async def run_all():
                rs = []
                for i, c in enumerate(choices):
                    rs.append(await srv.run(c, on_text_for(i), lambda: flag["gone"]))
                    loop.call_soon_threadsafe(q.put_nowait, (i, None, None, 0))  # choice i finished
                    if flag["gone"] or rs[-1].overflow:
                        break
                return rs

            task = asyncio.ensure_future(run_all())

            def engine_done(_):  # the place frees when the engine does, whether or not the stream is ever read
                watcher.cancel()
                srv.release()
            task.add_done_callback(engine_done)
            handed_over = True  # from here engine_done releases the admission

            async def events():
                try:
                    started = set()
                    offsets: Dict[int, int] = {}
                    while not (task.done() and q.empty()):
                        getter = asyncio.ensure_future(q.get())
                        await asyncio.wait({getter, task}, return_when=asyncio.FIRST_COMPLETED)
                        if not getter.done():
                            getter.cancel()
                            continue
                        index, text, entries, size = getter.result()
                        with buf_lock:
                            buffered["bytes"] -= size
                        if kind == "chat" and index not in started:
                            started.add(index)
                            yield _sse(chunk(index, None, None, role=True))
                        if text is None:  # a choice finished (its final chunk follows all choices' text)
                            continue
                        yield _sse(chunk(index, text, None, entries, offset=offsets.get(index, 0)))
                        offsets[index] = offsets.get(index, 0) + len(text)
                    try:
                        rs = task.result()
                    except Exception:  # noqa: BLE001 - the 200 has been sent: the failure goes in-band
                        log.exception("generation failed")
                        yield _sse(_err_body("generation failed", "server_error"))
                        yield "data: [DONE]\n\n"
                        return
                    if any(r.overflow for r in rs):
                        yield _sse(_err_body("the client did not read the stream; generation stopped", "server_error"))
                        yield "data: [DONE]\n\n"
                        return
                    for i, r in enumerate(rs):
                        if kind == "chat" and i not in started:  # a choice that produced no text still opens
                            yield _sse(chunk(i, None, None, role=True))
                        yield _sse(chunk(i, None, r.finish_reason))
                    if include_usage:
                        yield _sse({"id": rid, "object": obj, "created": created, "model": cfg.model_id,
                                    "choices": [], "usage": usage(rs)})
                    yield "data: [DONE]\n\n"
                finally:
                    flag["gone"] = True  # a client that went away mid-stream stops the engine

            return StreamingResponse(events(), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        finally:
            if not handed_over:
                srv.release()

    @app.post("/v1/chat/completions")
    async def chat(req: ChatRequest, request: Request):
        req.check_supported()
        if not req.messages or len(req.messages) > cfg.max_messages:
            raise APIError(400, f"messages must hold 1..{cfg.max_messages} entries", param="messages")
        msgs = [m.as_template() for m in req.messages]
        kw = dict(req.chat_template_kwargs or {})
        for k in ("messages", "tools", "add_generation_prompt"):
            if k in kw:
                raise APIError(400, f"chat_template_kwargs may not set {k}", param="chat_template_kwargs")
        return await respond(request, req, "chat", lambda: tok.chat_ids(msgs, None, True, **kw))

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest, request: Request):
        req.check_supported()
        return await respond(request, req, "text", lambda: tok.encode(req.prompt, True))

    return Guard(app, srv)


class Guard:
    """Pure ASGI middleware in front of the app: the request body is read in full first (bounded, Content-Length or
    not) and replayed to the app; bearer auth; the per-client rate limit; the request counter (known routes only, so
    arbitrary paths cannot grow the metrics). Errors are OpenAI-shaped JSON."""

    def __init__(self, app, srv: Server):
        self.app, self.srv = app, srv
        self.state = app.state

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request = Request(scope)
        path = scope.get("path", "")
        label = path if path in ROUTES else "other"
        status = {"code": 500}

        async def counted_send(message):
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
            await send(message)

        async def reply(e: APIError):
            body = json.dumps(_err_body(e.message, e.type, e.param, e.code)).encode()
            headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
            headers += [(k.lower().encode(), v.encode()) for k, v in (e.headers or {}).items()]
            await counted_send({"type": "http.response.start", "status": e.status, "headers": headers})
            await send({"type": "http.response.body", "body": body})

        limit = self.srv.cfg.max_body_bytes
        try:
            # the header budget of carthage-server, also for ASGI hosts other than tools/serve.py (serving/http_head.py bounds the raw head)
            if sum(len(k) + len(v) + 4 for k, v in scope.get("headers", ())) > 16384 or len(scope.get("headers", ())) > 100:
                raise APIError(431, "request headers too large")
            cl = request.headers.get("content-length")
            if cl is not None and (not cl.isdigit() or int(cl) > limit):
                raise APIError(413, f"request body over {limit} bytes")
            if path != "/healthz":  # health needs no key (load balancers) but is rate-limited like everything else
                self.srv.authorize(request)
            self.srv.rate_limit(self.srv.client(request))
            chunks: List[bytes] = []
            size = 0
            disconnected = False
            while True:  # the whole body now: the app never sees an oversized one
                message = await receive()
                if message["type"] == "http.disconnect":
                    disconnected = True
                    break
                part = message.get("body", b"")
                size += len(part)
                if size > limit:
                    raise APIError(413, f"request body over {limit} bytes")
                chunks.append(part)
                if not message.get("more_body", False):
                    break
            body = b"".join(chunks)
        except APIError as e:
            await reply(e)
            self.srv.m_requests.labels(label, str(status["code"])).inc()
            return
        if disconnected:
            return
        replayed = {"done": False}

        async def replay():
            if not replayed["done"]:
                replayed["done"] = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()  # afterwards: the client's disconnect

        await self.app(scope, replay, counted_send)
        self.srv.m_requests.labels(label, str(status["code"])).inc()
