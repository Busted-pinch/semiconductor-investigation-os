"""llm_client.py -- one file: a provider-agnostic interface for LLM conversations.

STUDY GUIDE — WHAT THIS FILE ADDS & WHY WE BUILT IT OURSELVES:
- Motive 1 (No vendor lock-in): Different AI companies (Anthropic Claude, xAI Grok, or a
  private AI server running inside a chip factory) accept messages in different formats.
  If our agent code spoke directly to Claude, switching to Grok or a local server would
  force us to rewrite our agents. This file translates one standard message format into
  whichever AI service we pick.
- Motive 2 (Why no LangChain / CrewAI): Third-party frameworks add thousands of hidden
  files, change frequently, and make it hard to enforce strict JSON output rules. Writing
  this clean 1-file client gives us 100% control over retries, cost tracking, tool calls,
  and safety checks.
- Motive 3 (Offline testing): Includes a `mock` mode that returns pre-set test answers
  without using the internet or spending money during automated testing.

    from llm_client import LLMClient
    client = LLMClient("mock")
    r = client.chat("Why would chamber pressure drift?")
    print(r.text, r.usage, r.cost_usd)

Contents (top to bottom):
    1. MODELS         per-model settings (endpoint, price, capabilities)
    2. Types          standard Message / ToolSpec / LLMResponse (the shared language)
    3. Conversation   history, truncation, JSON save/load
    4. Adapters       one translator per provider format (+ a mock for testing)
    5. Tracing        OpenTelemetry spans with OpenInference attributes (for Arize Phoenix)
    6. LLMClient      ties it together: history, retries, capability checks, cost

Needs: pip install opentelemetry-api   (+ `openai` and/or `anthropic` only if you use those adapters)
The library only creates spans; configure the exporter (Phoenix / OTLP) in your own startup code.
"""
from __future__ import annotations

import asyncio
import base64
import json
import mimetypes
import os
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Optional, Union

from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

# =============================================================================
# 1. MODEL SETTINGS  -- edit this, or pass your own dict as LLMClient(models=...)
#    Prices are USD per 1M tokens. The 0.0 values are PLACEHOLDERS: fill in real prices.
#    Values can come from environment variables so Terraform can set them per cloud.
# =============================================================================

MODELS: dict[str, dict[str, Any]] = {
    "grok": {
        "adapter": "openai_compatible",
        "model_id": os.environ.get("XAI_MODEL", "grok-model-name"),
        "base_url": "https://api.x.ai/v1",
        "api_key_env": "XAI_API_KEY",           # NAME of the env var, not the key
        "price_per_1m_input": 0.0,
        "price_per_1m_output": 0.0,
        "supports_images": True, "supports_tools": True, "supports_json_schema": True,
    },
    "claude": {
        "adapter": "anthropic",
        "model_id": os.environ.get("ANTHROPIC_MODEL", "claude-model-name"),
        "api_key_env": "ANTHROPIC_API_KEY",
        "price_per_1m_input": 0.0,
        "price_per_1m_output": 0.0,
        "price_per_1m_cached_input": 0.0,
        "supports_images": True, "supports_tools": True,
    },
    # Self-hosted (vLLM / Ollama / TGI expose an OpenAI-compatible server)
    "selfhosted": {
        "adapter": "openai_compatible",
        "model_id": "my-llama",
        "base_url": os.environ.get("SELFHOSTED_URL", "http://localhost:8000/v1"),
        "price_per_1m_input": 0.0,              # GPU cost is not modelled in v1
        "price_per_1m_output": 0.0,
        "supports_tools": True,
    },
    # No network: use while building the synthetic data generator
    "mock": {
        "adapter": "mock", "model_id": "mock-1",
        "supports_images": True, "supports_tools": True, "supports_json_schema": True,
    },
}


@dataclass
class ModelConfig:
    name: str
    adapter: str
    model_id: str
    base_url: Optional[str] = None
    api_key_env: Optional[str] = None
    price_per_1m_input: float = 0.0
    price_per_1m_output: float = 0.0
    price_per_1m_cached_input: Optional[float] = None   # falls back to the input price
    supports_images: bool = False
    supports_tools: bool = False
    supports_json_schema: bool = False

    @property
    def api_key(self) -> Optional[str]:
        return os.environ.get(self.api_key_env) if self.api_key_env else None


def _load_models(models: dict[str, dict[str, Any]]) -> dict[str, ModelConfig]:
    return {n: ModelConfig(name=n, **{"model_id": n, **c}) for n, c in models.items()}


# =============================================================================
# 2. STANDARD TYPES  -- the one shape your code uses; adapters translate to/from it
#
# STUDY GUIDE — WHY WE DEFINE THESE DATA CONTAINERS:
# An AI conversation can contain plain text, wafer images, a request from the AI
# to run a Python function ("ToolCall"), and the Python function's answer ("ToolResult").
# Storing each piece in a strict container prevents mixing up formats across providers.
# =============================================================================

@dataclass
class TextPart:
    text: str
    type: Literal["text"] = "text"


@dataclass
class ImagePart:
    data: Optional[bytes] = None
    url: Optional[str] = None
    media_type: str = "image/png"
    type: Literal["image"] = "image"

    @classmethod
    def from_file(cls, path: Union[str, Path]) -> "ImagePart":
        path = Path(path)
        return cls(data=path.read_bytes(),
                   media_type=mimetypes.guess_type(path.name)[0] or "image/png")

    def b64(self) -> str:
        if self.data is None:
            raise ValueError("ImagePart is URL-based and has no bytes")
        return base64.b64encode(self.data).decode()


@dataclass
class ToolCall:
    """The model asking you to run a tool."""
    id: str
    name: str
    arguments: dict[str, Any]
    type: Literal["tool_call"] = "tool_call"


@dataclass
class ToolResult:
    """Your answer to a ToolCall."""
    tool_call_id: str
    content: str
    is_error: bool = False
    type: Literal["tool_result"] = "tool_result"


ContentPart = Union[TextPart, ImagePart, ToolCall, ToolResult]


@dataclass
class Message:
    role: Literal["system", "user", "assistant", "tool"]
    content: list[ContentPart] = field(default_factory=list)

    @classmethod
    def user(cls, text: str = "", images: Optional[list[ImagePart]] = None) -> "Message":
        parts: list[ContentPart] = [TextPart(text)] if text else []
        return cls("user", parts + list(images or []))

    @classmethod
    def system(cls, text: str) -> "Message":
        return cls("system", [TextPart(text)])

    @classmethod
    def assistant(cls, text: str = "", tool_calls: Optional[list[ToolCall]] = None) -> "Message":
        parts: list[ContentPart] = [TextPart(text)] if text else []
        return cls("assistant", parts + list(tool_calls or []))

    @classmethod
    def tool(cls, results: list[ToolResult]) -> "Message":
        return cls("tool", list(results))

    @property
    def text(self) -> str:
        return "".join(p.text for p in self.content if isinstance(p, TextPart))

    @property
    def tool_calls(self) -> list[ToolCall]:
        return [p for p in self.content if isinstance(p, ToolCall)]


@dataclass
class ToolSpec:
    """A tool the model may call. `parameters` is a JSON Schema object.
    Define a tool once; every adapter converts it to its provider's format."""
    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    estimated: bool = False     # True when the server returned no usage and we guessed


@dataclass
class LLMRequest:
    messages: list[Message]
    tools: list[ToolSpec] = field(default_factory=list)
    response_schema: Optional[dict[str, Any]] = None    # JSON Schema for structured output
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None


@dataclass
class LLMResponse:
    message: Message
    usage: Usage
    model: str
    finish_reason: Optional[str] = None
    cost_usd: Optional[float] = None
    latency_s: Optional[float] = None
    raw: Any = None

    @property
    def text(self) -> str:
        return self.message.text

    @property
    def tool_calls(self) -> list[ToolCall]:
        return self.message.tool_calls


# =============================================================================
# 3. CONVERSATION  -- history, truncation, JSON save/load
#
# STUDY GUIDE — WHY TRUNCATION (`max_messages`) MATTERS:
# Language models have a limit on how much text they can read at once, and they charge
# money per word ("token"). If a conversation gets too long, `Conversation.messages`
# keeps only the newest `max_messages` turns, while ALWAYS keeping the main `system`
# rules at the very top and never starting halfway through a tool's answer.
# =============================================================================

class Conversation:
    def __init__(self, system: Optional[str] = None, max_messages: Optional[int] = None):
        self.system = system
        self.max_messages = max_messages
        self._messages: list[Message] = []

    def add(self, message: Message) -> None:
        self._messages.append(message)

    @property
    def messages(self) -> list[Message]:
        """What gets sent to the model: system prompt + (possibly truncated) history."""
        history = self._messages
        if self.max_messages and len(history) > self.max_messages:
            history = history[-self.max_messages:]
            while history and history[0].role == "tool":    # don't start on an orphaned tool result
                history = history[1:]
        return ([Message.system(self.system)] if self.system else []) + list(history)

    def __len__(self) -> int:
        return len(self._messages)

    def to_json(self) -> str:
        def enc(m: Message) -> dict:
            parts = []
            for p in m.content:
                d = asdict(p)
                if isinstance(p, ImagePart) and p.data is not None:
                    d["data"] = p.b64()
                parts.append(d)
            return {"role": m.role, "content": parts}
        return json.dumps({"system": self.system, "max_messages": self.max_messages,
                           "messages": [enc(m) for m in self._messages]})

    @classmethod
    def from_json(cls, s: str) -> "Conversation":
        raw = json.loads(s)
        conv = cls(raw["system"], raw["max_messages"])
        for m in raw["messages"]:
            parts: list[ContentPart] = []
            for p in m["content"]:
                if p["type"] == "text":
                    parts.append(TextPart(p["text"]))
                elif p["type"] == "image":
                    data = base64.b64decode(p["data"]) if p.get("data") else None
                    parts.append(ImagePart(data, p.get("url"), p["media_type"]))
                elif p["type"] == "tool_call":
                    parts.append(ToolCall(p["id"], p["name"], p["arguments"]))
                elif p["type"] == "tool_result":
                    parts.append(ToolResult(p["tool_call_id"], p["content"], p["is_error"]))
            conv.add(Message(m["role"], parts))
        return conv


# =============================================================================
# 4. COST
# =============================================================================

def estimate_cost(usage: Usage, cfg: ModelConfig) -> float:
    """USD for one call: tokens x per-model price. Self-hosted models are 0 by default."""
    cached = usage.cached_input_tokens
    fresh = max(usage.input_tokens - cached, 0)
    cached_price = (cfg.price_per_1m_cached_input
                    if cfg.price_per_1m_cached_input is not None else cfg.price_per_1m_input)
    return (fresh * cfg.price_per_1m_input + cached * cached_price
            + usage.output_tokens * cfg.price_per_1m_output) / 1_000_000


def _rough_tokens(text: str) -> int:
    return max(1, len(text) // 4)       # fallback guess: ~4 characters per token


# =============================================================================
# 5. ADAPTERS  -- each one translates the standard types <-> one provider's format
# =============================================================================

class Adapter(ABC):
    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg

    @abstractmethod
    def send(self, request: LLMRequest) -> LLMResponse:
        """Translate request -> provider format, call the API, translate the reply back."""

    async def asend(self, request: LLMRequest) -> LLMResponse:
        return await asyncio.to_thread(self.send, request)      # override for native async


# ---- OpenAI-compatible (xAI, vLLM, Ollama, TGI, ...) ------------------------

def message_to_openai(msg: Message) -> list[dict[str, Any]]:
    if msg.role == "tool":      # OpenAI wants one message per tool result
        return [{"role": "tool", "tool_call_id": r.tool_call_id, "content": r.content}
                for r in msg.content if isinstance(r, ToolResult)]
    out: dict[str, Any] = {"role": msg.role}
    if any(isinstance(p, ImagePart) for p in msg.content):
        parts = []
        for p in msg.content:
            if isinstance(p, TextPart):
                parts.append({"type": "text", "text": p.text})
            elif isinstance(p, ImagePart):
                url = p.url or f"data:{p.media_type};base64,{p.b64()}"
                parts.append({"type": "image_url", "image_url": {"url": url}})
        out["content"] = parts
    else:
        out["content"] = msg.text
    if msg.tool_calls:
        out["tool_calls"] = [{"id": c.id, "type": "function",
                              "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                             for c in msg.tool_calls]
        if not msg.text:
            out["content"] = None
    return [out]


def response_from_openai(raw: dict[str, Any], model: str, request: LLMRequest) -> LLMResponse:
    choice = raw["choices"][0]
    m = choice["message"]
    parts: list[ContentPart] = []
    if m.get("content"):
        parts.append(TextPart(m["content"]))
    for c in m.get("tool_calls") or []:
        args = c["function"]["arguments"]
        parts.append(ToolCall(c["id"], c["function"]["name"],
                              json.loads(args) if isinstance(args, str) and args else (args or {})))
    u = raw.get("usage")
    if u:
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
        usage = Usage(u.get("prompt_tokens", 0), u.get("completion_tokens", 0), cached)
    else:       # some self-hosted servers return no usage: estimate and flag it
        usage = Usage(_rough_tokens(" ".join(x.text for x in request.messages)),
                      _rough_tokens(" ".join(p.text for p in parts if isinstance(p, TextPart))),
                      estimated=True)
    return LLMResponse(Message("assistant", parts), usage, model,
                       finish_reason=choice.get("finish_reason"), raw=raw)


class OpenAICompatibleAdapter(Adapter):
    def send(self, request: LLMRequest) -> LLMResponse:
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError("pip install openai  (needed for OpenAICompatibleAdapter)") from e
        client = OpenAI(base_url=self.cfg.base_url, api_key=self.cfg.api_key or "not-needed")
        msgs: list[dict] = []
        for m in request.messages:
            msgs.extend(message_to_openai(m))
        kw: dict[str, Any] = {"model": self.cfg.model_id, "messages": msgs}
        if request.tools:
            kw["tools"] = [{"type": "function", "function": {
                "name": t.name, "description": t.description, "parameters": t.parameters}}
                for t in request.tools]
        if request.response_schema:
            kw["response_format"] = {"type": "json_schema",
                                     "json_schema": {"name": "response", "schema": request.response_schema}}
        if request.temperature is not None:
            kw["temperature"] = request.temperature
        if request.max_tokens is not None:
            kw["max_tokens"] = request.max_tokens
        raw = client.chat.completions.create(**kw)
        return response_from_openai(raw.model_dump(), self.cfg.model_id, request)


# ---- Anthropic native -------------------------------------------------------

def messages_to_anthropic(messages: list[Message]) -> tuple[str, list[dict[str, Any]]]:
    """Anthropic takes `system` separately, and tool results ride inside a user message."""
    system = "\n".join(m.text for m in messages if m.role == "system")
    out = []
    for m in messages:
        if m.role == "system":
            continue
        blocks: list[dict[str, Any]] = []
        for p in m.content:
            if isinstance(p, TextPart):
                blocks.append({"type": "text", "text": p.text})
            elif isinstance(p, ImagePart):
                src = ({"type": "url", "url": p.url} if p.url else
                       {"type": "base64", "media_type": p.media_type, "data": p.b64()})
                blocks.append({"type": "image", "source": src})
            elif isinstance(p, ToolCall):
                blocks.append({"type": "tool_use", "id": p.id, "name": p.name, "input": p.arguments})
            elif isinstance(p, ToolResult):
                blocks.append({"type": "tool_result", "tool_use_id": p.tool_call_id,
                               "content": p.content, "is_error": p.is_error})
        out.append({"role": "user" if m.role == "tool" else m.role, "content": blocks})
    return system, out


def response_from_anthropic(raw: dict[str, Any], model: str) -> LLMResponse:
    parts: list[ContentPart] = []
    for b in raw.get("content", []):
        if b["type"] == "text":
            parts.append(TextPart(b["text"]))
        elif b["type"] == "tool_use":
            parts.append(ToolCall(b["id"], b["name"], b["input"]))
    u = raw.get("usage", {})
    cached = u.get("cache_read_input_tokens", 0) or 0
    usage = Usage(u.get("input_tokens", 0) + cached, u.get("output_tokens", 0), cached)
    return LLMResponse(Message("assistant", parts), usage, model,
                       finish_reason=raw.get("stop_reason"), raw=raw)


class AnthropicAdapter(Adapter):
    def send(self, request: LLMRequest) -> LLMResponse:
        try:
            import anthropic
        except ImportError as e:
            raise ImportError("pip install anthropic  (needed for AnthropicAdapter)") from e
        kw_client: dict[str, Any] = {"api_key": self.cfg.api_key}
        if self.cfg.base_url:
            kw_client["base_url"] = self.cfg.base_url
        client = anthropic.Anthropic(**kw_client)
        system, msgs = messages_to_anthropic(request.messages)
        kw: dict[str, Any] = {"model": self.cfg.model_id, "messages": msgs,
                              "max_tokens": request.max_tokens or 4096}     # required by Anthropic
        if request.response_schema:     # no native JSON-schema mode: ask via the system prompt
            system = (system + "\nRespond ONLY with JSON matching this schema:\n"
                      + json.dumps(request.response_schema)).strip()
        if system:
            kw["system"] = system
        if request.tools:
            kw["tools"] = [{"name": t.name, "description": t.description, "input_schema": t.parameters}
                           for t in request.tools]
        if request.temperature is not None:
            kw["temperature"] = request.temperature
        raw = client.messages.create(**kw)
        return response_from_anthropic(raw.model_dump(), self.cfg.model_id)


# ---- Mock (no network) ------------------------------------------------------

class MockAdapter(Adapter):
    """Canned replies in order (last one repeats), or `handler(request) -> Message`."""

    def __init__(self, cfg: ModelConfig, replies: Optional[list] = None,
                 handler: Optional[Callable[[LLMRequest], Message]] = None):
        super().__init__(cfg)
        self._replies = list(replies or ["mock reply"])
        self._handler = handler
        self.calls: list[LLMRequest] = []

    def send(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)
        if self._handler:
            msg = self._handler(request)
        else:
            r = self._replies.pop(0) if len(self._replies) > 1 else self._replies[0]
            msg = r if isinstance(r, Message) else Message.assistant(str(r))
        usage = Usage(_rough_tokens(" ".join(m.text for m in request.messages)), _rough_tokens(msg.text))
        return LLMResponse(msg, usage, self.cfg.model_id, finish_reason="stop")


# Adding a provider = write one Adapter subclass + add one line here + a MODELS entry.
ADAPTERS: dict[str, type[Adapter]] = {
    "openai_compatible": OpenAICompatibleAdapter,
    "anthropic": AnthropicAdapter,
    "mock": MockAdapter,
}


# =============================================================================
# 6. TRACING  -- OpenTelemetry spans, OpenInference attribute names (Arize Phoenix reads these)
#
# STUDY GUIDE — WHAT "TRACING" AND "SPANS" MEAN IN PLAIN ENGLISH:
# Every time our system asks an LLM a question, `_llm_span` records a timestamped log
# entry (called a "span") storing: which model was called, the exact input text, the
# exact reply, how many seconds it took, how many words ("tokens") were billed, and
# whether any error happened. Monitoring dashboards (like Arize Phoenix) read these logs
# so engineers can audit every AI answer and verify nothing failed silently.
# =============================================================================

def _flatten_message(prefix: str, msg: Message) -> dict:
    a: dict = {f"{prefix}.message.role": msg.role}
    texts, j, tc = [], 0, 0
    for p in msg.content:
        if isinstance(p, TextPart):
            texts.append(p.text)
            a[f"{prefix}.message.contents.{j}.message_content.type"] = "text"
            a[f"{prefix}.message.contents.{j}.message_content.text"] = p.text
            j += 1
        elif isinstance(p, ImagePart):      # never put image bytes in a span
            a[f"{prefix}.message.contents.{j}.message_content.type"] = "image"
            a[f"{prefix}.message.contents.{j}.message_content.image.image.url"] = (
                p.url or f"[{p.media_type}, {len(p.data or b'')} bytes]")
            j += 1
        elif isinstance(p, ToolCall):
            a[f"{prefix}.message.tool_calls.{tc}.tool_call.id"] = p.id
            a[f"{prefix}.message.tool_calls.{tc}.tool_call.function.name"] = p.name
            a[f"{prefix}.message.tool_calls.{tc}.tool_call.function.arguments"] = json.dumps(p.arguments)
            tc += 1
        elif isinstance(p, ToolResult):
            a[f"{prefix}.message.tool_call_id"] = p.tool_call_id
            texts.append(p.content)
    if texts and j == 0:
        a[f"{prefix}.message.content"] = "\n".join(texts)
    return a


@contextmanager
def _llm_span(cfg: ModelConfig, request: LLMRequest) -> Iterator[Span]:
    with trace.get_tracer("llm_client").start_as_current_span(f"llm.{cfg.name}") as span:
        attrs: dict[str, Any] = {
            "openinference.span.kind": "LLM",
            "llm.model_name": cfg.model_id,
            "llm.provider": cfg.adapter,
            "llm.invocation_parameters": json.dumps({k: v for k, v in {
                "temperature": request.temperature, "max_tokens": request.max_tokens}.items()
                if v is not None}),
        }
        for i, m in enumerate(request.messages):
            attrs.update(_flatten_message(f"llm.input_messages.{i}", m))
        for i, t in enumerate(request.tools):
            attrs[f"llm.tools.{i}.tool.json_schema"] = json.dumps({"type": "function", "function": {
                "name": t.name, "description": t.description, "parameters": t.parameters}})
        last_user = next((m for m in reversed(request.messages) if m.role == "user"), None)
        if last_user is not None:
            attrs["input.value"] = last_user.text
            attrs["input.mime_type"] = "text/plain"
        span.set_attributes(attrs)
        try:
            yield span
        except Exception as e:
            span.record_exception(e)
            span.set_status(Status(StatusCode.ERROR, str(e)))
            raise


def _record_response(span: Span, r: LLMResponse) -> None:
    u = r.usage
    attrs = _flatten_message("llm.output_messages.0", r.message)
    attrs.update({
        "output.value": r.text,
        "output.mime_type": "text/plain",
        "llm.token_count.prompt": u.input_tokens,
        "llm.token_count.completion": u.output_tokens,
        "llm.token_count.total": u.input_tokens + u.output_tokens,
        "llm.token_count.prompt_details.cache_read": u.cached_input_tokens,
        "llm_client.usage_estimated": u.estimated,      # custom flag: filter out guessed counts
    })
    if r.cost_usd is not None:
        attrs["llm.cost.total"] = r.cost_usd
    if r.finish_reason:
        attrs["llm_client.finish_reason"] = r.finish_reason
    span.set_attributes(attrs)
    span.set_status(Status(StatusCode.OK))


# =============================================================================
# 7. LLMClient  -- the one class the rest of the project uses
# =============================================================================

class CapabilityError(ValueError):
    """The request needs something the chosen model is not configured to support."""


class LLMClient:
    def __init__(
        self,
        model: str,
        models: Optional[dict[str, dict[str, Any]]] = None,     # defaults to MODELS above
        system: Optional[str] = None,
        max_messages: Optional[int] = None,
        max_retries: int = 2,
        retry_delay: float = 1.0,
        adapter: Optional[Adapter] = None,                      # inject your own (tests, custom)
    ):
        configs = _load_models(models if models is not None else MODELS)
        if model not in configs:
            raise KeyError(f"Model '{model}' not configured. Available: {sorted(configs)}")
        self.cfg = configs[model]
        if adapter is None:
            if self.cfg.adapter not in ADAPTERS:
                raise KeyError(f"Unknown adapter '{self.cfg.adapter}'. Known: {sorted(ADAPTERS)}")
            adapter = ADAPTERS[self.cfg.adapter](self.cfg)
        self.adapter = adapter
        self.conversation = Conversation(system, max_messages)
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.total_cost_usd = 0.0       # running total for this client

    # ---- public API ----

    def chat(self, text: str = "", images: Optional[list[Union[ImagePart, str, Path]]] = None,
             tools: Optional[list[ToolSpec]] = None, response_schema: Optional[dict] = None,
             temperature: Optional[float] = None, max_tokens: Optional[int] = None) -> LLMResponse:
        """Add a user turn, call the model, store its reply in the history."""
        return self._turn(self._user_msg(text, images), tools, response_schema, temperature, max_tokens)

    async def achat(self, text: str = "", images=None, tools=None, response_schema=None,
                    temperature=None, max_tokens=None) -> LLMResponse:
        msg = self._user_msg(text, images)
        self.conversation.add(msg)
        req = LLMRequest(self.conversation.messages, tools or [], response_schema, temperature, max_tokens)
        try:
            response = await self._acall(req)
        except Exception:
            self.conversation._messages.pop()       # keep history consistent on failure
            raise
        self.conversation.add(response.message)
        return response

    def send_tool_results(self, results: list[ToolResult], tools: Optional[list[ToolSpec]] = None,
                          response_schema: Optional[dict] = None, temperature: Optional[float] = None,
                          max_tokens: Optional[int] = None) -> LLMResponse:
        """After the model returned tool_calls: run them yourself, pass the results back here."""
        return self._turn(Message.tool(results), tools, response_schema, temperature, max_tokens)

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Stateless single call (no history). Still traced and costed."""
        return self._call(request)

    def reset(self) -> None:
        """Fresh conversation; keeps the system prompt and settings."""
        self.conversation = Conversation(self.conversation.system, self.conversation.max_messages)

    # ---- internals ----

    @staticmethod
    def _user_msg(text, images) -> Message:
        parts = [i if isinstance(i, ImagePart) else ImagePart.from_file(i) for i in (images or [])]
        return Message.user(text, parts)

    def _turn(self, msg, tools, response_schema, temperature, max_tokens) -> LLMResponse:
        self.conversation.add(msg)
        req = LLMRequest(self.conversation.messages, tools or [], response_schema, temperature, max_tokens)
        try:
            response = self._call(req)
        except Exception:
            self.conversation._messages.pop()       # don't leave a dangling turn in history
            raise
        self.conversation.add(response.message)
        return response

    def _check_capabilities(self, req: LLMRequest) -> None:
        c = self.cfg
        if not c.supports_images and any(isinstance(p, ImagePart) for m in req.messages for p in m.content):
            raise CapabilityError(f"Model '{c.name}' is not configured with supports_images")
        if req.tools and not c.supports_tools:
            raise CapabilityError(f"Model '{c.name}' is not configured with supports_tools")
        if req.response_schema and not c.supports_json_schema:
            raise CapabilityError(f"Model '{c.name}' is not configured with supports_json_schema")

    def _finish(self, response: LLMResponse, started: float) -> LLMResponse:
        response.latency_s = time.perf_counter() - started
        response.cost_usd = estimate_cost(response.usage, self.cfg)
        self.total_cost_usd += response.cost_usd
        return response

    def _call(self, req: LLMRequest) -> LLMResponse:
        # Step 1: Before spending time or money calling the server, verify that the chosen
        # model actually supports everything in this request (images, tools, JSON schema).
        self._check_capabilities(req)
        with _llm_span(self.cfg, req) as span:
            started = time.perf_counter()
            last: Optional[Exception] = None
            # Step 2: Try sending the request. If the internet blinks or the AI server is
            # briefly busy, wait a bit (`1s`, then `2s` -- doubling wait time each try so
            # we don't overwhelm a busy server) and retry up to `max_retries` times.
            for attempt in range(self.max_retries + 1):
                try:
                    response = self._finish(self.adapter.send(req), started)
                    _record_response(span, response)
                    return response
                except Exception as e:      # noqa: BLE001 - provider errors vary widely
                    last = e
                    span.add_event("retry", {"attempt": attempt, "error": str(e)})
                    if attempt < self.max_retries:
                        time.sleep(self.retry_delay * (2 ** attempt))
            assert last is not None
            raise last

    async def _acall(self, req: LLMRequest) -> LLMResponse:
        self._check_capabilities(req)
        with _llm_span(self.cfg, req) as span:
            started = time.perf_counter()
            last: Optional[Exception] = None
            for attempt in range(self.max_retries + 1):
                try:
                    response = self._finish(await self.adapter.asend(req), started)
                    _record_response(span, response)
                    return response
                except Exception as e:      # noqa: BLE001
                    last = e
                    span.add_event("retry", {"attempt": attempt, "error": str(e)})
                    if attempt < self.max_retries:
                        await asyncio.sleep(self.retry_delay * (2 ** attempt))
            assert last is not None
            raise last
