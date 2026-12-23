"""Provider-agnostic LLM interface with native tool (function) calling and usage tracking."""

from __future__ import annotations

import contextvars
import json
import re
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

from pydantic import BaseModel, Field

from app.logging_config import get_logger

log = get_logger(__name__)


class LLMError(RuntimeError):
    """LLM call failed after retries (network, quota, auth, malformed output)."""


class ToolSpec(BaseModel):
    """A function the model may call. ``parameters`` is a JSON-Schema object."""

    name: str
    description: str
    parameters: dict[str, Any]


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class LLMResponse(BaseModel):
    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    model: str = ""
    provider: str = ""


# ---------------------------------------------------------------- usage tracking
@dataclass
class UsageRecord:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    llm_latency_ms: float = 0.0
    by_purpose: dict[str, int] = field(default_factory=dict)

    def add(self, resp: LLMResponse, purpose: str) -> None:
        self.calls += 1
        self.input_tokens += resp.input_tokens
        self.output_tokens += resp.output_tokens
        self.llm_latency_ms += resp.latency_ms
        self.by_purpose[purpose] = self.by_purpose.get(purpose, 0) + 1

    def cost_usd(self, in_per_1m: float, out_per_1m: float) -> float | None:
        if not in_per_1m and not out_per_1m:
            return None  # pricing not configured
        return self.input_tokens / 1e6 * in_per_1m + self.output_tokens / 1e6 * out_per_1m

    def as_dict(self) -> dict[str, Any]:
        return {
            "llm_calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "llm_latency_ms": round(self.llm_latency_ms, 1),
            "calls_by_purpose": dict(self.by_purpose),
        }


_current_usage: contextvars.ContextVar[UsageRecord | None] = contextvars.ContextVar("usage", default=None)


@contextmanager
def track_usage() -> Iterator[UsageRecord]:
    """Collect usage of every LLM call made inside the block (context-local, thread-safe)."""
    rec = UsageRecord()
    token = _current_usage.set(rec)
    try:
        yield rec
    finally:
        _current_usage.reset(token)


# ---------------------------------------------------------------- JSON helpers
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse the first JSON object in a model reply (tolerates code fences / prose)."""
    if not text:
        raise ValueError("empty response")
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    for cand in candidates:
        cand = cand.strip()
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        start = cand.find("{")
        end = cand.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(cand[start : end + 1])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    salvaged = _salvage_truncated(text)
    if salvaged is not None:
        return salvaged
    raise ValueError(f"no JSON object found in model output: {text[:200]!r}")


def _salvage_truncated(text: str) -> dict[str, Any] | None:
    """Recover a JSON object whose generation was cut off (token cap): cut after the last complete
    ``}`` and try closing the open arrays/objects. Returns None if nothing parses."""
    start = text.find("{")
    if start == -1:
        return None
    body = text[start:]
    for cut in [m.end() for m in re.finditer(r"\}", body)][::-1][:50]:
        head = body[:cut]
        for suffix in ("", "]}", "}", "]}]}", "}]}", "]}}"):
            try:
                obj = json.loads(head + suffix)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    return None


# ---------------------------------------------------------------- client base
class LLMClient(ABC):
    provider: str = "base"
    model: str = ""

    def __init__(self, max_retries: int = 3) -> None:
        self.max_retries = max_retries

    @abstractmethod
    def _generate(
        self, prompt: str, system: str | None, json_mode: bool, tools: list[ToolSpec] | None, temperature: float,
        max_tokens: int,
    ) -> LLMResponse: ...

    def _is_retryable(self, exc: Exception) -> bool:
        return True

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        json_mode: bool = False,
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.0,
        purpose: str = "generic",
        max_tokens: int = 1024,
    ) -> LLMResponse:
        """Call the model with retries + exponential backoff; records usage.

        ``max_tokens`` caps the output length (guards against degenerate generation loops)."""
        last: Exception | None = None
        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            try:
                resp = self._generate(prompt, system, json_mode, tools, temperature, max_tokens)
                resp.latency_ms = (time.perf_counter() - t0) * 1000
                resp.provider, resp.model = self.provider, self.model
                if (rec := _current_usage.get()) is not None:
                    rec.add(resp, purpose)
                log.info(
                    "llm call",
                    extra={
                        "provider": self.provider,
                        "model": self.model,
                        "purpose": purpose,
                        "latency_ms": round(resp.latency_ms),
                        "in_tok": resp.input_tokens,
                        "out_tok": resp.output_tokens,
                        "tool_calls": [t.name for t in resp.tool_calls],
                    },
                )
                return resp
            except Exception as exc:
                last = exc
                if not self._is_retryable(exc) or attempt == self.max_retries - 1:
                    break
                wait = min(2 ** attempt * 2, 30)
                log.warning("llm call failed, retrying", extra={"attempt": attempt + 1, "wait_s": wait, "error": str(exc)[:300]})
                time.sleep(wait)
        raise LLMError(f"{self.provider}/{self.model} call failed: {last}") from last

    def generate_json(
        self, prompt: str, system: str | None = None, purpose: str = "json", temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        """Request a JSON object; one corrective retry if the output does not parse."""
        resp = self.generate(prompt, system, json_mode=True, temperature=temperature, purpose=purpose, max_tokens=max_tokens)
        try:
            return parse_json_object(resp.text)
        except ValueError:
            fix = self.generate(
                prompt + "\n\nYour previous reply was not valid JSON. Reply with ONE valid JSON object only.",
                system,
                json_mode=True,
                purpose=purpose + "_retry",
                max_tokens=max_tokens,
            )
            try:
                return parse_json_object(fix.text)
            except ValueError as exc:
                raise LLMError(str(exc)) from exc
