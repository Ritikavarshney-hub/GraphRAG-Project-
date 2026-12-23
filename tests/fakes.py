"""TEST DOUBLES ONLY. ScriptedLLM replays pre-written responses so orchestration logic can be
unit-tested deterministically. It is never used by the application itself."""

from __future__ import annotations

import json
from typing import Callable

from app.llm.base import LLMClient, LLMResponse, ToolCall


class ScriptedLLM(LLMClient):
    provider = "scripted-test-double"
    model = "scripted"

    def __init__(self, handler: Callable[[str, str, bool, list | None, str], LLMResponse | dict | str]) -> None:
        super().__init__(max_retries=1)
        self.handler = handler
        self.calls: list[str] = []
        self._purpose = ""

    def generate(self, prompt, system=None, json_mode=False, tools=None, temperature=0.0, purpose="generic", max_tokens=1024):
        self._purpose = purpose
        self.calls.append(purpose)
        return super().generate(prompt, system, json_mode, tools, temperature, purpose, max_tokens)

    def _generate(self, prompt, system, json_mode, tools, temperature, max_tokens) -> LLMResponse:
        out = self.handler(prompt, system or "", json_mode, tools, self._purpose)
        if isinstance(out, LLMResponse):
            return out
        if isinstance(out, dict):
            return LLMResponse(text=json.dumps(out), input_tokens=10, output_tokens=5)
        return LLMResponse(text=str(out), input_tokens=10, output_tokens=5)


def tool_response(*calls: tuple[str, dict]) -> LLMResponse:
    return LLMResponse(tool_calls=[ToolCall(name=n, arguments=a) for n, a in calls], input_tokens=10, output_tokens=5)
