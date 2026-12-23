"""Local LLM via Ollama's HTTP API (/api/chat) with native tool calling.

Used when no Gemini key is configured. Runs fully offline once the model is pulled.
"""

from __future__ import annotations

import json

import httpx

from app.llm.base import LLMClient, LLMResponse, ToolCall


class OllamaClient(LLMClient):
    provider = "ollama"

    def __init__(self, base_url: str, model: str, timeout_s: float = 180, max_retries: int = 3) -> None:
        super().__init__(max_retries)
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._http = httpx.Client(timeout=timeout_s)

    def health(self) -> bool:
        try:
            r = self._http.get(f"{self.base_url}/api/tags", timeout=5)
            names = {m["name"] for m in r.json().get("models", [])}
            return r.status_code == 200 and (self.model in names or f"{self.model}:latest" in names)
        except Exception:
            return False

    def _is_retryable(self, exc: Exception) -> bool:
        if isinstance(exc, httpx.HTTPStatusError):
            return exc.response.status_code >= 500
        return isinstance(exc, (httpx.TransportError, httpx.TimeoutException))

    def _generate(self, prompt, system, json_mode, tools, temperature, max_tokens) -> LLMResponse:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        body: dict = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_ctx": 8192, "seed": 7, "num_predict": max_tokens},
        }
        if tools:
            body["tools"] = [
                {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
                for t in tools
            ]
        elif json_mode:
            body["format"] = "json"
        try:
            r = self._http.post(f"{self.base_url}/api/chat", json=body)
            r.raise_for_status()
        except httpx.ConnectError as exc:
            raise httpx.ConnectError(
                f"Ollama not reachable at {self.base_url} (start it with scripts/start_services.ps1)"
            ) from exc
        data = r.json()
        msg = data.get("message", {})
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            calls.append(ToolCall(name=fn.get("name", ""), arguments=args))
        return LLMResponse(
            text=msg.get("content", "") or "",
            tool_calls=calls,
            input_tokens=int(data.get("prompt_eval_count") or 0),
            output_tokens=int(data.get("eval_count") or 0),
        )
