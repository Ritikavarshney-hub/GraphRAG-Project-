"""Google Gemini client (google-genai SDK) with native function calling."""

from __future__ import annotations

from app.llm.base import LLMClient, LLMResponse, ToolCall, ToolSpec


class GeminiClient(LLMClient):
    provider = "gemini"

    def __init__(self, api_key: str, model: str, timeout_s: float = 120, max_retries: int = 3) -> None:
        super().__init__(max_retries)
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set")
        from google import genai
        from google.genai import types

        self._types = types
        self.client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))
        self.model = model

    def _is_retryable(self, exc: Exception) -> bool:
        msg = str(exc)
        # Do not retry auth / bad request errors.
        return not any(code in msg for code in ("400", "401", "403", "404", "API key not valid"))

    def _generate(self, prompt, system, json_mode, tools, temperature, max_tokens) -> LLMResponse:
        t = self._types
        cfg_kwargs: dict = {"temperature": temperature, "max_output_tokens": max_tokens}
        if system:
            cfg_kwargs["system_instruction"] = system
        if tools:
            cfg_kwargs["tools"] = [
                t.Tool(
                    function_declarations=[
                        t.FunctionDeclaration(
                            name=s.name, description=s.description, parameters_json_schema=s.parameters
                        )
                        for s in tools
                    ]
                )
            ]
            # We execute tools ourselves (and log them) rather than letting the SDK auto-run them.
            cfg_kwargs["automatic_function_calling"] = t.AutomaticFunctionCallingConfig(disable=True)
            cfg_kwargs["tool_config"] = t.ToolConfig(
                function_calling_config=t.FunctionCallingConfig(mode=t.FunctionCallingConfigMode.ANY)
            )
        elif json_mode:
            cfg_kwargs["response_mime_type"] = "application/json"
        resp = self.client.models.generate_content(
            model=self.model, contents=prompt, config=t.GenerateContentConfig(**cfg_kwargs)
        )
        calls = [ToolCall(name=fc.name, arguments=dict(fc.args or {})) for fc in (resp.function_calls or [])]
        text = ""
        try:
            text = resp.text or ""
        except Exception:  # .text raises when only function calls are present in some SDK versions
            text = ""
        um = resp.usage_metadata
        return LLMResponse(
            text=text,
            tool_calls=calls,
            input_tokens=(um.prompt_token_count or 0) if um else 0,
            output_tokens=(um.candidates_token_count or 0) if um else 0,
        )
