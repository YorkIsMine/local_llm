from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx


class OllamaServiceError(Exception):
    """Base exception for Ollama service failures."""


@dataclass(slots=True)
class LLMResponse:
    content: str
    total_duration_seconds: float | None
    eval_count: int | None
    eval_duration_seconds: float | None
    tokens_per_second: float | None


class OllamaService:
    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: float,
        *,
        temperature: float = 0.3,
        max_tokens: int = 1024,
        num_ctx: int = 4096,
        top_p: float = 0.9,
        top_k: int = 40,
        repeat_penalty: float = 1.1,
    ) -> None:
        self._model = model
        self._options: dict[str, Any] = {
            "temperature": temperature,
            "num_predict": max_tokens,
            "num_ctx": num_ctx,
            "top_p": top_p,
            "top_k": top_k,
            "repeat_penalty": repeat_penalty,
        }
        self._client = httpx.AsyncClient(
            base_url=base_url,
            timeout=httpx.Timeout(timeout, read=timeout),
            headers={"Content-Type": "application/json"},
        )

    async def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "stream": False,
            "options": self._options,
        }

        try:
            response = await self._client.post("/api/chat", json=payload)
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise OllamaServiceError("Request to Ollama timed out") from exc
        except httpx.RequestError as exc:
            raise OllamaServiceError("Could not connect to Ollama") from exc
        except httpx.HTTPStatusError as exc:
            raise OllamaServiceError(
                f"Ollama API returned HTTP {exc.response.status_code}"
            ) from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise OllamaServiceError("Invalid JSON from Ollama") from exc

        content = data.get("message", {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise OllamaServiceError("Empty response from Ollama")

        total_duration_seconds = _ns_to_seconds(data.get("total_duration"))
        eval_count = _to_int(data.get("eval_count"))
        eval_duration_seconds = _ns_to_seconds(data.get("eval_duration"))

        tokens_per_second: float | None = None
        if eval_count is not None and eval_duration_seconds and eval_duration_seconds > 0:
            tokens_per_second = eval_count / eval_duration_seconds

        return LLMResponse(
            content=content.strip(),
            total_duration_seconds=total_duration_seconds,
            eval_count=eval_count,
            eval_duration_seconds=eval_duration_seconds,
            tokens_per_second=tokens_per_second,
        )

    async def close(self) -> None:
        await self._client.aclose()


def _ns_to_seconds(value: Any) -> float | None:
    if isinstance(value, int) and value > 0:
        return value / 1_000_000_000
    return None


def _to_int(value: Any) -> int | None:
    if isinstance(value, int) and value >= 0:
        return value
    return None
