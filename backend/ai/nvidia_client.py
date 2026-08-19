"""NVIDIA AI integration, behind a provider abstraction.

Everything above this module talks to `AIProvider`. Swapping providers means
adding one class here and nothing else changes.

The API key is read from settings (environment) and never leaves the backend.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from abc import ABC, abstractmethod
from typing import Any, TypeVar

import openai
from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError

from app.config import settings
from security.audit import AuditEvent, audit

log = logging.getLogger("nexus.ai")

T = TypeVar("T", bound=BaseModel)

_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

#: Models that spend tokens on an internal chain of thought before answering.
#: They need far more headroom than a direct model for the same reply, so the
#: small per-call budgets used for intent classification would otherwise be
#: consumed entirely by thinking. Matching is a hint only — the client also
#: learns at runtime from any response carrying `reasoning_content`.
_REASONING_HINTS = re.compile(
    r"muse-glimmer|nemotron-3|gpt-oss|inkling|nemotron-nano-9b|super-49b-v1\.5|lightning",
    re.IGNORECASE,
)
_REASONING_FLOOR = 3000

#: NVIDIA's embedding endpoints reject oversized batches; chunk into this.
_EMBED_BATCH = 32


class AIUnavailable(Exception):
    """No usable AI provider is configured or reachable."""


class AIResponseError(Exception):
    """The provider replied, but not in a shape we can use."""


def extract_json(raw: str) -> dict[str, Any]:
    """Pull a JSON object out of a model response as robustly as we reasonably can."""
    if not raw or not raw.strip():
        raise AIResponseError("empty response")

    text = _THINK_BLOCK.sub("", raw).strip()

    fenced = _JSON_FENCE.search(text)
    if fenced:
        text = fenced.group(1).strip()

    # Fast path.
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list):
            return {"steps": parsed}
    except json.JSONDecodeError:
        pass

    # Balanced-brace scan for the first complete object.
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : i + 1]
                    try:
                        parsed = json.loads(candidate)
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)

    raise AIResponseError(f"no JSON object found in response: {text[:300]!r}")


class AIProvider(ABC):
    """Provider-agnostic interface used by planner / reasoning."""

    name: str = "abstract"

    @property
    @abstractmethod
    def configured(self) -> bool: ...

    @abstractmethod
    async def complete_json(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.2,
        max_tokens: int = 1400,
        model: str | None = None,
    ) -> dict[str, Any]: ...

    @abstractmethod
    async def complete_text(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.3,
        max_tokens: int = 800,
    ) -> str: ...

    @abstractmethod
    async def health(self) -> dict[str, Any]: ...

    async def embed(self, texts: list[str], *, kind: str = "passage") -> list[list[float]]:
        """Embed text for retrieval. Providers without embeddings say so."""
        raise AIUnavailable(f"{self.name} does not provide embeddings")

    async def structured(
        self,
        model_cls: type[T],
        *,
        system: str,
        user: str,
        temperature: float = 0.2,
        max_tokens: int = 1400,
        model: str | None = None,
    ) -> T:
        """Complete and validate into a pydantic model."""
        payload = await self.complete_json(
            system=system,
            user=user,
            temperature=temperature,
            max_tokens=max_tokens,
            model=model,
        )
        try:
            return model_cls.model_validate(payload)
        except ValidationError as exc:
            raise AIResponseError(
                f"response did not match {model_cls.__name__}: {exc.errors()[:3]}"
            ) from exc


class NVIDIAClient(AIProvider):
    """NVIDIA NIM endpoint (OpenAI-compatible)."""

    name = "nvidia"

    def __init__(self) -> None:
        self._client: AsyncOpenAI | None = None
        self._healthy: bool | None = None
        self._last_error: str = ""
        self._last_latency_ms: int = 0
        #: Models observed to emit `reasoning_content`, learned as we go.
        self._reasoning_models: set[str] = set()

    @property
    def configured(self) -> bool:
        return settings.ai_configured

    def _ensure(self) -> AsyncOpenAI:
        if not self.configured:
            raise AIUnavailable(
                "NVIDIA_API_KEY is not set. Add it to .env and restart the backend."
            )
        if self._client is None:
            self._client = AsyncOpenAI(
                api_key=settings.nvidia_api_key,
                base_url=settings.nvidia_base_url,
                timeout=settings.nvidia_timeout,
                max_retries=0,  # retries handled here so we can log each attempt
            )
        return self._client

    async def _chat(
        self,
        *,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        model: str | None = None,
    ) -> str:
        client = self._ensure()
        chosen = model or settings.nvidia_model
        attempts = max(1, settings.nvidia_max_retries + 1)
        last_exc: Exception | None = None

        for attempt in range(1, attempts + 1):
            # Reasoning models get a floor on the budget, so the short budgets
            # used for intent classification are not swallowed by thinking.
            budget = max_tokens
            if chosen in self._reasoning_models or _REASONING_HINTS.search(chosen):
                budget = max(max_tokens, _REASONING_FLOOR)

            started = time.perf_counter()
            try:
                audit.record(
                    AuditEvent.AI_REQUEST,
                    message=f"{chosen} (attempt {attempt}/{attempts})",
                    detail={"model": chosen, "temperature": temperature, "max_tokens": budget},
                )
                from intelligence.routing import usage as provider_usage

                try:
                    response = await client.chat.completions.create(
                        model=chosen,
                        messages=messages,  # type: ignore[arg-type]
                        temperature=temperature,
                        max_tokens=budget,
                    )
                except Exception as call_error:
                    # Record the cost of a failed call too: a provider that
                    # fails slowly is exactly the case worth being able to see.
                    provider_usage.record(
                        self.name,
                        latency_ms=int((time.perf_counter() - started) * 1000),
                        model=chosen,
                        error=f"{type(call_error).__name__}: {call_error}"[:200],
                    )
                    raise

                self._last_latency_ms = int((time.perf_counter() - started) * 1000)
                provider_usage.record(self.name, latency_ms=self._last_latency_ms, model=chosen)
                choice = response.choices[0]
                content = (choice.message.content or "").strip()
                self._healthy = True
                self._last_error = ""
                audit.record(
                    AuditEvent.AI_RESPONSE,
                    message=f"{chosen} responded in {self._last_latency_ms}ms",
                    detail={"chars": len(content), "finish_reason": choice.finish_reason},
                )

                # Reasoning models (muse-glimmer, nemotron-3, gpt-oss, inkling)
                # stream their chain of thought into `reasoning_content` and put
                # the actual answer in `content`. We deliberately use only the
                # answer — the thinking is never fed back into the agent. If the
                # budget ran out mid-thought, `content` is empty and the answer
                # never arrived, which needs a clearer error than "empty".
                if not content and getattr(choice.message, "reasoning_content", None):
                    self._reasoning_models.add(chosen)  # remember for next time
                    if budget < _REASONING_FLOOR and attempt < attempts:
                        log.warning(
                            "%s exhausted %d tokens reasoning; retrying with %d",
                            chosen,
                            budget,
                            _REASONING_FLOOR,
                        )
                        continue  # next attempt now applies the floor
                    raise AIResponseError(
                        f"{chosen} is a reasoning model and used its entire "
                        f"max_tokens={budget} budget thinking without producing an "
                        f"answer (finish_reason={choice.finish_reason}). Raise the budget "
                        "or configure a direct-response model."
                    )

                if not content:
                    raise AIResponseError("provider returned empty content")
                return content

            except (openai.APITimeoutError, openai.RateLimitError) as exc:
                last_exc = exc
                wait = min(2 ** attempt, 8)
                log.warning("NVIDIA transient error (%s), retrying in %ss", type(exc).__name__, wait)
                if attempt < attempts:
                    await asyncio.sleep(wait)
            except openai.APIStatusError as exc:
                last_exc = exc
                self._healthy = False
                self._last_error = f"HTTP {exc.status_code}"
                # 4xx other than 429 will not succeed on retry.
                if 400 <= exc.status_code < 500 and exc.status_code != 429:
                    break
                if attempt < attempts:
                    await asyncio.sleep(min(2 ** attempt, 8))
            except openai.APIError as exc:
                last_exc = exc
                self._healthy = False
                self._last_error = str(exc)[:200]
                if attempt < attempts:
                    await asyncio.sleep(min(2 ** attempt, 8))

        self._healthy = False
        detail = str(last_exc)[:300] if last_exc else "unknown error"
        self._last_error = detail
        audit.record(AuditEvent.AI_ERROR, message="NVIDIA request failed", detail={"error": detail})
        raise AIUnavailable(f"NVIDIA request failed: {detail}")

    async def complete_json(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.2,
        max_tokens: int = 1400,
        model: str | None = None,
    ) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        raw = await self._chat(
            messages=messages, temperature=temperature, max_tokens=max_tokens, model=model
        )
        try:
            return extract_json(raw)
        except AIResponseError:
            # One corrective attempt: hand the bad output back and demand JSON.
            repair = [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
                {"role": "assistant", "content": raw[:1500]},
                {
                    "role": "user",
                    "content": "That was not valid JSON. Reply with the JSON object only.",
                },
            ]
            fixed = await self._chat(
                messages=repair, temperature=0.0, max_tokens=max_tokens, model=model
            )
            return extract_json(fixed)

    async def complete_text(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.3,
        max_tokens: int = 800,
    ) -> str:
        return await self._chat(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )

    async def vision_json(
        self,
        *,
        system: str,
        user: str,
        image_b64: str,
        temperature: float = 0.1,
        max_tokens: int = 900,
    ) -> dict[str, Any]:
        """Ask a vision-capable model about a screenshot."""
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                    },
                ],
            },
        ]
        raw = await self._chat(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            model=settings.nvidia_vision_model,
        )
        return extract_json(raw)

    async def embed(self, texts: list[str], *, kind: str = "passage") -> list[list[float]]:
        """Embed with the configured retrieval model.

        `nv-embedqa` and friends are asymmetric: a stored passage and the query
        that should find it are embedded differently, and passing the wrong
        `input_type` quietly degrades recall rather than failing, so it is set
        explicitly on every call.
        """
        if not texts:
            return []
        client = self._ensure()
        input_type = "query" if kind == "query" else "passage"

        vectors: list[list[float]] = []
        for start in range(0, len(texts), _EMBED_BATCH):
            batch = texts[start : start + _EMBED_BATCH]
            try:
                response = await client.embeddings.create(
                    model=settings.nvidia_embed_model,
                    input=batch,
                    encoding_format="float",
                    extra_body={"input_type": input_type, "truncate": "END"},
                )
            except openai.APIError as exc:
                raise AIUnavailable(
                    f"embedding request failed ({settings.nvidia_embed_model}): {exc}"
                ) from exc
            # The API may return items out of order; `index` is authoritative.
            ordered = sorted(response.data, key=lambda item: item.index)
            vectors.extend([float(v) for v in item.embedding] for item in ordered)
        return vectors

    async def health(self) -> dict[str, Any]:
        if not self.configured:
            return {
                "provider": self.name,
                "configured": False,
                "healthy": False,
                "error": "NVIDIA_API_KEY not set",
                "model": settings.nvidia_model,
            }
        try:
            started = time.perf_counter()
            await self._chat(
                messages=[
                    {"role": "system", "content": "Reply with the single word: ok"},
                    {"role": "user", "content": "ping"},
                ],
                temperature=0.0,
                max_tokens=8,
            )
            return {
                "provider": self.name,
                "configured": True,
                "healthy": True,
                "error": "",
                "model": settings.nvidia_model,
                "latency_ms": int((time.perf_counter() - started) * 1000),
            }
        except Exception as exc:  # noqa: BLE001 - health must never raise
            return {
                "provider": self.name,
                "configured": True,
                "healthy": False,
                "error": str(exc)[:200],
                "model": settings.nvidia_model,
            }

    @property
    def status(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "configured": self.configured,
            "healthy": self._healthy,
            "last_error": self._last_error,
            "last_latency_ms": self._last_latency_ms,
            "model": settings.nvidia_model,
        }


_provider: AIProvider | None = None


def get_ai() -> NVIDIAClient:
    global _provider
    if _provider is None:
        _provider = NVIDIAClient()
    return _provider  # type: ignore[return-value]
