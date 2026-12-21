"""Pluggable Vision-Language Model (VLM) providers with deterministic SHA256 disk caching."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from mogu.config import VisionConfig
from mogu.ir.canonical import canonical_sha256


@dataclass
class VLMResponse:
    parsed_json: dict[str, Any]
    raw_text: str
    model: str
    provider: str
    elapsed_ms: int
    cache_hit: bool
    cache_key: str
    input_image_sha256: list[str]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _encode_image_b64(path: Path) -> tuple[str, str]:
    suffix = path.suffix.lower()
    mime = "image/png" if suffix == ".png" else "image/jpeg"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return mime, data


def _extract_json_object(text: str) -> dict[str, Any]:
    raw = text.strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        raw = "\n".join(lines).strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"VLM response does not contain a JSON object: {text[:200]!r}")
    return json.loads(raw[start : end + 1])


class VLMProvider(ABC):
    provider_name: str = "abstract"

    def __init__(self, model: str, timeout_seconds: int = 120, max_retries: int = 2) -> None:
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    @abstractmethod
    def _invoke(
        self,
        prompt: str,
        image_paths: list[Path],
        *,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> str:
        """Perform a single raw VLM call and return text output."""

    def complete_json(
        self,
        *,
        role: str,
        prompt: str,
        prompt_version: str,
        image_paths: list[Path],
        extra_context: dict[str, Any] | None = None,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> VLMResponse:
        img_hashes = [_sha256_file(p) for p in image_paths]
        cache_key = canonical_sha256(
            {
                "role": role,
                "prompt_version": prompt_version,
                "model": self.model,
                "images": img_hashes,
                "extra_context": extra_context or {},
            }
        )
        t0 = time.monotonic()
        last_exc: Exception | None = None
        raw_text = ""
        for attempt in range(self.max_retries + 1):
            try:
                raw_text = self._invoke(prompt, image_paths, temperature=temperature, seed=seed)
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(min(2.0 ** attempt, 8.0))
                else:
                    raise RuntimeError(
                        f"VLM call failed after {self.max_retries + 1} attempts ({self.provider_name}/{self.model}): {exc}"
                    ) from last_exc
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        parsed = _extract_json_object(raw_text)
        return VLMResponse(
            parsed_json=parsed,
            raw_text=raw_text,
            model=self.model,
            provider=self.provider_name,
            elapsed_ms=elapsed_ms,
            cache_hit=False,
            cache_key=cache_key,
            input_image_sha256=img_hashes,
        )


class OpenAICompatibleVLMProvider(VLMProvider):
    """Works with OpenAI, Gemini OpenAI-compat, vLLM, Ollama, and custom local HTTP endpoints."""

    provider_name = "openai_compatible"

    def __init__(
        self,
        model: str,
        *,
        endpoint: str = "https://api.openai.com/v1/chat/completions",
        api_key_env: str = "OPENAI_API_KEY",
        timeout_seconds: int = 120,
        max_retries: int = 2,
    ) -> None:
        super().__init__(model=model, timeout_seconds=timeout_seconds, max_retries=max_retries)
        self.endpoint = endpoint or "https://api.openai.com/v1/chat/completions"
        self.api_key_env = api_key_env

    def _invoke(
        self,
        prompt: str,
        image_paths: list[Path],
        *,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> str:
        api_key = os.environ.get(self.api_key_env, "")
        if not api_key and "localhost" not in self.endpoint and "127.0.0.1" not in self.endpoint:
            raise RuntimeError(f"Missing API key in environment variable {self.api_key_env}")

        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for path in image_paths:
            mime, b64 = _encode_image_b64(path)
            content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})

        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": temperature,
            "response_format": {"type": "json_object"},
        }
        if seed is not None:
            body["seed"] = seed

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        resp = requests.post(self.endpoint, headers=headers, json=body, timeout=self.timeout_seconds)
        resp.raise_for_status()
        data = resp.json()
        return str(data["choices"][0]["message"]["content"])


class AnthropicVLMProvider(VLMProvider):
    provider_name = "anthropic"

    def __init__(
        self,
        model: str,
        *,
        endpoint: str = "https://api.anthropic.com/v1/messages",
        api_key_env: str = "ANTHROPIC_API_KEY",
        timeout_seconds: int = 120,
        max_retries: int = 2,
    ) -> None:
        super().__init__(model=model, timeout_seconds=timeout_seconds, max_retries=max_retries)
        self.endpoint = endpoint or "https://api.anthropic.com/v1/messages"
        self.api_key_env = api_key_env

    def _invoke(
        self,
        prompt: str,
        image_paths: list[Path],
        *,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> str:
        api_key = os.environ.get(self.api_key_env, "")
        if not api_key:
            raise RuntimeError(f"Missing API key in environment variable {self.api_key_env}")

        content: list[dict[str, Any]] = []
        for path in image_paths:
            mime, b64 = _encode_image_b64(path)
            content.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": mime, "data": b64},
                }
            )
        content.append({"type": "text", "text": prompt})

        body = {
            "model": self.model,
            "max_tokens": 4096,
            "temperature": temperature,
            "messages": [{"role": "user", "content": content}],
        }
        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
        resp = requests.post(self.endpoint, headers=headers, json=body, timeout=self.timeout_seconds)
        resp.raise_for_status()
        data = resp.json()
        blocks = data.get("content", [])
        return "\n".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text")


class CachedVLMProvider(VLMProvider):
    """Disk-backed SHA256 cache wrapper around any VLMProvider."""

    def __init__(self, inner: VLMProvider, cache_dir: Path) -> None:
        super().__init__(model=inner.model, timeout_seconds=inner.timeout_seconds, max_retries=inner.max_retries)
        self.inner = inner
        self.provider_name = inner.provider_name
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _invoke(self, prompt: str, image_paths: list[Path], *, temperature: float = 0.0, seed: int | None = None) -> str:
        return self.inner._invoke(prompt, image_paths, temperature=temperature, seed=seed)

    def complete_json(
        self,
        *,
        role: str,
        prompt: str,
        prompt_version: str,
        image_paths: list[Path],
        extra_context: dict[str, Any] | None = None,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> VLMResponse:
        img_hashes = [_sha256_file(p) for p in image_paths]
        cache_key = canonical_sha256(
            {
                "role": role,
                "prompt_version": prompt_version,
                "model": self.model,
                "images": img_hashes,
                "extra_context": extra_context or {},
            }
        )
        cache_file = self.cache_dir / f"{cache_key}.json"
        if cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            return VLMResponse(
                parsed_json=cached["parsed_json"],
                raw_text=cached["raw_text"],
                model=cached["model"],
                provider=cached["provider"],
                elapsed_ms=0,
                cache_hit=True,
                cache_key=cache_key,
                input_image_sha256=img_hashes,
            )

        resp = self.inner.complete_json(
            role=role,
            prompt=prompt,
            prompt_version=prompt_version,
            image_paths=image_paths,
            extra_context=extra_context,
            temperature=temperature,
            seed=seed,
        )
        cache_file.write_text(
            json.dumps(
                {
                    "parsed_json": resp.parsed_json,
                    "raw_text": resp.raw_text,
                    "model": resp.model,
                    "provider": resp.provider,
                    "cache_key": resp.cache_key,
                    "input_image_sha256": resp.input_image_sha256,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return resp


class FixtureVLMProvider(VLMProvider):
    """Offline deterministic fixture provider strictly for unit/integration tests."""

    provider_name = "fixture_test_only"

    def __init__(self, responses_by_role: dict[str, list[dict[str, Any]] | dict[str, Any]], model: str = "fixture-vlm") -> None:
        super().__init__(model=model, timeout_seconds=5, max_retries=0)
        self._responses = responses_by_role
        self._cursors: dict[str, int] = {}

    def _invoke(self, prompt: str, image_paths: list[Path], *, temperature: float = 0.0, seed: int | None = None) -> str:
        raise NotImplementedError("Use complete_json on FixtureVLMProvider")

    def complete_json(
        self,
        *,
        role: str,
        prompt: str,
        prompt_version: str,
        image_paths: list[Path],
        extra_context: dict[str, Any] | None = None,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> VLMResponse:
        img_hashes = [_sha256_file(p) for p in image_paths]
        cache_key = canonical_sha256(
            {
                "role": role,
                "prompt_version": prompt_version,
                "model": self.model,
                "images": img_hashes,
                "extra_context": extra_context or {},
            }
        )
        entry = self._responses.get(role)
        if entry is None:
            raise KeyError(f"No fixture response registered for role={role!r}")
        if isinstance(entry, list):
            idx = self._cursors.get(role, 0)
            payload = entry[min(idx, len(entry) - 1)]
            self._cursors[role] = idx + 1
        else:
            payload = entry
        raw = json.dumps(payload, ensure_ascii=False)
        return VLMResponse(
            parsed_json=json.loads(raw),
            raw_text=raw,
            model=self.model,
            provider=self.provider_name,
            elapsed_ms=1,
            cache_hit=False,
            cache_key=cache_key,
            input_image_sha256=img_hashes,
        )


def create_vlm_provider(vlm_cfg: VisionConfig, role: str = 'fit_critic', cache_dir: Path | None = None) -> VLMProvider:
    """Instantiate a real production VLM provider from config (never a mock)."""
    prov = vlm_cfg.provider.lower()
    if prov in ("openai", "openai_compatible", "local_http", "gemini_openai"):
        inner: VLMProvider = OpenAICompatibleVLMProvider(
            model=getattr(vlm_cfg, f'model_{role}', '') or vlm_cfg.model_fit_critic or 'gpt-4o',
            timeout_seconds=120,
        )
    elif prov == "anthropic":
        inner = AnthropicVLMProvider(
            model=getattr(vlm_cfg, f'model_{role}', '') or vlm_cfg.model_fit_critic or 'gpt-4o',
            timeout_seconds=120,
        )
    else:
        raise ValueError(f"Unsupported production VLM provider: {vlm_cfg.provider!r}")

    if cache_dir is not None:
        return CachedVLMProvider(inner, cache_dir=cache_dir)
    return inner
