"""Pluggable Vision-Language Model (VLM) providers with deterministic SHA256 disk caching."""

from __future__ import annotations

import base64
import hashlib
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse
from datetime import datetime, timezone
import json
import os
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from mogu.config import VisionConfig
from mogu.ir.canonical import canonical_sha256

_SHA256_CACHE: dict[tuple[str, int, int], str] = {}
_SHA256_LOCK = threading.Lock()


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
    resolved = path.resolve()
    st = resolved.stat()
    stat_key = (str(resolved), st.st_mtime_ns, st.st_size)
    with _SHA256_LOCK:
        cached = _SHA256_CACHE.get(stat_key)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    with resolved.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    digest = h.hexdigest()
    with _SHA256_LOCK:
        if len(_SHA256_CACHE) >= 4096:
            _SHA256_CACHE.pop(next(iter(_SHA256_CACHE)))
        _SHA256_CACHE[stat_key] = digest
    return digest


_IMAGE_MIME_MAP = {
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}


def _encode_image_b64(path: Path) -> tuple[str, str]:
    suffix = path.suffix.lower()
    mime = _IMAGE_MIME_MAP.get(suffix, "image/jpeg")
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
    decoder = json.JSONDecoder()
    pos = 0
    while True:
        start = raw.find("{", pos)
        if start == -1:
            break
        try:
            obj, _end = decoder.raw_decode(raw, start)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        pos = start + 1
    raise ValueError(f"VLM response does not contain a valid JSON object: {text[:200]!r}")


def compute_vlm_cache_key(
    *,
    role: str,
    prompt: str,
    prompt_version: str,
    model: str,
    provider: str,
    img_hashes: list[str],
    extra_context: dict[str, Any] | None = None,
    temperature: float = 0.0,
    seed: int | None = None,
) -> str:
    """Compute deterministic cache key covering prompt text, model, provider, sampling params, and images."""
    prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    return canonical_sha256(
        {
            "role": role,
            "prompt_version": prompt_version,
            "prompt_sha256": prompt_sha256,
            "model": model,
            "provider": provider,
            "temperature": round(float(temperature), 6),
            "seed": seed,
            "images": img_hashes,
            "extra_context": extra_context or {},
        }
    )




def _atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text via sibling temp file + os.replace (safe under concurrency)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class VLMProvider(ABC):
    provider_name: str = "abstract"

    def __init__(
        self,
        model: str,
        timeout_seconds: int = 120,
        max_retries: int = 2,
        raw_log_dir: Path | None = None,
    ) -> None:
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.raw_log_dir = raw_log_dir
        self._io_lock = threading.Lock()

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

    def _record_raw_response(self, role: str, cache_key: str, raw_text: str, elapsed_ms: int, cache_hit: bool) -> None:
        if self.raw_log_dir is None:
            return
        self.raw_log_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.raw_log_dir / f"{role}_{cache_key[:16]}.raw.json"
        with self._io_lock:
            _atomic_write_text(out_path, 
            json.dumps(
                {
                    "role": role,
                    "provider": self.provider_name,
                    "model": self.model,
                    "cache_key": cache_key,
                    "cache_hit": cache_hit,
                    "elapsed_ms": elapsed_ms,
                    "raw_text": raw_text,
                },
                ensure_ascii=False,
                indent=2,
            ),
            )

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
        cache_key = compute_vlm_cache_key(
            role=role,
            prompt=prompt,
            prompt_version=prompt_version,
            model=self.model,
            provider=self.provider_name,
            img_hashes=img_hashes,
            extra_context=extra_context,
            temperature=temperature,
            seed=seed,
        )
        t0 = time.monotonic()
        last_exc: Exception | None = None
        raw_text = ""
        parsed: dict[str, Any] | None = None
        for attempt in range(self.max_retries + 1):
            try:
                raw_text = self._invoke(prompt, image_paths, temperature=temperature, seed=seed)
                parsed = _extract_json_object(raw_text)
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                status_code = getattr(getattr(exc, "response", None), "status_code", None)
                is_non_retryable_http = isinstance(status_code, int) and 400 <= status_code < 500 and status_code not in (408, 429)
                is_missing_key = isinstance(exc, RuntimeError) and "API key" in str(exc)
                if is_non_retryable_http or is_missing_key or attempt >= self.max_retries:
                    raise RuntimeError(
                        f"VLM call failed after {attempt + 1} attempts ({self.provider_name}/{self.model}): {exc}"
                    ) from last_exc
                retry_after = 0.0
                headers = getattr(getattr(exc, "response", None), "headers", None)
                if headers is not None:
                    raw_ra = headers.get("Retry-After") or headers.get("retry-after")
                    if raw_ra is not None:
                        try:
                            retry_after = float(raw_ra)
                        except (TypeError, ValueError):
                            try:
                                dt = parsedate_to_datetime(str(raw_ra))
                                if dt.tzinfo is None:
                                    dt = dt.replace(tzinfo=timezone.utc)
                                retry_after = max(0.0, (dt - datetime.now(timezone.utc)).total_seconds())
                            except Exception:  # noqa: BLE001
                                retry_after = 0.0
                retry_after = max(0.0, min(60.0, retry_after))
                time.sleep(max(retry_after, min(2.0 ** attempt, 8.0)))
        assert parsed is not None
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        self._record_raw_response(role, cache_key, raw_text, elapsed_ms, cache_hit=False)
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

    def complete_json_batch(
        self,
        requests_list: list[dict[str, Any]],
        *,
        max_concurrency: int = 4,
    ) -> list[VLMResponse]:
        """Execute multiple VLM JSON calls concurrently up to max_concurrency, preserving order."""
        if not requests_list:
            return []
        workers = max(1, min(int(max_concurrency), len(requests_list)))
        if workers == 1:
            return [self.complete_json(**req) for req in requests_list]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(self.complete_json, **req) for req in requests_list]
            return [f.result() for f in futures]

    def close(self) -> None:
        return None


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
        raw_log_dir: Path | None = None,
    ) -> None:
        super().__init__(
            model=model,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            raw_log_dir=raw_log_dir,
        )
        self.endpoint = endpoint or "https://api.openai.com/v1/chat/completions"
        self.api_key_env = api_key_env
        self._client = httpx.Client(timeout=float(timeout_seconds))

    def close(self) -> None:
        self._client.close()

    def _invoke(
        self,
        prompt: str,
        image_paths: list[Path],
        *,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> str:
        api_key = os.environ.get(self.api_key_env, "")
        host = (urlparse(self.endpoint).hostname or "").lower()
        if not api_key and host not in {"localhost", "127.0.0.1", "::1"}:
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

        resp = self._client.post(self.endpoint, headers=headers, json=body)
        resp.raise_for_status()
        data = resp.json()
        msg_content = data["choices"][0]["message"].get("content")
        if msg_content is None:
            raise RuntimeError("VLM response message content is null")
        return str(msg_content)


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
        raw_log_dir: Path | None = None,
    ) -> None:
        super().__init__(
            model=model,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            raw_log_dir=raw_log_dir,
        )
        self.endpoint = endpoint or "https://api.anthropic.com/v1/messages"
        self.api_key_env = api_key_env
        self._client = httpx.Client(timeout=float(timeout_seconds))

    def close(self) -> None:
        self._client.close()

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
        resp = self._client.post(self.endpoint, headers=headers, json=body)
        resp.raise_for_status()
        data = resp.json()
        blocks = data.get("content", [])
        return "\n".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text")


class CachedVLMProvider(VLMProvider):
    """Disk-backed SHA256 cache wrapper around any VLMProvider."""

    def __init__(self, inner: VLMProvider, cache_dir: Path, raw_log_dir: Path | None = None) -> None:
        super().__init__(
            model=inner.model,
            timeout_seconds=inner.timeout_seconds,
            max_retries=inner.max_retries,
            raw_log_dir=raw_log_dir or inner.raw_log_dir,
        )
        self.inner = inner
        self.provider_name = inner.provider_name
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def close(self) -> None:
        self.inner.close()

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
        cache_key = compute_vlm_cache_key(
            role=role,
            prompt=prompt,
            prompt_version=prompt_version,
            model=self.model,
            provider=self.provider_name,
            img_hashes=img_hashes,
            extra_context=extra_context,
            temperature=temperature,
            seed=seed,
        )
        shard_dir = self.cache_dir / cache_key[:2]
        cache_file = shard_dir / f"{cache_key}.json"
        legacy_file = self.cache_dir / f"{cache_key}.json"
        read_path = cache_file if cache_file.exists() else (legacy_file if legacy_file.exists() else None)
        if read_path is not None:
            try:
                cached = json.loads(read_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                with self._io_lock:
                    read_path.unlink(missing_ok=True)
                cached = None
        else:
            cached = None
        if (
            isinstance(cached, dict)
            and isinstance(cached.get("parsed_json"), dict)
            and isinstance(cached.get("raw_text"), str)
            and isinstance(cached.get("model"), str)
            and isinstance(cached.get("provider"), str)
        ):
            self._record_raw_response(role, cache_key, cached["raw_text"], 0, cache_hit=True)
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
        elif read_path is not None and cached is not None:
            with self._io_lock:
                read_path.unlink(missing_ok=True)

        resp = self.inner.complete_json(
            role=role,
            prompt=prompt,
            prompt_version=prompt_version,
            image_paths=image_paths,
            extra_context=extra_context,
            temperature=temperature,
            seed=seed,
        )
        with self._io_lock:
            _atomic_write_text(
                cache_file,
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
            )
        return resp


class FixtureVLMProvider(VLMProvider):
    """Offline deterministic fixture provider strictly for unit/integration tests."""

    provider_name = "fixture_test_only"

    def __init__(
        self,
        responses_by_role: dict[str, list[dict[str, Any]] | dict[str, Any]],
        model: str = "fixture-vlm",
        raw_log_dir: Path | None = None,
    ) -> None:
        super().__init__(model=model, timeout_seconds=5, max_retries=0, raw_log_dir=raw_log_dir)
        self._responses = responses_by_role
        self._cursors: dict[str, int] = {}
        self._lock = threading.Lock()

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
        cache_key = compute_vlm_cache_key(
            role=role,
            prompt=prompt,
            prompt_version=prompt_version,
            model=self.model,
            provider=self.provider_name,
            img_hashes=img_hashes,
            extra_context=extra_context,
            temperature=temperature,
            seed=seed,
        )
        entry = self._responses.get(role)
        if entry is None:
            raise KeyError(f"No fixture response registered for role={role!r}")
        if isinstance(entry, list):
            with self._lock:
                idx = self._cursors.get(role, 0)
                payload = entry[min(idx, len(entry) - 1)]
                self._cursors[role] = idx + 1
        else:
            payload = entry
        raw = json.dumps(payload, ensure_ascii=False)
        self._record_raw_response(role, cache_key, raw, 1, cache_hit=False)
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


def create_vlm_provider(
    vlm_cfg: VisionConfig,
    role: str = "fit_critic",
    cache_dir: Path | None = None,
    raw_log_dir: Path | None = None,
) -> VLMProvider:
    """Instantiate a real production VLM provider from config (fails fast if model_<role> is unset)."""
    model_attr = f"model_{role}"
    model = str(getattr(vlm_cfg, model_attr, "") or "").strip()
    if not model:
        raise ValueError(
            f"Unconfigured VLM model for role={role!r}: set vision.{model_attr} in mogu.toml before running Vision Agents."
        )

    prov = vlm_cfg.provider.lower()
    endpoint = str(getattr(vlm_cfg, "endpoint", "") or "").strip()
    api_key_env = str(getattr(vlm_cfg, "api_key_env", "") or "").strip()
    timeout_seconds = int(getattr(vlm_cfg, "timeout_seconds", 120) or 120)
    raw_max_retries = getattr(vlm_cfg, "max_retries", None)
    max_retries = 2 if raw_max_retries is None else int(raw_max_retries)

    if prov in ("openai", "openai_compatible", "local_http", "gemini_openai"):
        inner: VLMProvider = OpenAICompatibleVLMProvider(
            model=model,
            endpoint=endpoint or "https://api.openai.com/v1/chat/completions",
            api_key_env=api_key_env or "OPENAI_API_KEY",
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            raw_log_dir=raw_log_dir,
        )
    elif prov == "anthropic":
        inner = AnthropicVLMProvider(
            model=model,
            endpoint=endpoint or "https://api.anthropic.com/v1/messages",
            api_key_env=api_key_env or "ANTHROPIC_API_KEY",
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            raw_log_dir=raw_log_dir,
        )
    else:
        raise ValueError(f"Unsupported production VLM provider: {vlm_cfg.provider!r}")

    if cache_dir is not None:
        return CachedVLMProvider(inner, cache_dir=cache_dir, raw_log_dir=raw_log_dir)
    return inner
