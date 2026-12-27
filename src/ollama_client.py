"""Direct HTTP client for a local Ollama server."""

from __future__ import annotations

import json
import logging
from typing import Any, Iterator, Optional

import requests

logger = logging.getLogger(__name__)


class OllamaError(RuntimeError):
    """Base error for Ollama client failures."""


class OllamaConnectionError(OllamaError):
    """Raised when the local Ollama server cannot be reached."""


class OllamaTimeoutError(OllamaError):
    """Raised when an Ollama generation request times out."""


def _model_matches(target: str, available: str) -> bool:
    if target == available:
        return True
    target_norm = target if ":" in target else f"{target}:latest"
    avail_norm = available if ":" in available else f"{available}:latest"
    return target_norm == avail_norm


class OllamaClient:
    """Thin client around Ollama's /api/tags and /api/chat endpoints."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen2.5:7b",
        timeout: int = 300,
        think: Optional[bool | str] = "auto",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.think = think
        self._capabilities_cache: dict[str, set[str]] = {}

    def _unreachable_message(self, model: Optional[str] = None) -> str:
        name = model or self.model
        return f"Ollama isn't reachable — start it and run `ollama pull {name}`."

    def list_models(self) -> list[str]:
        """Return model names reported by GET /api/tags."""
        resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
        resp.raise_for_status()
        payload = resp.json()
        return [m.get("name", "") for m in payload.get("models", []) if m.get("name")]

    def health(self) -> tuple[bool, list[str]]:
        """Check server reachability and return (reachable, installed_models)."""
        try:
            return True, self.list_models()
        except Exception as exc:
            logger.debug("Ollama health check failed: %s", exc)
            return False, []

    def capabilities_for_model(self, model: Optional[str] = None) -> set[str]:
        """Return Ollama-reported capabilities for a model, empty if unavailable."""
        target = model or self.model
        if target in self._capabilities_cache:
            return self._capabilities_cache[target]
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            resp.raise_for_status()
            for entry in resp.json().get("models", []):
                name = entry.get("name", "")
                if name and _model_matches(target, name):
                    caps = set(entry.get("capabilities") or [])
                    self._capabilities_cache[target] = caps
                    return caps
        except Exception as exc:
            logger.debug("Could not inspect capabilities for %s: %s", target, exc)
        self._capabilities_cache[target] = set()
        return set()

    def resolve_think(
        self,
        think: Optional[bool | str] = None,
        model: Optional[str] = None,
    ) -> bool:
        """Resolve 'auto' thinking mode using the model's advertised capabilities."""
        setting = self.think if think is None else think
        target = model or self.model
        if isinstance(setting, bool):
            return setting
        normalized = str(setting or "false").strip().lower()
        if normalized == "true":
            return True
        if normalized == "auto":
            return "thinking" in self.capabilities_for_model(target)
        return False

    def check_model(self, model: Optional[str] = None) -> tuple[bool, bool]:
        """Return (reachable, model_available)."""
        target = model or self.model
        reachable, models = self.health()
        if not reachable:
            return False, False
        present = any(_model_matches(target, m) for m in models)
        return True, present

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.2,
        num_ctx: int = 8192,
        think: Optional[bool | str] = None,
    ) -> Iterator[str]:
        """Stream assistant message chunks from POST /api/chat."""
        target = model or self.model
        active_think = self.resolve_think(think, target)
        payload: dict[str, Any] = {
            "model": target,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": temperature,
                "num_ctx": num_ctx,
            },
        }
        if active_think is not None:
            payload["think"] = active_think
        try:
            with requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                stream=True,
                timeout=self.timeout,
            ) as resp:
                if resp.status_code == 404:
                    raise OllamaError(
                        f"Model '{target}' is not pulled. Run `ollama pull {target}`."
                    )
                resp.raise_for_status()
                for line in resp.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    data = json.loads(line)
                    if "error" in data:
                        raise OllamaError(str(data["error"]))
                    message = data.get("message") or {}
                    content = message.get("content", "")
                    if content:
                        yield content
                    if data.get("done"):
                        break
        except requests.exceptions.ConnectionError as exc:
            raise OllamaConnectionError(self._unreachable_message(target)) from exc
        except requests.exceptions.Timeout as exc:
            raise OllamaTimeoutError(
                "Ollama timed out while generating the response. Try again or switch "
                "to a smaller model (e.g. `llama3.2:3b`)."
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise OllamaError(f"Ollama request failed: {exc}") from exc

    def chat(
        self,
        messages: list[dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.0,
        num_ctx: int = 8192,
        think: Optional[bool | str] = None,
    ) -> str:
        """Non-streaming chat helper returning the full response text."""
        target = model or self.model
        active_think = self.resolve_think(think, target)
        payload: dict[str, Any] = {
            "model": target,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_ctx": num_ctx,
            },
        }
        if active_think is not None:
            payload["think"] = active_think
        try:
            resp = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout,
            )
            if resp.status_code == 404:
                raise OllamaError(
                    f"Model '{target}' is not pulled. Run `ollama pull {target}`."
                )
            resp.raise_for_status()
            data = resp.json()
            if "error" in data:
                raise OllamaError(str(data["error"]))
            return (data.get("message") or {}).get("content", "")
        except requests.exceptions.ConnectionError as exc:
            raise OllamaConnectionError(self._unreachable_message(target)) from exc
        except requests.exceptions.Timeout as exc:
            raise OllamaTimeoutError("Ollama request timed out.") from exc
        except requests.exceptions.RequestException as exc:
            raise OllamaError(f"Ollama request failed: {exc}") from exc
