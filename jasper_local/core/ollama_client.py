"""Cliente HTTP local para Ollama (streaming NDJSON, thinking Qwen3, tools y embeddings)."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Iterator
from urllib.parse import urlsplit


def _validate_localhost_url(host: str) -> str:
    cleaned = host.strip().rstrip("/")
    parsed = urlsplit(cleaned)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in {
        "localhost",
        "127.0.0.1",
        "::1",
    }:
        raise ValueError(f"OLLAMA_HOST debe apuntar a localhost/127.0.0.1/::1 (recibido: {host!r}).")
    return cleaned


@dataclass
class StreamChunk:
    """Fragmento incremental devuelto por chat_stream."""

    content: str = ""
    thinking: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    done: bool = False
    prompt_eval_count: int = 0
    eval_count: int = 0
    total_duration_ns: int = 0


@dataclass
class OllamaResponse:
    """Respuesta completa acumulada de /api/chat."""

    role: str = "assistant"
    content: str = ""
    thinking: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    prompt_eval_count: int = 0
    eval_count: int = 0
    total_duration_ns: int = 0

    def to_message_dict(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            msg["tool_calls"] = self.tool_calls
        return msg


class ThinkTagSplitter:
    """
    Separa etiquetas `<think>...</think>` en streaming para que el razonamiento interno
    de Qwen3 nunca contamine la respuesta final ni la síntesis TTS.
    """

    OPEN_TAG = "<think>"
    CLOSE_TAG = "</think>"

    def __init__(self) -> None:
        self._inside = False
        self._buffer = ""

    def feed(self, text: str) -> tuple[str, str]:
        if not text:
            return "", ""
        self._buffer += text
        visible_parts: list[str] = []
        think_parts: list[str] = []

        while self._buffer:
            if self._inside:
                close_idx = self._buffer.find(self.CLOSE_TAG)
                if close_idx != -1:
                    think_parts.append(self._buffer[:close_idx])
                    self._buffer = self._buffer[close_idx + len(self.CLOSE_TAG) :]
                    self._inside = False
                    continue
                # Conservar posible prefijo parcial de </think>
                safe_len = max(0, len(self._buffer) - len(self.CLOSE_TAG) + 1)
                if safe_len > 0:
                    think_parts.append(self._buffer[:safe_len])
                    self._buffer = self._buffer[safe_len:]
                break
            else:
                open_idx = self._buffer.find(self.OPEN_TAG)
                if open_idx != -1:
                    visible_parts.append(self._buffer[:open_idx])
                    self._buffer = self._buffer[open_idx + len(self.OPEN_TAG) :]
                    self._inside = True
                    continue
                # Conservar posible prefijo parcial de <think>
                safe_len = max(0, len(self._buffer) - len(self.OPEN_TAG) + 1)
                if safe_len > 0:
                    visible_parts.append(self._buffer[:safe_len])
                    self._buffer = self._buffer[safe_len:]
                break

        return "".join(visible_parts), "".join(think_parts)

    def flush(self) -> tuple[str, str]:
        rem = self._buffer
        self._buffer = ""
        if self._inside:
            self._inside = False
            return "", rem
        return rem, ""


def _normalize_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    if not isinstance(raw_calls, list):
        return normalized
    for call in raw_calls:
        if not isinstance(call, dict):
            continue
        fn = call.get("function") or {}
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        if not isinstance(args, dict):
            args = {}
        normalized.append(
            {
                "type": "function",
                "function": {"name": name, "arguments": args},
            }
        )
    return normalized


class OllamaClient:
    """
    Cliente ligero de stdlib hacia Ollama local (`127.0.0.1:11434`).
    No requiere `ollama` ni `httpx` para funcionar, con reintentos y streaming NDJSON.
    """

    def __init__(
        self,
        host: str = "http://127.0.0.1:11434",
        timeout_sec: float = 180.0,
        max_retries: int = 2,
    ) -> None:
        self.host = _validate_localhost_url(host)
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries

    def _open_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> Any:
        url = f"{self.host}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        eff_timeout = timeout if timeout is not None else self.timeout_sec

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return urllib.request.urlopen(req, timeout=eff_timeout)
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code in {502, 503, 504} and attempt < self.max_retries:
                    time.sleep(0.4 * (2**attempt))
                    continue
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", errors="ignore")[:300]
                except Exception:
                    pass
                raise RuntimeError(f"Ollama HTTP {exc.code}: {detail or exc.reason}") from exc
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                last_exc = exc
                is_timeout = isinstance(exc, TimeoutError) or isinstance(
                    getattr(exc, "reason", None), TimeoutError
                )
                if is_timeout and method.upper() == "POST":
                    raise RuntimeError(f"Ollama no responde en {self.host}: {exc}") from exc
                if attempt < self.max_retries:
                    time.sleep(0.4 * (2**attempt))
                    continue
                raise RuntimeError(f"Ollama no responde en {self.host}: {exc}") from exc
        raise RuntimeError(f"Fallo conectando con Ollama en {self.host}: {last_exc}")

    def warmup_model(
        self, model_name: str, keep_alive: str = "15m", timeout: float = 120.0
    ) -> bool:
        """Precarga el modelo en RAM/VRAM sin generar tokens para evitar timeouts en frío."""
        try:
            with self._open_json(
                "POST",
                "/api/chat",
                payload={
                    "model": model_name,
                    "messages": [],
                    "keep_alive": keep_alive,
                    "stream": False,
                },
                timeout=timeout,
            ) as resp:
                resp.read()
            return True
        except Exception:
            return False

    def unload_model(self, model_name: str, timeout: float = 15.0) -> None:
        """Descarga un modelo de RAM/VRAM enviando keep_alive=0 (silencioso ante error)."""
        try:
            with self._open_json(
                "POST",
                "/api/chat",
                payload={"model": model_name, "messages": [], "keep_alive": 0, "stream": False},
                timeout=timeout,
            ) as resp:
                resp.read()
        except Exception:
            pass

    def list_models(self, timeout: float = 4.0) -> list[dict[str, Any]]:
        """Lista modelos instalados en Ollama (/api/tags)."""
        with self._open_json("GET", "/api/tags", timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = data.get("models") or []
        results: list[dict[str, Any]] = []
        for item in models:
            if not isinstance(item, dict):
                continue
            details = item.get("details") or {}
            size_bytes = int(item.get("size") or 0)
            results.append(
                {
                    "name": str(item.get("name") or item.get("model") or "desconocido"),
                    "sizeGb": round(size_bytes / (1024**3), 2),
                    "parameterSize": details.get("parameter_size"),
                    "quantization": details.get("quantization_level"),
                }
            )
        return results

    def has_model(self, model_name: str) -> bool:
        models = self.list_models()
        return any(
            m["name"] == model_name or m["name"].startswith(f"{model_name}:")
            for m in models
        )

    def chat_stream(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        options: dict[str, Any] | None = None,
        keep_alive: str = "15m",
        think: bool | None = None,
    ) -> Iterator[StreamChunk]:
        """Realiza streaming NDJSON contra /api/chat separando `<think>` del texto final."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "keep_alive": keep_alive,
            "options": options or {},
        }
        if tools:
            payload["tools"] = tools
        if think is not None:
            payload["think"] = think

        splitter = ThinkTagSplitter()
        with self._open_json("POST", "/api/chat", payload=payload) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if data.get("error"):
                    raise RuntimeError(f"Ollama error: {data['error']}")

                msg = data.get("message") or {}
                raw_content = str(msg.get("content") or "")
                raw_thinking = str(msg.get("thinking") or "")
                vis, split_think = splitter.feed(raw_content)
                tool_calls = _normalize_tool_calls(msg.get("tool_calls"))
                done = bool(data.get("done"))

                if done:
                    flush_vis, flush_think = splitter.flush()
                    vis += flush_vis
                    split_think += flush_think

                yield StreamChunk(
                    content=vis,
                    thinking=raw_thinking + split_think,
                    tool_calls=tool_calls,
                    done=done,
                    prompt_eval_count=int(data.get("prompt_eval_count") or 0),
                    eval_count=int(data.get("eval_count") or 0),
                    total_duration_ns=int(data.get("total_duration") or 0),
                )

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        options: dict[str, Any] | None = None,
        keep_alive: str = "15m",
        think: bool | None = None,
    ) -> OllamaResponse:
        """Llamada síncrona acumulando el streaming de chat_stream."""
        content_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        prompt_tokens = 0
        eval_tokens = 0
        duration_ns = 0

        for chunk in self.chat_stream(
            model=model,
            messages=messages,
            tools=tools,
            options=options,
            keep_alive=keep_alive,
            think=think,
        ):
            if chunk.content:
                content_parts.append(chunk.content)
            if chunk.thinking:
                thinking_parts.append(chunk.thinking)
            if chunk.tool_calls:
                tool_calls.extend(chunk.tool_calls)
            if chunk.done:
                prompt_tokens = chunk.prompt_eval_count
                eval_tokens = chunk.eval_count
                duration_ns = chunk.total_duration_ns

        return OllamaResponse(
            role="assistant",
            content="".join(content_parts),
            thinking="".join(thinking_parts),
            tool_calls=tool_calls,
            prompt_eval_count=prompt_tokens,
            eval_count=eval_tokens,
            total_duration_ns=duration_ns,
        )

    def embed(self, text: str, model: str = "nomic-embed-text", timeout: float = 10.0) -> list[float] | None:
        """Calcula embeddings locales vía /api/embed; devuelve None si no está disponible."""
        cleaned = (text or "").strip()
        if not cleaned or not model:
            return None
        try:
            with self._open_json(
                "POST",
                "/api/embed",
                payload={"model": model, "input": cleaned},
                timeout=timeout,
            ) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            embeddings = data.get("embeddings")
            if isinstance(embeddings, list) and embeddings and isinstance(embeddings[0], list):
                return [float(x) for x in embeddings[0]]
            single = data.get("embedding")
            if isinstance(single, list) and single:
                return [float(x) for x in single]
        except Exception:
            return None
        return None
