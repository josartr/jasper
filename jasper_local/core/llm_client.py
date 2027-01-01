"""Cliente HTTP local OpenAI-compatible para llama.cpp (`llama-server`), 100% stdlib."""
from __future__ import annotations

import base64
import json
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlsplit

_TOOL_CALL_XML_RE = re.compile(r"<tool_call>\s*(\{[\s\S]*?\})\s*</tool_call>")


def _validate_localhost_url(url: str) -> str:
    """Valida que el endpoint LLM apunte únicamente a loopback local y normaliza sin /v1."""
    return _validate_llm_url(url, allow_remote=False, api_key="")


def _validate_llm_url(
    url: str,
    *,
    allow_remote: bool = False,
    api_key: str = "",
) -> str:
    """Valida el endpoint LLM (loopback por defecto; remoto solo con allow_remote=True, HTTPS y api_key)."""
    cleaned = (url or "").strip().rstrip("/")
    parsed = urlsplit(cleaned)
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"JASPER_LLM_URL contiene un puerto inválido: {url!r}.") from exc
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or (port is not None and not 1 <= port <= 65535)
    ):
        raise ValueError(
            f"JASPER_LLM_URL debe apuntar a localhost/127.0.0.1/::1 o a un HTTPS remoto válido (recibido: {url!r})."
        )
    path = parsed.path.rstrip("/")
    if path == "/v1":
        path = ""
    elif path not in {"", "/"}:
        raise ValueError(
            f"JASPER_LLM_URL no debe incluir rutas distintas de /v1 (recibido: {url!r})."
        )
    is_local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    if not is_local:
        if not allow_remote:
            raise ValueError(
                f"JASPER_LLM_URL debe apuntar a localhost/127.0.0.1/::1 (recibido: {url!r}). "
                "Activa JASPER_ALLOW_REMOTE_LLM=true para usar un servidor remoto."
            )
        if parsed.scheme != "https":
            raise ValueError("JASPER_LLM_URL remoto debe usar https://.")
        if not (api_key or "").strip():
            raise ValueError("JASPER_LLM_API_KEY es obligatorio para servidores LLM remotos.")
    host_fmt = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
    netloc = f"{host_fmt}:{port}" if port is not None else host_fmt
    return f"{parsed.scheme}://{netloc}{path}"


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
class LLMResponse:
    """Respuesta completa acumulada de /v1/chat/completions."""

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


def _encode_image_to_data_url(item: str) -> str | None:
    """Convierte ruta de archivo, data URL o base64 puro a data URL válido para OpenAI vision."""
    raw = (item or "").strip()
    if not raw:
        return None
    if raw.startswith("data:image/"):
        return raw
    path = Path(raw)
    if len(raw) < 512 and path.is_file():
        suffix = path.suffix.lower()
        mime = "image/png" if suffix == ".png" else "image/webp" if suffix == ".webp" else "image/jpeg"
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{b64}"
    return f"data:image/jpeg;base64,{raw}"


def _convert_messages_to_openai(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convierte historial interno (con `images` y `tool_name`) al formato OpenAI/llama-server."""
    converted: list[dict[str, Any]] = []
    call_counter = 0
    pending_ids: dict[str, deque[str]] = defaultdict(deque)

    for msg in messages:
        role = str(msg.get("role") or "user").strip().lower()
        content = str(msg.get("content") or "")

        if role == "user":
            images = msg.get("images") or []
            if isinstance(images, list) and images:
                parts: list[dict[str, Any]] = [{"type": "text", "text": content}]
                for img in images:
                    if isinstance(img, str):
                        data_url = _encode_image_to_data_url(img)
                        if data_url:
                            parts.append({"type": "image_url", "image_url": {"url": data_url}})
                converted.append({"role": "user", "content": parts})
            else:
                converted.append({"role": "user", "content": content})
        elif role == "assistant":
            raw_calls = msg.get("tool_calls") or []
            out_msg: dict[str, Any] = {"role": "assistant", "content": content}
            if raw_calls:
                norm_calls: list[dict[str, Any]] = []
                for call in raw_calls:
                    if not isinstance(call, dict):
                        continue
                    fn = call.get("function") or {}
                    name = str(fn.get("name") or "").strip()
                    if not name:
                        continue
                    call_counter += 1
                    call_id = str(call.get("id") or f"call_{call_counter}")
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        args_str = args
                    else:
                        args_str = json.dumps(args if isinstance(args, dict) else {}, ensure_ascii=False)
                    pending_ids[name].append(call_id)
                    norm_calls.append(
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": args_str},
                        }
                    )
                if norm_calls:
                    out_msg["tool_calls"] = norm_calls
            converted.append(out_msg)
        elif role == "tool":
            tool_name = str(msg.get("tool_name") or msg.get("name") or "tool").strip()
            call_id = str(msg.get("tool_call_id") or "")
            if not call_id:
                if pending_ids[tool_name]:
                    call_id = pending_ids[tool_name].popleft()
                else:
                    call_counter += 1
                    call_id = f"call_{call_counter}"
            converted.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": tool_name,
                    "content": content,
                }
            )
        else:
            converted.append({"role": role, "content": content})

    return converted


def _parse_args_dict(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        cleaned = raw_args.strip()
        if not cleaned:
            return {}
        try:
            parsed = json.loads(cleaned)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _normalize_accumulated_tool_calls(
    acc: dict[int, dict[str, Any]]
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for idx in sorted(acc):
        item = acc[idx]
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        call_id = str(item.get("id") or f"call_{idx + 1}")
        args = _parse_args_dict(item.get("arguments", ""))
        normalized.append(
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": args},
            }
        )
    return normalized


def _parse_xml_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Fallback para modelos que emiten `<tool_call>{...}</tool_call>` en texto."""
    if not text or "<tool_call>" not in text:
        return text, []
    found: list[dict[str, Any]] = []
    for match in _TOOL_CALL_XML_RE.finditer(text):
        try:
            obj = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        name = str(obj.get("name") or (obj.get("function") or {}).get("name") or "").strip()
        if not name:
            continue
        raw_args = obj.get("arguments")
        if raw_args is None and isinstance(obj.get("function"), dict):
            raw_args = obj["function"].get("arguments")
        found.append(
            {
                "id": f"call_xml_{len(found) + 1}",
                "type": "function",
                "function": {"name": name, "arguments": _parse_args_dict(raw_args)},
            }
        )
    if not found:
        return text, []
    cleaned = _TOOL_CALL_XML_RE.sub("", text).strip()
    return cleaned, found


class LLMClient:
    """
    Cliente ligero de stdlib hacia un servidor local OpenAI-compatible (`llama-server` de llama.cpp).
    Soporta streaming SSE, tool calling fragmentado, visión multimodal y `<think>`/`reasoning_content`.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        timeout_sec: float = 180.0,
        max_retries: int = 2,
        *,
        allow_remote: bool = False,
        api_key: str = "",
    ) -> None:
        self.allow_remote = bool(allow_remote)
        self.api_key = (api_key or "").strip()
        self.base_url = _validate_llm_url(
            base_url,
            allow_remote=self.allow_remote,
            api_key=self.api_key,
        )
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries

    def _open_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> Any:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers: dict[str, str] = {"User-Agent": "JASPER-Local-Agent/2.0"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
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
                raise RuntimeError(f"Servidor LLM HTTP {exc.code}: {detail or exc.reason}") from exc
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                last_exc = exc
                is_timeout = isinstance(exc, TimeoutError) or isinstance(
                    getattr(exc, "reason", None), TimeoutError
                )
                if is_timeout and method.upper() == "POST":
                    raise RuntimeError(f"Servidor LLM no responde en {self.base_url}: {exc}") from exc
                if attempt < self.max_retries:
                    time.sleep(0.4 * (2**attempt))
                    continue
                raise RuntimeError(f"Servidor LLM no responde en {self.base_url}: {exc}") from exc
        raise RuntimeError(f"Fallo conectando con servidor LLM en {self.base_url}: {last_exc}")

    def is_healthy(self, timeout: float = 2.0) -> bool:
        """Comprueba salud del servidor llama-server (/health) o fallback /v1/models."""
        try:
            with self._open_json("GET", "/health", timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="ignore").strip()
                if not raw:
                    return True
                try:
                    data = json.loads(raw)
                    return str(data.get("status", "ok")).lower() == "ok"
                except json.JSONDecodeError:
                    return True
        except Exception:
            try:
                self.list_models(timeout=timeout)
                return True
            except Exception:
                return False

    def warmup_model(self, model_name: str = "", timeout: float = 90.0) -> bool:
        """Espera a que llama-server termine de cargar el modelo GGUF (/health -> ok)."""
        deadline = time.monotonic() + max(1.0, float(timeout))
        while time.monotonic() < deadline:
            if self.is_healthy(timeout=2.0):
                return True
            time.sleep(0.5)
        return False

    def list_models(self, timeout: float = 4.0) -> list[dict[str, Any]]:
        """Lista modelos servidos vía GET /v1/models."""
        with self._open_json("GET", "/v1/models", timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        items = data.get("data") or []
        results: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            meta = item.get("meta") or {}
            size_bytes = int(meta.get("size") or item.get("size") or 0)
            results.append(
                {
                    "name": str(item.get("id") or "local-model"),
                    "sizeGb": round(size_bytes / (1024**3), 2) if size_bytes > 0 else 0.0,
                    "ownedBy": str(item.get("owned_by") or "llamacpp"),
                }
            )
        return results

    def has_model(self, model_name: str) -> bool:
        models = self.list_models()
        if not models:
            return False
        target = (model_name or "").strip().lower()
        if not target:
            return True
        for m in models:
            name = m["name"].lower()
            if name == target or name.startswith(target) or target in name:
                return True
        # En llama-server de modelo único, si hay un modelo cargado se puede usar directamente.
        return len(models) == 1

    def chat_stream(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        options: dict[str, Any] | None = None,
        think: bool | None = None,
    ) -> Iterator[StreamChunk]:
        """Streaming SSE contra POST /v1/chat/completions."""
        opts = options or {}
        payload: dict[str, Any] = {
            "model": model,
            "messages": _convert_messages_to_openai(messages),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if "temperature" in opts and opts["temperature"] is not None:
            payload["temperature"] = float(opts["temperature"])
        if "num_predict" in opts and opts["num_predict"] is not None:
            payload["max_tokens"] = int(opts["num_predict"])
        elif "max_tokens" in opts and opts["max_tokens"] is not None:
            payload["max_tokens"] = int(opts["max_tokens"])
        if tools:
            payload["tools"] = tools
        if think is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": bool(think)}

        splitter = ThinkTagSplitter()
        tool_acc: dict[int, dict[str, Any]] = {}
        full_visible: list[str] = []
        prompt_tokens = 0
        eval_tokens = 0
        done_emitted = False

        with self._open_json("POST", "/v1/chat/completions", payload=payload) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    data = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                if data.get("error"):
                    err_obj = data["error"]
                    err_msg = err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj)
                    raise RuntimeError(f"Servidor LLM error: {err_msg}")

                usage = data.get("usage")
                if isinstance(usage, dict):
                    prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                    eval_tokens = int(usage.get("completion_tokens") or eval_tokens)

                choices = data.get("choices") or []
                if not choices:
                    continue
                choice = choices[0] or {}
                delta = choice.get("delta") or choice.get("message") or {}
                finish_reason = choice.get("finish_reason")

                raw_content = str(delta.get("content") or "")
                raw_thinking = str(delta.get("reasoning_content") or "")
                vis, split_think = splitter.feed(raw_content)

                delta_calls = delta.get("tool_calls") or []
                if isinstance(delta_calls, list):
                    for pos, tc in enumerate(delta_calls):
                        if not isinstance(tc, dict):
                            continue
                        idx = int(tc.get("index", pos))
                        slot = tool_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                        if tc.get("id"):
                            slot["id"] = str(tc["id"])
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["name"] += str(fn["name"])
                        if fn.get("arguments") is not None:
                            arg_part = fn["arguments"]
                            if isinstance(arg_part, dict):
                                slot["arguments"] = json.dumps(arg_part, ensure_ascii=False)
                            else:
                                slot["arguments"] += str(arg_part)

                if vis:
                    full_visible.append(vis)

                if finish_reason is not None:
                    done_emitted = True
                    flush_vis, flush_think = splitter.flush()
                    vis += flush_vis
                    split_think += flush_think
                    if flush_vis:
                        full_visible.append(flush_vis)
                    final_calls = _normalize_accumulated_tool_calls(tool_acc)
                    if not final_calls:
                        _, xml_calls = _parse_xml_tool_calls("".join(full_visible))
                        if xml_calls:
                            final_calls = xml_calls
                    yield StreamChunk(
                        content=vis,
                        thinking=raw_thinking + split_think,
                        tool_calls=final_calls,
                        done=True,
                        prompt_eval_count=prompt_tokens,
                        eval_count=eval_tokens,
                    )
                elif vis or raw_thinking or split_think:
                    yield StreamChunk(
                        content=vis,
                        thinking=raw_thinking + split_think,
                        done=False,
                        prompt_eval_count=prompt_tokens,
                        eval_count=eval_tokens,
                    )

        if not done_emitted:
            flush_vis, flush_think = splitter.flush()
            if flush_vis:
                full_visible.append(flush_vis)
            final_calls = _normalize_accumulated_tool_calls(tool_acc)
            if not final_calls:
                _, xml_calls = _parse_xml_tool_calls("".join(full_visible))
                if xml_calls:
                    final_calls = xml_calls
            yield StreamChunk(
                content=flush_vis,
                thinking=flush_think,
                tool_calls=final_calls,
                done=True,
                prompt_eval_count=prompt_tokens,
                eval_count=eval_tokens,
            )

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        options: dict[str, Any] | None = None,
        think: bool | None = None,
    ) -> LLMResponse:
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

        content = "".join(content_parts)
        if tool_calls and "<tool_call>" in content:
            content, _ = _parse_xml_tool_calls(content)

        return LLMResponse(
            role="assistant",
            content=content,
            thinking="".join(thinking_parts),
            tool_calls=tool_calls,
            prompt_eval_count=prompt_tokens,
            eval_count=eval_tokens,
            total_duration_ns=duration_ns,
        )

    def embed(self, text: str, model: str = "", timeout: float = 10.0) -> list[float] | None:
        """Calcula embeddings locales vía POST /v1/embeddings; devuelve None si no está habilitado."""
        cleaned = (text or "").strip()
        if not cleaned or not model:
            return None
        try:
            with self._open_json(
                "POST",
                "/v1/embeddings",
                payload={"model": model, "input": cleaned},
                timeout=timeout,
            ) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            items = data.get("data")
            if isinstance(items, list) and items and isinstance(items[0], dict):
                emb = items[0].get("embedding")
                if isinstance(emb, list) and emb:
                    return [float(x) for x in emb]
        except Exception:
            return None
        return None
