"""Cliente HTTP nativo para la Gemini Developer API (SSE, multimodal, function calling y thinking), 100% stdlib."""
from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlsplit

from core.llm_client import LLMResponse, StreamChunk

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_UNSUPPORTED_SCHEMA_KEYS = frozenset(
    {"additionalProperties", "$schema", "default", "examples", "title", "$defs", "definitions"}
)


def _validate_gemini_base_url(url: str) -> str:
    """Valida que la URL base de Gemini use HTTPS y normaliza sin '/' final."""
    cleaned = (url or DEFAULT_GEMINI_BASE_URL).strip().rstrip("/")
    parsed = urlsplit(cleaned)
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"JASPER_GEMINI_BASE_URL contiene un puerto inválido: {url!r}.") from exc
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or (port is not None and not 1 <= port <= 65535)
    ):
        raise ValueError(f"JASPER_GEMINI_BASE_URL debe usar https:// y un host válido (recibido: {url!r}).")
    return cleaned


def _sanitize_schema_for_gemini(schema: Any) -> Any:
    """Elimina recursivamente claves de JSON Schema no soportadas por Gemini functionDeclarations."""
    if isinstance(schema, list):
        return [_sanitize_schema_for_gemini(item) for item in schema]
    if not isinstance(schema, dict):
        return schema

    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key in _UNSUPPORTED_SCHEMA_KEYS:
            continue
        if key == "properties" and isinstance(value, dict):
            out[key] = {str(k): _sanitize_schema_for_gemini(v) for k, v in value.items()}
        elif key == "items":
            out[key] = _sanitize_schema_for_gemini(value)
        elif key == "required" and isinstance(value, list):
            out[key] = [str(r) for r in value]
        elif key == "enum" and isinstance(value, list):
            out[key] = list(value)
        elif key in {"type", "description", "format", "nullable", "minimum", "maximum", "minItems", "maxItems"}:
            out[key] = value
    return out


def _convert_tools_to_gemini(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convierte definiciones de herramientas estilo OpenAI a `functionDeclarations` de Gemini."""
    declarations: list[dict[str, Any]] = []
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if tool.get("type") == "function" else tool
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        decl: dict[str, Any] = {
            "name": name,
            "description": str(fn.get("description") or "").strip(),
        }
        raw_params = fn.get("parameters")
        if isinstance(raw_params, dict):
            sanitized = _sanitize_schema_for_gemini(raw_params)
            if sanitized.get("type") or sanitized.get("properties"):
                decl["parameters"] = sanitized
        declarations.append(decl)
    return [{"functionDeclarations": declarations}] if declarations else []


def _encode_image_inline_data(item: str) -> dict[str, Any] | None:
    """Convierte una ruta local, data URL o base64 crudo en `inlineData` para Gemini."""
    raw = (item or "").strip()
    if not raw:
        return None
    if raw.startswith("data:image/") and ";base64," in raw:
        header, b64 = raw.split(";base64,", 1)
        mime = header[len("data:") :].strip() or "image/jpeg"
        return {"inlineData": {"mimeType": mime, "data": b64.strip()}}
    path = Path(raw)
    if len(raw) < 512 and path.is_file():
        suffix = path.suffix.lower()
        mime = (
            "image/png"
            if suffix == ".png"
            else "image/webp"
            if suffix == ".webp"
            else "image/gif"
            if suffix == ".gif"
            else "image/jpeg"
        )
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        return {"inlineData": {"mimeType": mime, "data": b64}}
    return {"inlineData": {"mimeType": "image/jpeg", "data": raw}}


def _append_turn(contents: list[dict[str, Any]], role: str, parts: list[dict[str, Any]]) -> None:
    if not parts:
        return
    if contents and contents[-1]["role"] == role:
        contents[-1]["parts"].extend(parts)
    else:
        contents.append({"role": role, "parts": list(parts)})


def _convert_messages_to_gemini(
    messages: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Convierte historial interno al par `(systemInstruction, contents)` nativo de Gemini."""
    system_texts: list[str] = []
    contents: list[dict[str, Any]] = []

    for msg in messages or []:
        role = str(msg.get("role") or "user").strip().lower()
        content = str(msg.get("content") or "")

        if role == "system":
            if content.strip():
                system_texts.append(content.strip())
            continue

        if role == "user":
            parts: list[dict[str, Any]] = []
            if content:
                parts.append({"text": content})
            images = msg.get("images") or []
            if isinstance(images, list):
                for img in images:
                    if isinstance(img, str):
                        inline = _encode_image_inline_data(img)
                        if inline is not None:
                            parts.append(inline)
            if not parts:
                parts.append({"text": ""})
            _append_turn(contents, "user", parts)
            continue

        if role == "assistant":
            parts = []
            if content:
                parts.append({"text": content})
            raw_calls = msg.get("tool_calls") or []
            if isinstance(raw_calls, list):
                for call in raw_calls:
                    if not isinstance(call, dict):
                        continue
                    fn = call.get("function") or {}
                    name = str(fn.get("name") or "").strip()
                    if not name:
                        continue
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            parsed = json.loads(args)
                            args = parsed if isinstance(parsed, dict) else {}
                        except json.JSONDecodeError:
                            args = {}
                    elif not isinstance(args, dict):
                        args = {}
                    call_part: dict[str, Any] = {"functionCall": {"name": name, "args": args}}
                    thought_sig = call.get("thought_signature") or call.get("thoughtSignature")
                    if thought_sig:
                        call_part["thoughtSignature"] = str(thought_sig)
                    parts.append(call_part)
            _append_turn(contents, "model", parts)
            continue

        if role == "tool":
            tool_name = str(msg.get("tool_name") or msg.get("name") or "tool").strip() or "tool"
            fn_resp_part = {
                "functionResponse": {
                    "name": tool_name,
                    "response": {"result": content},
                }
            }
            _append_turn(contents, "user", [fn_resp_part])
            continue

        if content:
            _append_turn(contents, "user", [{"text": content}])

    system_instruction = (
        {"parts": [{"text": "\n\n".join(system_texts)}]}
        if system_texts
        else None
    )
    return system_instruction, contents


def _is_thinking_level_model(model_name: str) -> bool:
    low = (model_name or "").lower()
    return any(tok in low for tok in ("gemini-3", "gemini-4", "neon", "helium", "hydrogen", "carbon"))


def _is_legacy_budget_model(model_name: str) -> bool:
    low = (model_name or "").lower()
    return "2.5" in low


def _format_http_error(code: int, body: str, model: str = "") -> str:
    detail = ""
    if body:
        try:
            parsed = json.loads(body)
            err = parsed.get("error")
            if isinstance(err, dict):
                detail = str(err.get("message") or "").strip()
        except json.JSONDecodeError:
            detail = body[:240].strip()

    if code in (401, 403):
        return (
            f"Gemini API rechazó la clave (HTTP {code}). Verifica GEMINI_API_KEY en jasper_local/.env "
            f"(https://aistudio.google.com/apikey). {detail}".strip()
        )
    if code == 404:
        return (
            f"Modelo de Gemini no encontrado: '{model}' (HTTP 404). "
            f"Prueba JASPER_MODEL=gemini-3.5-flash-lite o gemini-3.6-flash. {detail}".strip()
        )
    if code == 429:
        return (
            "Cuota/límite de tasa alcanzado en Gemini API (HTTP 429). "
            f"Espera unos segundos o revisa tu plan en Google AI Studio. {detail}".strip()
        )
    return f"Error HTTP {code} en Gemini API: {detail or 'solicitud rechazada'}"


class GeminiClient:
    """Cliente nativo para Gemini Developer API compatible con la interfaz de `LLMClient`."""

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_GEMINI_BASE_URL,
        timeout_sec: float = 180.0,
        max_retries: int = 2,
    ) -> None:
        cleaned_key = (api_key or "").strip()
        if not cleaned_key:
            raise ValueError(
                "GEMINI_API_KEY es obligatorio cuando JASPER_LLM_PROVIDER=gemini. "
                "Obtén una clave en https://aistudio.google.com/apikey."
            )
        self.api_key = cleaned_key
        self.base_url = _validate_gemini_base_url(base_url)
        self.timeout_sec = float(timeout_sec)
        self.max_retries = max(0, int(max_retries))

    def _clean_model_name(self, model: str) -> str:
        name = (model or "gemini-3.5-flash-lite").strip()
        if name.startswith("models/"):
            name = name[len("models/") :]
        return name

    def _open_request(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
        timeout: float | None = None,
        retry_transient: bool = True,
    ) -> Any:
        url = f"{self.base_url}{path}"
        headers = {
            "x-goog-api-key": self.api_key,
            "User-Agent": "JASPER-Local-Agent/2.0",
        }
        data = None
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"

        attempts = (self.max_retries + 1) if retry_transient else 1
        eff_timeout = float(timeout if timeout is not None else self.timeout_sec)
        last_exc: Exception | None = None

        for attempt in range(attempts):
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            try:
                return urllib.request.urlopen(req, timeout=eff_timeout)
            except urllib.error.HTTPError as exc:
                raw_body = ""
                try:
                    raw_body = exc.read().decode("utf-8", errors="replace")
                except Exception:
                    pass
                if exc.code in (429, 503) and attempt + 1 < attempts:
                    last_exc = RuntimeError(_format_http_error(exc.code, raw_body, model=path))
                    time.sleep(float(2**attempt))
                    continue
                raise RuntimeError(_format_http_error(exc.code, raw_body, model=path)) from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_exc = exc
                if method.upper() == "POST" and not retry_transient:
                    break
                if attempt + 1 < attempts:
                    time.sleep(float(2**attempt))
                    continue
                break

        raise RuntimeError(f"No se pudo conectar con Gemini API ({self.base_url}): {last_exc}") from last_exc

    def list_models(self, timeout: float = 10.0) -> list[dict[str, Any]]:
        with self._open_request("GET", "/models", timeout=timeout, retry_transient=False) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        items = data.get("models") or []
        results: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            methods = item.get("supportedGenerationMethods") or []
            if methods and "generateContent" not in methods:
                continue
            raw_name = str(item.get("name") or "")
            short_name = raw_name[len("models/") :] if raw_name.startswith("models/") else raw_name
            results.append(
                {
                    "name": short_name,
                    "displayName": str(item.get("displayName") or short_name),
                    "ownedBy": "google-gemini",
                }
            )
        return results

    def is_healthy(self, timeout: float = 5.0) -> bool:
        try:
            models = self.list_models(timeout=timeout)
            return bool(models)
        except Exception:
            return False

    def has_model(self, model_name: str) -> bool:
        target = self._clean_model_name(model_name).lower()
        try:
            models = self.list_models(timeout=8.0)
        except Exception:
            return False
        if not models:
            return False
        return any(m["name"].lower() == target or m["name"].lower().startswith(target) for m in models)

    def warmup_model(self, model_name: str) -> bool:
        return True

    def embed(self, text: str, model: str = "", timeout: float = 10.0) -> list[float] | None:
        cleaned = (text or "").strip()
        emb_model = self._clean_model_name(model) if model else ""
        if not cleaned or not emb_model:
            return None
        try:
            with self._open_request(
                "POST",
                f"/models/{emb_model}:embedContent",
                payload={"content": {"parts": [{"text": cleaned}]}},
                timeout=timeout,
                retry_transient=False,
            ) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            values = (data.get("embedding") or {}).get("values")
            if isinstance(values, list) and values:
                return [float(x) for x in values]
        except Exception:
            return None
        return None

    def chat_stream(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        options: dict[str, Any] | None = None,
        think: bool | None = None,
    ) -> Iterator[StreamChunk]:
        """Streaming SSE nativo contra `POST /models/{model}:streamGenerateContent?alt=sse`."""
        clean_model = self._clean_model_name(model)
        opts = options or {}
        system_instruction, contents = _convert_messages_to_gemini(messages)

        payload: dict[str, Any] = {"contents": contents}
        if system_instruction is not None:
            payload["systemInstruction"] = system_instruction

        gemini_tools = _convert_tools_to_gemini(tools or [])
        if gemini_tools:
            payload["tools"] = gemini_tools

        gen_cfg: dict[str, Any] = {}
        if opts.get("temperature") is not None:
            gen_cfg["temperature"] = float(opts["temperature"])
        if opts.get("top_p") is not None:
            gen_cfg["topP"] = float(opts["top_p"])
        if opts.get("top_k") is not None:
            gen_cfg["topK"] = int(opts["top_k"])
        max_out = opts.get("num_predict") if opts.get("num_predict") is not None else opts.get("max_tokens")
        if max_out is not None:
            gen_cfg["maxOutputTokens"] = int(max_out)

        if _is_thinking_level_model(clean_model):
            low_name = clean_model.lower()
            if think is True:
                gen_cfg["thinkingConfig"] = {"thinkingLevel": "high", "includeThoughts": True}
            elif think is False:
                if any(tok in low_name for tok in ("pro", "neon", "hydrogen", "carbon")):
                    gen_cfg["thinkingConfig"] = {"thinkingLevel": "low"}
                else:
                    gen_cfg["thinkingConfig"] = {"thinkingLevel": "low" if gemini_tools else "minimal"}
        elif _is_legacy_budget_model(clean_model):
            if think is True:
                gen_cfg["thinkingConfig"] = {"includeThoughts": True, "thinkingBudget": 2048}
            elif think is False and "pro" not in clean_model.lower():
                gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}

        if gen_cfg:
            payload["generationConfig"] = gen_cfg

        accumulated_calls: list[dict[str, Any]] = []
        prompt_tokens = 0
        eval_tokens = 0
        call_idx = 0

        with self._open_request(
            "POST",
            f"/models/{clean_model}:streamGenerateContent?alt=sse",
            payload=payload,
            retry_transient=True,
        ) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    continue
                try:
                    data = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                if isinstance(data.get("error"), dict):
                    err = data["error"]
                    raise RuntimeError(f"Gemini API error: {err.get('message') or err}")

                usage = data.get("usageMetadata")
                if isinstance(usage, dict):
                    prompt_tokens = int(usage.get("promptTokenCount") or prompt_tokens)
                    eval_tokens = int(usage.get("candidatesTokenCount") or eval_tokens)

                candidates = data.get("candidates") or []
                if not candidates:
                    continue
                content_obj = (candidates[0] or {}).get("content") or {}
                for part in content_obj.get("parts") or []:
                    if not isinstance(part, dict):
                        continue
                    if part.get("thought") is True:
                        t_text = str(part.get("text") or "")
                        if t_text:
                            yield StreamChunk(
                                thinking=t_text,
                                done=False,
                                prompt_eval_count=prompt_tokens,
                                eval_count=eval_tokens,
                            )
                    elif "functionCall" in part and isinstance(part["functionCall"], dict):
                        fc = part["functionCall"]
                        fn_name = str(fc.get("name") or "").strip()
                        if not fn_name:
                            continue
                        call_idx += 1
                        fc_args = fc.get("args")
                        if not isinstance(fc_args, dict):
                            fc_args = {}
                        norm_call: dict[str, Any] = {
                            "id": f"gemini_call_{call_idx}",
                            "function": {"name": fn_name, "arguments": fc_args},
                        }
                        if part.get("thoughtSignature"):
                            norm_call["thought_signature"] = str(part["thoughtSignature"])
                        accumulated_calls.append(norm_call)
                    elif "text" in part:
                        vis = str(part.get("text") or "")
                        if vis:
                            yield StreamChunk(
                                content=vis,
                                done=False,
                                prompt_eval_count=prompt_tokens,
                                eval_count=eval_tokens,
                            )

        yield StreamChunk(
            content="",
            thinking="",
            tool_calls=accumulated_calls,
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

        return LLMResponse(
            role="assistant",
            content="".join(content_parts),
            thinking="".join(thinking_parts),
            tool_calls=tool_calls,
            prompt_eval_count=prompt_tokens,
            eval_count=eval_tokens,
            total_duration_ns=duration_ns,
        )
