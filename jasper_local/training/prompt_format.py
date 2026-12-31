"""Formateador ChatML + <tools> único y generador de runtime_config.json para llama.cpp."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


def get_canonical_tools() -> list[dict[str, Any]]:
    """Devuelve las definiciones oficiales del ToolRegistry (sin tocar el disco si no hace falta)."""
    import tempfile

    from tools import build_default_registry

    with tempfile.TemporaryDirectory() as tmp:
        registry = build_default_registry(Path(tmp))
        return registry.to_llm_tools()


def render_tools_block(tools: list[dict[str, Any]]) -> str:
    if not tools:
        return ""
    lines = [
        "# Tools",
        "You may call one or more functions to assist with the user query.",
        "You are provided with function signatures within <tools></tools> XML tags:",
        "<tools>",
    ]
    for t in tools:
        lines.append(json.dumps(t, ensure_ascii=False))
    lines.extend(
        [
            "</tools>",
            "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:",
            "<tool_call>",
            '{"name": <function-name>, "arguments": <args-json-object>}',
            "</tool_call>",
        ]
    )
    return "\n".join(lines)


def format_qwen3_chatml(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    include_tools_in_system: bool = True,
) -> str:
    """
    Convierte una conversación (system/user/assistant/tool + tool_calls) en el formato
    ChatML exacto utilizado por Qwen3 y Unsloth SFT.
    """
    blocks: list[str] = []
    tools_block = render_tools_block(tools or []) if include_tools_in_system else ""
    system_injected = False

    for msg in messages:
        role = str(msg.get("role") or "user").strip().lower()
        content = str(msg.get("content") or "").strip()
        tool_calls = msg.get("tool_calls") or []

        if role == "system":
            sys_content = f"{content}\n\n{tools_block}" if (tools_block and not system_injected) else content
            system_injected = True
            blocks.append(f"<|im_start|>system\n{sys_content}<|im_end|>")
        elif role == "assistant" and tool_calls:
            parts: list[str] = []
            if content:
                parts.append(content)
            for call in tool_calls:
                fn = call.get("function") or {}
                payload = json.dumps(
                    {
                        "name": fn.get("name", ""),
                        "arguments": fn.get("arguments", {}) if isinstance(fn.get("arguments"), dict) else {},
                    },
                    ensure_ascii=False,
                )
                parts.append(f"<tool_call>\n{payload}\n</tool_call>")
            blocks.append(f"<|im_start|>assistant\n{chr(10).join(parts)}<|im_end|>")
        elif role == "tool":
            name = str(msg.get("name") or msg.get("tool_name") or "tool")
            payload = json.dumps({"name": name, "result": content}, ensure_ascii=False)
            blocks.append(f"<|im_start|>user\n<tool_response>\n{payload}\n</tool_response><|im_end|>")
        else:
            blocks.append(f"<|im_start|>{role}\n{content}<|im_end|>")

    if tools_block and not system_injected:
        blocks.insert(0, f"<|im_start|>system\n{tools_block}<|im_end|>")

    return "\n".join(blocks) + "\n"


def render_runtime_config(
    gguf_filename: str = "./jasper-qwen3-vl-q4_k_m.gguf",
    mmproj_filename: str | None = None,
    num_ctx: int = 8192,
    temperature: float = 0.25,
    quant: str = "q4_k_m",
    model_size: str = "8b",
) -> dict[str, Any]:
    """Genera metadatos de arranque directo para `llama-server` (llama.cpp)."""
    return {
        "engine": "llama.cpp",
        "alias": "jasper-qwen3-vl",
        "model_file": gguf_filename,
        "mmproj_file": mmproj_filename,
        "model_size": model_size,
        "quantization": quant,
        "num_ctx": int(num_ctx),
        "temperature": float(temperature),
        "jinja": True,
        "recommended_env": {
            "JASPER_MODEL": "jasper-qwen3-vl",
            "JASPER_LLM_URL": "http://127.0.0.1:8080",
            "JASPER_AUTO_START_LLM": "true",
            "JASPER_MODELS_DIR": "models",
        },
    }
