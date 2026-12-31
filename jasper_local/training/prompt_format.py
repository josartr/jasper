"""Formateador ChatML + <tools> único compartido por inferencia, entrenamiento QLoRA/DPO y Modelfile."""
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
        return registry.to_ollama_tools()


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
    ChatML exacto utilizado por Qwen3, Unsloth SFT y Ollama Modelfile.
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


def render_modelfile(
    gguf_filename: str = "./jasper-qwen3-vl-q4_k_m.gguf",
    system_prompt: str | None = None,
    num_ctx: int = 8192,
    temperature: float = 0.25,
    mmproj_filename: str | None = None,
) -> str:
    """Genera un Modelfile de Ollama 100% alineado con format_qwen3_chatml."""
    if system_prompt is None:
        from config import SYSTEM_PROMPT

        system_prompt = SYSTEM_PROMPT

    escaped_sys = system_prompt.replace('"""', '\\"\\"\\"')
    from_block = f"FROM {gguf_filename}"
    if mmproj_filename:
        from_block += f"\nFROM {mmproj_filename}"

    return f'''# Modelfile generado automáticamente por J.A.S.P.E.R. v2
# Uso en consola (dentro de jasper_local/training/):
#   ollama create jasper-qwen3-vl -f Modelfile

{from_block}

PARAMETER num_ctx {num_ctx}
PARAMETER temperature {temperature}
PARAMETER top_p 0.85
PARAMETER repeat_penalty 1.1
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"

TEMPLATE """{{{{- range $i, $_ := .Messages }}}}
{{{{- $last := eq (len (slice $.Messages $i)) 1 }}}}
{{{{- if eq .Role "system" }}}}<|im_start|>system
{{{{ .Content }}}}<|im_end|>
{{{{- else if eq .Role "user" }}}}<|im_start|>user
{{{{ .Content }}}}<|im_end|>
{{{{- else if eq .Role "assistant" }}}}<|im_start|>assistant
{{{{ .Content }}}}{{{{ if .ToolCalls }}}}{{{{- range .ToolCalls }}}}
<tool_call>
{{"name": "{{{{ .Function.Name }}}}", "arguments": {{{{ .Function.Arguments }}}}}}
</tool_call>{{{{- end }}}}{{{{ end }}}}{{{{ if not $last }}}}<|im_end|>
{{{{- end }}}}
{{{{- else if eq .Role "tool" }}}}<|im_start|>user
<tool_response>
{{"name": "{{{{ .ToolName }}}}", "result": {{{{ json .Content }}}}}}
</tool_response><|im_end|>
{{{{- end }}}}{{{{- end }}}}<|im_start|>assistant
"""

SYSTEM """{escaped_sys}"""
'''
