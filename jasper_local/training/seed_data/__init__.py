"""Helpers compartidos para construir datasets curados SFT/DPO de J.A.S.P.E.R. v2."""
from __future__ import annotations

from typing import Any

from config import SYSTEM_PROMPT


def tc(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name, "arguments": arguments or {}}}


def conv(*turns: dict[str, Any]) -> dict[str, Any]:
    return {"messages": [{"role": "system", "content": SYSTEM_PROMPT}, *turns]}


def u(text: str) -> dict[str, Any]:
    return {"role": "user", "content": text}


def a(text: str, calls: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": text}
    if calls:
        msg["tool_calls"] = calls
    return msg


def t(name: str, content: str) -> dict[str, Any]:
    return {"role": "tool", "tool_name": name, "content": content}


__all__ = ["SYSTEM_PROMPT", "tc", "conv", "u", "a", "t"]
