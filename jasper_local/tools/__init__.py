"""Paquete de herramientas locales y MCP de J.A.S.P.E.R."""
from __future__ import annotations

from pathlib import Path

from tools.engineering_tools import register_engineering_tools
from tools.life_tools import register_life_tools
from tools.memory_tools import register_memory_tools
from tools.registry import ToolContext, ToolRegistry, ToolSpec
from tools.system_tools import register_system_tools
from tools.workspace_tools import register_workspace_tools


def build_default_registry(workspace_root: Path) -> ToolRegistry:
    """Construye el registro canónico con todas las herramientas integradas."""
    registry = ToolRegistry()
    register_system_tools(registry)
    register_workspace_tools(registry, workspace_root)
    register_engineering_tools(registry, workspace_root)
    register_memory_tools(registry)
    register_life_tools(registry)
    return registry


__all__ = [
    "ToolContext",
    "ToolRegistry",
    "ToolSpec",
    "build_default_registry",
]
