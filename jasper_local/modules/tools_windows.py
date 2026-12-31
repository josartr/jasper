"""Capa de compatibilidad que re-exporta utilidades de herramientas Windows/sistema."""
from __future__ import annotations

from config import CONFIG
from tools.system_tools import (
    PROCESOS_CRITICOS_BLOQUEADOS,
    PROGRAMAS_AUTORIZADOS_WINDOWS as PROGRAMAS_AUTORIZADOS,
    collect_telemetry_snapshot,
)
from tools.workspace_tools import (
    analyze_syntax_report,
    ensure_workspace_initialized,
    list_workspace_entries,
    read_workspace_file_data,
    resolve_workspace_path,
    write_workspace_file_data,
)

WORKSPACE_ROOT = CONFIG.workspace_dir.resolve()

__all__ = [
    "PROCESOS_CRITICOS_BLOQUEADOS",
    "PROGRAMAS_AUTORIZADOS",
    "WORKSPACE_ROOT",
    "analyze_syntax_report",
    "collect_telemetry_snapshot",
    "ensure_workspace_initialized",
    "list_workspace_entries",
    "read_workspace_file_data",
    "resolve_workspace_path",
    "write_workspace_file_data",
]
