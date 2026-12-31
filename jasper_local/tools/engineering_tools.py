"""Herramientas de ingeniería: Git y ejecución controlada de comandos (allowlist, shell=False)."""
from __future__ import annotations

import shlex
import subprocess
from pathlib import Path
from typing import Any

from core.policy import RiskLevel
from tools.registry import ToolContext, ToolSpec

ALLOWED_BINARIES: set[str] = {
    "git",
    "pytest",
    "python",
    "python3",
    "node",
    "npm",
    "rg",
    "llama-server",
    "ls",
    "dir",
    "whoami",
}

SHELL_METACHARS = {";", "&&", "||", "|", "`", "$(", ">", "<", "\n", "\r"}

READONLY_GIT_ACTIONS = {"status", "diff", "log", "branch"}
MUTATING_GIT_ACTIONS = {"add", "commit"}

DANGEROUS_PATTERNS = {
    ("git", "push"),
    ("git", "reset"),
    ("git", "clean"),
    ("git", "checkout"),
    ("npm", "install"),
    ("npm", "uninstall"),
}


def register_engineering_tools(registry: Any, workspace_root: Path) -> None:
    root = workspace_root.resolve()

    def _run_safe(argv: list[str], cwd: Path, timeout: int = 20) -> str:
        try:
            proc = subprocess.run(
                argv,
                cwd=str(cwd),
                capture_output=True,
                text=True,
                timeout=timeout,
                shell=False,
            )
            stdout = (proc.stdout or "").strip()[:3000]
            stderr = (proc.stderr or "").strip()[:3000]
            return (
                f"CMD: {' '.join(argv)} | Exit code: {proc.returncode}\n"
                f"STDOUT:\n{stdout or '(vacío)'}\n"
                f"STDERR:\n{stderr or '(sin errores)'}"
            )
        except FileNotFoundError:
            return f"Ejecutable no encontrado en el PATH: '{argv[0]}'."
        except subprocess.TimeoutExpired:
            return f"Comando abortado por timeout ({timeout}s): {' '.join(argv)}"
        except Exception as exc:
            return f"Error ejecutando comando: {exc}"

    def gestionar_git(args: dict[str, Any], ctx: ToolContext) -> str:
        accion = str(args.get("accion") or "status").lower().strip()
        extra = str(args.get("argumento") or "").strip()

        if accion in READONLY_GIT_ACTIONS:
            if accion == "status":
                return _run_safe(["git", "status", "-sb"], root)
            if accion == "diff":
                argv = ["git", "diff", "--stat"] if extra == "stat" else ["git", "diff"]
                if extra and extra != "stat":
                    argv.extend(["--", extra])
                return _run_safe(argv, root)
            if accion == "log":
                return _run_safe(["git", "log", "-n", "10", "--oneline"], root)
            if accion == "branch":
                return _run_safe(["git", "branch", "-vv"], root)

        if accion in MUTATING_GIT_ACTIONS:
            if accion == "commit" and not extra:
                return "Especifica el mensaje del commit en 'argumento'."
            argv = ["git", "add", extra or "."] if accion == "add" else ["git", "commit", "-m", extra]

            def _do_git() -> str:
                return _run_safe(argv, root)

            allowed, msg, req = ctx.policy.require_confirmation(
                session_id=ctx.session_id,
                tool_name="gestionar_git",
                action_label=f"Ejecutar git {accion}",
                target_path=str(root),
                risk_summary=f"Se ejecutará `{' '.join(argv)}` en el repositorio del workspace.",
                risk_enum=RiskLevel.SYSTEM_ACTION,
                args={"accion": accion, "argumento": extra},
                execute_fn=_do_git,
            )
            if not allowed and req is not None and req.status == "pending":
                ctx.pending_confirmation = req
            return msg

        return "Acción git no permitida. Usa: status, diff, log, branch, add o commit."

    def ejecutar_comando(args: dict[str, Any], ctx: ToolContext) -> str:
        if ctx.config is not None and not getattr(ctx.config, "allow_command_execution", True):
            return "Ejecución de comandos desactivada (JASPER_ALLOW_COMMAND_EXECUTION=false)."
        comando = str(args.get("comando") or "").strip()
        if not comando:
            return "Especifica el comando a ejecutar."
        for meta in SHELL_METACHARS:
            if meta in comando:
                return f"Comando bloqueado: contiene operador de shell no permitido ({meta!r})."

        try:
            argv = shlex.split(comando, posix=(Path("/").exists()))
        except ValueError as exc:
            return f"Error parseando comando: {exc}"
        if not argv:
            return "Comando vacío."

        binary = Path(argv[0]).name.lower()
        if binary not in ALLOWED_BINARIES:
            return (
                f"Binario '{binary}' fuera de la lista blanca. "
                f"Permitidos: {', '.join(sorted(ALLOWED_BINARIES))}."
            )

        subcmd = argv[1].lower() if len(argv) > 1 else ""
        is_risky = (binary, subcmd) in DANGEROUS_PATTERNS or binary in {"python", "python3", "node"}
        if binary == "python" or binary == "python3":
            if ctx.config is not None and not getattr(ctx.config, "allow_python_execution", False):
                return (
                    "Ejecución bloqueada: configura JASPER_ALLOW_PYTHON_EXECUTION=true "
                    "para permitir ejecutar scripts Python."
                )

        if is_risky:
            def _do_cmd() -> str:
                return _run_safe(argv, root)

            allowed, msg, req = ctx.policy.require_confirmation(
                session_id=ctx.session_id,
                tool_name="ejecutar_comando",
                action_label=f"Ejecutar `{comando[:60]}`",
                target_path=str(root),
                risk_summary=f"Comando potencialmente mutante: `{comando}` (shell=False, timeout 20s).",
                risk_enum=RiskLevel.SYSTEM_ACTION,
                args={"comando": comando},
                execute_fn=_do_cmd,
            )
            if not allowed and req is not None and req.status == "pending":
                ctx.pending_confirmation = req
            return msg

        return _run_safe(argv, root)

    registry.register(
        ToolSpec(
            name="gestionar_git",
            description="Consulta estado git (status, diff, log, branch) o propone add/commit bajo confirmación de seguridad.",
            parameters={
                "type": "object",
                "properties": {
                    "accion": {"type": "string", "enum": ["status", "diff", "log", "branch", "add", "commit"]},
                    "argumento": {"type": "string", "description": "Archivo, 'stat' o mensaje de commit."},
                },
                "required": ["accion"],
            },
            handler=gestionar_git,
            risk_level=RiskLevel.SYSTEM_ACTION,
            required=["accion"],
        )
    )

    registry.register(
        ToolSpec(
            name="ejecutar_comando",
            description="Ejecuta comandos de ingeniería autorizados sin shell (allowlist: git, pytest, python, node, npm, rg, llama-server, ls, whoami).",
            parameters={
                "type": "object",
                "properties": {
                    "comando": {"type": "string", "description": "Comando simple sin pipes ni redirecciones."},
                },
                "required": ["comando"],
            },
            handler=ejecutar_comando,
            risk_level=RiskLevel.SYSTEM_ACTION,
            required=["comando"],
        )
    )
