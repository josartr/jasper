"""Herramientas confinadas en workspace/: archivos, parches, búsqueda, sintaxis y ejecución segura."""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from core.policy import AffectedFileDetail, RiskLevel
from tools.registry import ToolContext, ToolSpec

PROTECTED_EXTENSIONS = {".py", ".cpp", ".h", ".hpp", ".ts", ".tsx", ".js", ".yaml", ".yml", ".json", ".sh"}

SEED_FILES: dict[str, str] = {
    "README.md": """# Espacio de trabajo operativo — J.A.S.P.E.R.

Proyecto local de automatización y telemetría de sensores.

## Estructura
- `src/pipeline.cpp`: Núcleo de ingesta de telemetría (presenta error de compilación pendiente).
- `scripts/monitor.py`: Recolector de métricas en segundo plano.
- `config/system.yaml`: Parámetros de umbral de CPU, memoria y reintentos.
- `logs/build.log`: Último registro de compilación fallida.
- `temp/`: Carpeta temporal con caché y scripts de prueba modificados hoy.
""",
    "src/pipeline.cpp": """#include <iostream>
#include <vector>
#include <string>

struct TelemetryFrame {
  std::string sensorId;
  double value;
  long timestampMs;
};

class IngestionPipeline {
public:
  explicit IngestionPipeline(size_t maxBuffer) : maxBuffer_(maxBuffer) {}

  bool pushFrame(const TelemetryFrame& frame) {
    if (buffer_.size() >= maxBuffer_) {
      return false;
    }
    buffer_.push_back(frame);
    return true;
  }

  double computeAverage() const {
    if (buffer_.empty()) {
      return 0.0;
    }
    double total = 0.0;
    for (const auto& item : buffer_) {
      total += item.value;
    }
    return total / static_cast<double>(buffer_.size());
  }

private:
  size_t maxBuffer_;
  std::vector<TelemetryFrame> buffer_;
}

int main() {
  IngestionPipeline pipeline(128);
  pipeline.pushFrame({"thermal_01", 44.8, 1735584000000});
  pipeline.pushFrame({"thermal_01", 45.2, 1735584001000});
  std::cout << "Promedio térmico: " << pipeline.computeAverage() << std::endl;
  return 0;
}
""",
    "scripts/monitor.py": '''"""Monitor de recursos locales y detección de anomalías."""
import json
import time
from dataclasses import dataclass


@dataclass
class Thresholds:
    cpu_warn_pct: float = 80.0
    ram_warn_pct: float = 85.0
    disk_warn_pct: float = 90.0


def evaluate_snapshot(cpu_pct: float, ram_pct: float, disk_pct: float) -> dict:
    limits = Thresholds()
    alerts = []
    if cpu_pct >= limits.cpu_warn_pct:
        alerts.append(f"CPU por encima del umbral ({cpu_pct:.1f}%)")
    if ram_pct >= limits.ram_warn_pct:
        alerts.append(f"RAM por encima del umbral ({ram_pct:.1f}%)")
    if disk_pct >= limits.disk_warn_pct:
        alerts.append(f"Disco por encima del umbral ({disk_pct:.1f}%)")
    return {
        "timestamp": int(time.time()),
        "nominal": len(alerts) == 0,
        "alerts": alerts,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate_snapshot(14.2, 68.1, 42.0), indent=2, ensure_ascii=False))
''',
    "config/system.yaml": """service:
  name: jasper-local-node
  environment: local-engineering
  polling_interval_ms: 5000

thresholds:
  cpu_warning_percent: 80
  memory_warning_percent: 85
  disk_warning_percent: 90

security:
  require_confirmation_on_delete: true
  protect_source_extensions:
    - .py
    - .cpp
    - .ts
    - .yaml
""",
    "logs/build.log": """[14:12:08] g++ -std=c++20 -Wall -Wextra src/pipeline.cpp -o build/pipeline
src/pipeline.cpp:37:1: error: expected ';' after class definition
   35 |   std::vector<TelemetryFrame> buffer_;
   36 | }
      |  ^
      |  ;
   37 | int main() {
      | ~~~
1 error generated.
[14:12:08] Exit code: 1
""",
    "temp/cache_dump.tmp": "cached_frames=1024\nchecksum=a8f93c11\nstatus=stale\n",
    "temp/calibration_draft.py": (
        "# Borrador de calibración modificado hoy\n"
        "def calibrate_offset(raw: float, drift: float = 0.015) -> float:\n"
        "    return round(raw - drift, 4)\n"
    ),
    "temp/quick_bench.py": (
        "# Benchmark rápido de latencia\n"
        "import time\n"
        "start = time.perf_counter()\n"
        "_ = sum(i * i for i in range(10000))\n"
        "print(f'Elapsed: {(time.perf_counter() - start) * 1000:.2f} ms')\n"
    ),
}


def ensure_workspace_initialized(workspace_root: Path) -> None:
    """Inicializa archivos de ejemplo solo si el directorio workspace está vacío."""
    root = workspace_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        return
    for rel_path, content in SEED_FILES.items():
        full = resolve_workspace_path(root, rel_path)
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(content, encoding="utf-8")


def resolve_workspace_path(workspace_root: Path, rel_path: str) -> Path:
    """Confina estrictamente la ruta dentro de workspace/, bloqueando path traversal y symlinks."""
    root = workspace_root.resolve()
    limpia = (rel_path or "").strip().replace("\\", "/").lstrip("/")
    if "\x00" in limpia:
        raise ValueError("Ruta inválida: contiene caracteres nulos.")
    objetivo = (root / limpia).resolve()
    if objetivo != root and not objetivo.is_relative_to(root):
        raise ValueError(
            f"Acceso denegado: '{rel_path}' intenta salir del directorio confinado workspace/."
        )
    if objetivo.exists():
        real_root = Path(os.path.realpath(root))
        real_target = Path(os.path.realpath(objetivo))
        if real_target != real_root and not real_target.is_relative_to(real_root):
            raise ValueError(
                f"Acceso denegado: enlace simbólico fuera de workspace/: '{rel_path}'."
            )
    return objetivo


def _is_modified_today(mtime_ts: float) -> bool:
    return datetime.fromtimestamp(mtime_ts).date() == date.today()


def list_workspace_entries(workspace_root: Path, rel_path: str = "", recursive: bool = True) -> list[dict[str, Any]]:
    """Devuelve entradas estructuradas para la Consola Web y la herramienta listar."""
    root = workspace_root.resolve()
    ensure_workspace_initialized(root)
    base = resolve_workspace_path(root, rel_path)
    if not base.exists():
        raise ValueError(f"Ruta no encontrada en workspace/: '{rel_path}'.")

    def _meta(p: Path) -> dict[str, Any]:
        st = p.stat()
        return {
            "path": str(p.relative_to(root)).replace("\\", "/"),
            "name": p.name,
            "type": "directory" if p.is_dir() else "file",
            "sizeBytes": 0 if p.is_dir() else st.st_size,
            "extension": "" if p.is_dir() else p.suffix.lower(),
            "modifiedAt": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
            "modifiedToday": _is_modified_today(st.st_mtime),
        }

    if base.is_file():
        return [_meta(base)]

    items: list[dict[str, Any]] = []
    iterator = base.rglob("*") if recursive else base.iterdir()
    for p in iterator:
        if any(part.startswith(".") or part == "__pycache__" for part in p.relative_to(root).parts):
            continue
        items.append(_meta(p))

    items.sort(key=lambda e: (0 if e["type"] == "directory" else 1, e["path"]))
    return items[:250]


def read_workspace_file_data(workspace_root: Path, rel_path: str) -> dict[str, Any]:
    root = workspace_root.resolve()
    full = resolve_workspace_path(root, rel_path)
    if not full.is_file():
        raise ValueError(f"Archivo no encontrado en workspace/: '{rel_path}'.")
    st = full.stat()
    if st.st_size > 512 * 1024:
        raise ValueError(f"Archivo '{rel_path}' excede el límite seguro de 512 KB.")
    content = full.read_text(encoding="utf-8", errors="replace")
    return {
        "path": str(full.relative_to(root)).replace("\\", "/"),
        "content": content,
        "lineCount": len(content.splitlines()),
        "sizeBytes": st.st_size,
        "modifiedAt": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
        "modifiedToday": _is_modified_today(st.st_mtime),
    }


def write_workspace_file_data(workspace_root: Path, rel_path: str, content: str) -> dict[str, Any]:
    root = workspace_root.resolve()
    if not (rel_path or "").strip():
        raise ValueError("Ruta de archivo inválida.")
    if len(content.encode("utf-8")) > 512 * 1024:
        raise ValueError("El contenido excede el límite seguro de 512 KB.")
    full = resolve_workspace_path(root, rel_path)
    if full == root:
        raise ValueError("No se puede sobrescribir la raíz de workspace/.")
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_text(content, encoding="utf-8")
    st = full.stat()
    return {
        "path": str(full.relative_to(root)).replace("\\", "/"),
        "lineCount": len(content.splitlines()),
        "sizeBytes": st.st_size,
        "modifiedAt": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
    }


def _collect_affected(root: Path, objetivo: Path) -> list[AffectedFileDetail]:
    if not objetivo.exists():
        return []
    candidates = [objetivo] if objetivo.is_file() else [p for p in objetivo.rglob("*") if p.is_file()]
    details: list[AffectedFileDetail] = []
    for p in sorted(candidates)[:100]:
        st = p.stat()
        details.append(
            AffectedFileDetail(
                path=str(p.relative_to(root)).replace("\\", "/"),
                extension=p.suffix.lower(),
                sizeBytes=st.st_size,
                modifiedToday=_is_modified_today(st.st_mtime),
                modifiedAt=datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
            )
        )
    return details


def analyze_syntax_report(
    workspace_root: Path, rel_path: str | None = None, code_snippet: str | None = None
) -> dict[str, Any]:
    """Análisis estático real para Python (ast), JSON y balanceo/clases para C++/JS/TS."""
    source = "snippet"
    content = code_snippet or ""
    if rel_path:
        data = read_workspace_file_data(workspace_root, rel_path)
        source = data["path"]
        content = data["content"]

    issues: list[dict[str, Any]] = []
    lines = content.splitlines()
    ext = Path(source).suffix.lower() if rel_path else ""

    if ext == ".py":
        try:
            ast.parse(content, filename=source)
        except SyntaxError as exc:
            issues.append(
                {
                    "line": exc.lineno or 1,
                    "severity": "error",
                    "message": f"SyntaxError: {exc.msg}",
                }
            )
    elif ext == ".json":
        try:
            json.loads(content)
        except json.JSONDecodeError as exc:
            issues.append(
                {
                    "line": exc.lineno,
                    "severity": "error",
                    "message": f"JSON inválido: {exc.msg}",
                }
            )
    else:
        stack: list[tuple[str, int]] = []
        pairs = {")": "(", "]": "[", "}": "{"}
        for idx, line in enumerate(lines, start=1):
            in_str: str | None = None
            escaped = False
            for ch in line:
                if escaped:
                    escaped = False
                    continue
                if ch == "\\":
                    escaped = True
                    continue
                if in_str:
                    if ch == in_str:
                        in_str = None
                    continue
                if ch in {'"', "'"}:
                    in_str = ch
                    continue
                if ch in "([{":
                    stack.append((ch, idx))
                elif ch in pairs:
                    if not stack or stack[-1][0] != pairs[ch]:
                        issues.append(
                            {
                                "line": idx,
                                "severity": "error",
                                "message": f"Delimitador '{ch}' sin apertura correspondiente.",
                            }
                        )
                    else:
                        stack.pop()

            if ext in {".cpp", ".h", ".hpp"} and line.strip() == "}" and not line.startswith(" "):
                inside_class = False
                for j in range(idx - 2, -1, -1):
                    prev = lines[j].strip()
                    if re.match(r"^(class|struct)\s+\w+", prev):
                        inside_class = True
                        break
                    if re.match(r"^(int|void|bool|double|size_t|std::)\s+\w+\s*\(", prev) and not lines[j].startswith(" "):
                        break
                if inside_class:
                    issues.append(
                        {
                            "line": idx,
                            "severity": "error",
                            "message": "Falta punto y coma (';') al cierre de la definición de clase o struct.",
                        }
                    )

        for ch, line_no in stack:
            issues.append(
                {
                    "line": line_no,
                    "severity": "error",
                    "message": f"Delimitador '{ch}' abierto sin cerrar.",
                }
            )

    summary = (
        f"Análisis estático completado en {source}: sin anomalías sintácticas detectadas."
        if not issues
        else f"Se detectaron {len(issues)} anomalía(s) en {source}."
    )
    return {"source": source, "lineCount": len(lines), "issues": issues, "summary": summary}


def _build_handlers(workspace_root: Path) -> list[ToolSpec]:
    root = workspace_root.resolve()

    def gestionar_archivo(args: dict[str, Any], ctx: ToolContext) -> str:
        op = str(args.get("accion") or "").lower().strip()
        ruta = str(args.get("ruta") or "")
        contenido = str(args.get("contenido") or "")
        solo_tmp = bool(args.get("solo_tmp", False))

        try:
            objetivo = resolve_workspace_path(root, ruta)
        except ValueError as exc:
            return str(exc)

        if op == "listar":
            try:
                entries = list_workspace_entries(root, ruta, recursive=True)
            except ValueError as exc:
                return str(exc)
            if not entries:
                return "Directorio vacío."
            lines = []
            for e in entries[:80]:
                if e["type"] == "directory":
                    lines.append(f"{e['path']}/")
                else:
                    marca = " [MODIFICADO HOY]" if e["modifiedToday"] else ""
                    lines.append(f"{e['path']} ({e['sizeBytes']} B){marca}")
            return "\n".join(lines)

        if op == "leer":
            try:
                data = read_workspace_file_data(root, ruta)
            except ValueError as exc:
                return str(exc)
            numbered = "\n".join(
                f"{i + 1:3d} | {line}" for i, line in enumerate(data["content"].splitlines())
            )
            return f"Archivo: {data['path']} ({data['lineCount']} líneas)\n{numbered}"

        if op == "escribir":
            if objetivo == root:
                return "No se puede sobrescribir la raíz de workspace/."
            # Escribir nuevo archivo o sobrescribir existente
            existed = objetivo.exists()
            if not existed:
                res = write_workspace_file_data(root, ruta, contenido)
                return f"Archivo creado en workspace/{res['path']} ({res['lineCount']} líneas, {res['sizeBytes']} bytes)."

            affected = _collect_affected(root, objetivo)
            risk_enum = RiskLevel.DESTRUCTIVE if objetivo.suffix.lower() in PROTECTED_EXTENSIONS else RiskLevel.WORKSPACE_WRITE
            risk_summary = (
                f"Sobrescritura sobre archivo existente '{ruta}' "
                f"({affected[0].sizeBytes} bytes, {'modificado hoy' if affected[0].modifiedToday else 'previo'})."
            )

            def _do_write() -> str:
                res = write_workspace_file_data(root, ruta, contenido)
                return f"Archivo sobrescrito en workspace/{res['path']} ({res['lineCount']} líneas, {res['sizeBytes']} bytes)."

            allowed, msg, req = ctx.policy.require_confirmation(
                session_id=ctx.session_id,
                tool_name="gestionar_archivo",
                action_label=f"Sobrescribir '{ruta}'",
                target_path=ruta,
                risk_summary=risk_summary,
                risk_enum=risk_enum,
                args={"accion": op, "ruta": ruta},
                execute_fn=_do_write,
                affected_files=affected,
            )
            if not allowed and req is not None and req.status == "pending":
                ctx.pending_confirmation = req
            return msg

        if op == "eliminar":
            if objetivo == root or not objetivo.exists():
                return f"Ruta inválida o inexistente para eliminar: '{ruta}'."
            affected = _collect_affected(root, objetivo)
            if not affected:
                return f"No hay archivos que eliminar en '{ruta}'."
            py_today = [a for a in affected if a.extension == ".py" and a.modifiedToday]
            src_files = [a for a in affected if a.extension in PROTECTED_EXTENSIONS]
            if solo_tmp:
                to_delete = [a for a in affected if a.extension == ".tmp"]
                if not to_delete:
                    return f"No se encontraron archivos .tmp en '{ruta}'."
                affected_display = to_delete
                risk_enum = RiskLevel.WORKSPACE_WRITE
                risk_summary = f"Se eliminarán permanentemente {len(to_delete)} archivo(s) .tmp en '{ruta}'."
            elif py_today:
                affected_display = affected
                risk_enum = RiskLevel.DESTRUCTIVE
                risk_summary = (
                    f"La ruta '{ruta}' contiene {len(py_today)} archivo(s) .py modificados hoy "
                    f"({', '.join(p.path for p in py_today)}) además de "
                    f"{len(affected) - len(py_today)} archivo(s) adicional(es). La eliminación es permanente."
                )
            elif src_files:
                affected_display = affected
                risk_enum = RiskLevel.DESTRUCTIVE
                risk_summary = (
                    f"Se eliminarán permanentemente {len(affected)} archivo(s), "
                    f"incluyendo {len(src_files)} archivo(s) de código o configuración."
                )
            else:
                affected_display = affected
                risk_enum = RiskLevel.WORKSPACE_WRITE
                risk_summary = f"Se eliminarán permanentemente {len(affected)} archivo(s) en '{ruta}'."

            def _do_delete() -> str:
                deleted, preserved = 0, 0
                targets = (
                    [objetivo]
                    if objetivo.is_file()
                    else [p for p in objetivo.rglob("*") if p.is_file()]
                )
                for p in targets:
                    if solo_tmp and p.suffix.lower() != ".tmp":
                        preserved += 1
                        continue
                    p.unlink(missing_ok=True)
                    deleted += 1
                return f"Eliminados {deleted} archivo(s) en '{ruta}'; preservados {preserved}."

            allowed, msg, req = ctx.policy.require_confirmation(
                session_id=ctx.session_id,
                tool_name="gestionar_archivo",
                action_label=(
                    f"Limpiar archivos .tmp en '{ruta}'" if solo_tmp else f"Eliminar '{ruta}'"
                ),
                target_path=ruta,
                risk_summary=risk_summary,
                risk_enum=risk_enum,
                args={"accion": op, "ruta": ruta, "solo_tmp": solo_tmp},
                execute_fn=_do_delete,
                affected_files=affected_display,
            )
            if not allowed and req is not None and req.status == "pending":
                ctx.pending_confirmation = req
            return msg

        return f"Acción '{op}' no reconocida. Usa: leer, escribir, listar o eliminar."

    def parchear_archivo(args: dict[str, Any], ctx: ToolContext) -> str:
        ruta = str(args.get("ruta") or "")
        buscar = str(args.get("buscar") or "")
        reemplazar = str(args.get("reemplazar") or "")
        if not buscar:
            return "El parámetro 'buscar' no puede estar vacío."
        try:
            data = read_workspace_file_data(root, ruta)
        except ValueError as exc:
            return str(exc)

        occurrences = data["content"].count(buscar)
        if occurrences == 0:
            return f"No se encontró el fragmento exacto en '{ruta}'. Verifica indentación y saltos de línea."
        if occurrences > 1:
            return f"El fragmento aparece {occurrences} veces en '{ruta}'. Proporciona más contexto para que sea único."

        nuevo = data["content"].replace(buscar, reemplazar, 1)
        objetivo = resolve_workspace_path(root, ruta)
        affected = _collect_affected(root, objetivo)

        def _do_patch() -> str:
            res = write_workspace_file_data(root, ruta, nuevo)
            return f"Parche aplicado en workspace/{res['path']} ({res['lineCount']} líneas, {res['sizeBytes']} bytes)."

        allowed, msg, req = ctx.policy.require_confirmation(
            session_id=ctx.session_id,
            tool_name="parchear_archivo",
            action_label=f"Aplicar parche en '{ruta}'",
            target_path=ruta,
            risk_summary=f"Se reemplazará 1 bloque exacto en '{ruta}' ({len(buscar)} -> {len(reemplazar)} caracteres).",
            risk_enum=RiskLevel.WORKSPACE_WRITE,
            args={"ruta": ruta, "buscar": buscar[:80], "reemplazar": reemplazar[:80]},
            execute_fn=_do_patch,
            affected_files=affected,
        )
        if not allowed and req is not None and req.status == "pending":
            ctx.pending_confirmation = req
        return msg

    def buscar_en_codigo(args: dict[str, Any], ctx: ToolContext) -> str:
        patron = str(args.get("patron") or "").strip()
        subruta = str(args.get("ruta") or "")
        if not patron:
            return "Especifica un patrón de búsqueda."
        try:
            base = resolve_workspace_path(root, subruta)
            regex = re.compile(patron, re.IGNORECASE)
        except re.error:
            regex = re.compile(re.escape(patron), re.IGNORECASE)
        except ValueError as exc:
            return str(exc)

        if not base.exists():
            return f"Ruta no encontrada: '{subruta}'."

        files = [base] if base.is_file() else [p for p in sorted(base.rglob("*")) if p.is_file()]
        hits: list[str] = []
        for p in files:
            if any(part.startswith(".") or part == "__pycache__" for part in p.relative_to(root).parts):
                continue
            try:
                if p.stat().st_size > 256 * 1024:
                    continue
                for line_no, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
                    if regex.search(line):
                        rel = str(p.relative_to(root)).replace("\\", "/")
                        hits.append(f"{rel}:{line_no}: {line.strip()[:140]}")
                        if len(hits) >= 40:
                            return "\n".join(hits) + "\n... (truncado a 40 coincidencias)"
            except OSError:
                continue
        return "\n".join(hits) if hits else f"Sin coincidencias para '{patron}'."

    def analizar_sintaxis(args: dict[str, Any], ctx: ToolContext) -> str:
        ruta = args.get("ruta")
        codigo = args.get("codigo")
        if not ruta and not codigo:
            return "Proporciona 'ruta' o 'codigo' para analizar."
        try:
            report = analyze_syntax_report(
                root,
                rel_path=str(ruta) if ruta else None,
                code_snippet=str(codigo) if codigo else None,
            )
        except ValueError as exc:
            return str(exc)
        return json.dumps(report, ensure_ascii=False)

    def ejecutar_python(args: dict[str, Any], ctx: ToolContext) -> str:
        cfg = ctx.config
        if cfg is not None and not getattr(cfg, "allow_python_execution", False):
            return (
                "Ejecución bloqueada: configura JASPER_ALLOW_PYTHON_EXECUTION=true en .env "
                "para habilitarla explícitamente."
            )
        ruta_script = str(args.get("ruta_script") or "")
        try:
            objetivo = resolve_workspace_path(root, ruta_script)
        except ValueError as exc:
            return str(exc)
        if not objetivo.is_file() or objetivo.suffix.lower() != ".py":
            return f"Script Python válido no encontrado en workspace/: '{ruta_script}'."

        rel = str(objetivo.relative_to(root)).replace("\\", "/")
        use_docker = bool(getattr(cfg, "use_docker_sandbox", True)) and shutil.which("docker") is not None
        sandbox_mode = "local"
        if use_docker:
            cmd = [
                "docker", "run", "--rm", "--network", "none",
                "--memory", "256m", "--cpus", "1.0",
                "-v", f"{root}:/workspace:ro",
                "-w", "/workspace",
                "python:3.12-slim",
                "python", rel,
            ]
            sandbox_mode = "docker-sandbox"
        else:
            cmd = [sys.executable, str(objetivo)]

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=20,
                shell=False,
            )
            stdout = (proc.stdout or "").strip()[:3000]
            stderr = (proc.stderr or "").strip()[:3000]
            return (
                f"Script: {rel} | Modo: {sandbox_mode} | Exit code: {proc.returncode}\n"
                f"STDOUT:\n{stdout or '(vacío)'}\n"
                f"STDERR:\n{stderr or '(sin errores)'}"
            )
        except subprocess.TimeoutExpired:
            return f"Ejecución abortada: '{rel}' excedió el límite de 20 segundos."
        except Exception as exc:
            return f"Error ejecutando '{rel}': {exc}"

    def consultar_proyecto(args: dict[str, Any], ctx: ToolContext) -> str:
        consulta = str(args.get("consulta") or "").strip()
        try:
            limite = max(1, min(10, int(args.get("limite") or 5)))
        except (TypeError, ValueError):
            limite = 5
        if not consulta:
            return "Especifica una consulta técnica para buscar en el proyecto."

        if ctx.memory is not None and hasattr(ctx.memory, "buscar_workspace"):
            resultados = ctx.memory.buscar_workspace(root, consulta, limite=limite)
        else:
            tokens = [t.lower() for t in re.findall(r"[0-9A-Za-zÁÉÍÓÚáéíóúÑñÜü_]+", consulta) if len(t) >= 2]
            scored: list[tuple[float, dict[str, Any]]] = []
            skip_dirs = {".git", "__pycache__", "node_modules", ".venv", "venv", "dist", "build"}
            skip_exts = {
                ".pyc", ".pyo", ".png", ".jpg", ".jpeg", ".gif", ".webp",
                ".pdf", ".zip", ".tar", ".gz", ".db", ".sqlite", ".gguf",
                ".bin", ".exe", ".dll", ".so",
            }
            if root.exists():
                for p in sorted(root.rglob("*")):
                    if not p.is_file():
                        continue
                    rel_parts = p.relative_to(root).parts
                    if any(part.startswith(".") or part in skip_dirs for part in rel_parts):
                        continue
                    if p.suffix.lower() in skip_exts:
                        continue
                    try:
                        if p.stat().st_size > 256 * 1024:
                            continue
                        raw_head = p.read_bytes()[:1024]
                        if b"\x00" in raw_head:
                            continue
                        lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
                    except OSError:
                        continue
                    if not lines:
                        continue
                    rel = str(p.relative_to(root)).replace("\\", "/")
                    step = 32
                    for start in range(0, len(lines), step):
                        block_lines = lines[start : start + 40]
                        content = "\n".join(block_lines)
                        haystack = f"{rel}\n{content}".lower()
                        score = sum(haystack.count(tok) for tok in tokens) if tokens else haystack.count(consulta.lower())
                        if score > 0:
                            scored.append(
                                (
                                    float(score),
                                    {
                                        "path": rel,
                                        "start_line": start + 1,
                                        "end_line": start + len(block_lines),
                                        "snippet": content[:480],
                                        "score": round(float(score), 4),
                                    },
                                )
                            )
            scored.sort(key=lambda pair: pair[0], reverse=True)
            resultados = [item for _, item in scored[:limite]]

        return json.dumps(
            {"consulta": consulta, "total": len(resultados), "coincidencias": resultados},
            ensure_ascii=False,
        )

    return [
        ToolSpec(
            name="gestionar_archivo",
            description="Crea, lee, lista o elimina archivos confinados en workspace/. Sobrescrituras y borrados pasan por el protocolo de seguridad.",
            parameters={
                "type": "object",
                "properties": {
                    "accion": {"type": "string", "enum": ["leer", "escribir", "listar", "eliminar"]},
                    "ruta": {"type": "string", "description": "Ruta relativa dentro de workspace/ (vacío para raíz en listar)."},
                    "contenido": {"type": "string", "description": "Texto completo cuando accion='escribir'."},
                    "solo_tmp": {"type": "boolean", "description": "En eliminar, true borra solo archivos .tmp."},
                },
                "required": ["accion", "ruta"],
            },
            handler=gestionar_archivo,
            risk_level=RiskLevel.WORKSPACE_WRITE,
            required=["accion", "ruta"],
        ),
        ToolSpec(
            name="parchear_archivo",
            description="Reemplaza un bloque de texto exacto y único en un archivo de workspace/ (preferible a sobrescribir todo el archivo).",
            parameters={
                "type": "object",
                "properties": {
                    "ruta": {"type": "string", "description": "Ruta relativa del archivo."},
                    "buscar": {"type": "string", "description": "Fragmento exacto actual a reemplazar."},
                    "reemplazar": {"type": "string", "description": "Nuevo fragmento."},
                },
                "required": ["ruta", "buscar", "reemplazar"],
            },
            handler=parchear_archivo,
            risk_level=RiskLevel.WORKSPACE_WRITE,
            required=["ruta", "buscar", "reemplazar"],
        ),
        ToolSpec(
            name="buscar_en_codigo",
            description="Busca texto o expresión regular en los archivos de workspace/.",
            parameters={
                "type": "object",
                "properties": {
                    "patron": {"type": "string", "description": "Texto o regex a buscar."},
                    "ruta": {"type": "string", "description": "Subcarpeta o archivo relativo (opcional)."},
                },
                "required": ["patron"],
            },
            handler=buscar_en_codigo,
            risk_level=RiskLevel.READ_ONLY,
            required=["patron"],
        ),
        ToolSpec(
            name="consultar_proyecto",
            description="Búsqueda semántica/léxica incremental (RAG local SQLite FTS5) sobre el código y documentación de workspace/.",
            parameters={
                "type": "object",
                "properties": {
                    "consulta": {"type": "string", "description": "Pregunta o términos técnicos a localizar en el proyecto."},
                    "limite": {"type": "integer", "description": "Máximo de fragmentos relevantes (1-10, defecto 5)."},
                },
                "required": ["consulta"],
            },
            handler=consultar_proyecto,
            risk_level=RiskLevel.READ_ONLY,
            required=["consulta"],
        ),
        ToolSpec(
            name="analizar_sintaxis",
            description="Ejecuta análisis estático en un archivo de workspace/ (Python ast, JSON, C++/JS/TS) o fragmento de código.",
            parameters={
                "type": "object",
                "properties": {
                    "ruta": {"type": "string", "description": "Ruta relativa del archivo."},
                    "codigo": {"type": "string", "description": "Fragmento de código directo."},
                },
                "required": [],
            },
            handler=analizar_sintaxis,
            risk_level=RiskLevel.READ_ONLY,
        ),
        ToolSpec(
            name="ejecutar_python",
            description="Ejecuta un script .py de workspace/ (timeout 20s; usa sandbox Docker si está disponible). Requiere JASPER_ALLOW_PYTHON_EXECUTION=true.",
            parameters={
                "type": "object",
                "properties": {
                    "ruta_script": {"type": "string", "description": "Ruta relativa del script .py dentro de workspace/."},
                },
                "required": ["ruta_script"],
            },
            handler=ejecutar_python,
            risk_level=RiskLevel.SYSTEM_ACTION,
            required=["ruta_script"],
        ),
    ]


def register_workspace_tools(registry: Any, workspace_root: Path) -> None:
    ensure_workspace_initialized(workspace_root)
    for spec in _build_handlers(workspace_root):
        registry.register(spec)
