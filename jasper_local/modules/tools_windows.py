"""Herramientas locales de automatización para Windows con seguridad operativa."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path

import psutil
import pyautogui

from config import CONFIG

# Mecanismo de emergencia: mover cursor a (0, 0) aborta pyautogui
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.08

WORKSPACE_ROOT = CONFIG.workspace_dir.resolve()

PROGRAMAS_AUTORIZADOS: dict[str, list[str]] = {
    "bloc de notas": ["notepad.exe"],
    "notepad": ["notepad.exe"],
    "calculadora": ["calc.exe"],
    "vscode": ["code"],
    "code": ["code"],
    "navegador": ["cmd", "/c", "start", "", "chrome"],
    "chrome": ["cmd", "/c", "start", "", "chrome"],
    "edge": ["cmd", "/c", "start", "", "msedge"],
    "explorador": ["explorer.exe"],
    "terminal": ["wt.exe"],
    "powershell": ["powershell.exe"],
}

PROCESOS_CRITICOS_BLOQUEADOS: set[str] = {
    "system",
    "system idle process",
    "registry",
    "smss.exe",
    "csrss.exe",
    "wininit.exe",
    "services.exe",
    "lsass.exe",
    "svchost.exe",
    "winlogon.exe",
    "dwm.exe",
    "explorer.exe",
}


def _resolver_ruta_workspace(ruta_relativa: str) -> Path:
    """Confina estrictamente cualquier ruta dentro de workspace/ evitando path traversal."""
    limpia = ruta_relativa.strip().lstrip("/\\")
    objetivo = (WORKSPACE_ROOT / limpia).resolve()
    if objetivo != WORKSPACE_ROOT and not objetivo.is_relative_to(WORKSPACE_ROOT):
        raise ValueError(
            f"Acceso denegado: '{ruta_relativa}' intenta salir del directorio aislado workspace/."
        )
    return objetivo


def abrir_programa(nombre: str) -> str:
    """
    Abre un programa autorizado de Windows sin invocar shell arbitrario.

    Args:
        nombre: Nombre común de la aplicación (bloc de notas, calculadora, vscode,
                navegador, chrome, edge, explorador, terminal, powershell).

    Returns:
        Confirmación de inicio o motivo concreto de fallo.
    """
    clave = nombre.lower().strip()
    argv = PROGRAMAS_AUTORIZADOS.get(clave)
    if not argv:
        disponibles = ", ".join(sorted(PROGRAMAS_AUTORIZADOS.keys()))
        return f"Aplicación '{nombre}' no autorizada. Disponibles: {disponibles}."

    ejecutable = argv[0]
    if ejecutable != "cmd" and shutil.which(ejecutable) is None and not os.path.exists(ejecutable):
        return f"Ejecutable '{ejecutable}' no encontrado en el PATH de Windows."

    try:
        subprocess.Popen(argv, shell=False)
        return f"Proceso '{nombre}' inicializado correctamente."
    except Exception as exc:
        return f"Error al iniciar '{nombre}': {exc}"


def cerrar_programa(nombre_proceso: str) -> str:
    """
    Cierra instancias de un proceso no crítico en Windows por nombre exacto o parcial.

    Args:
        nombre_proceso: Nombre del proceso (ej. 'notepad.exe' o 'calc').

    Returns:
        Resumen de procesos terminados o bloqueo si es un proceso crítico del SO.
    """
    objetivo = nombre_proceso.lower().strip()
    if not objetivo:
        return "Especifica el nombre del proceso a cerrar."

    if objetivo in PROCESOS_CRITICOS_BLOQUEADOS or f"{objetivo}.exe" in PROCESOS_CRITICOS_BLOQUEADOS:
        return (
            f"Acción bloqueada por protocolo: '{nombre_proceso}' es un proceso crítico de Windows."
        )

    cerrados: list[str] = []
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            nombre_actual = (proc.info["name"] or "").lower()
            if nombre_actual == objetivo or nombre_actual == f"{objetivo}.exe":
                if nombre_actual in PROCESOS_CRITICOS_BLOQUEADOS:
                    continue
                proc.terminate()
                cerrados.append(f"{proc.info['name']} (PID {proc.info['pid']})")
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    if not cerrados:
        return f"No se encontraron procesos activos coincidentes con '{nombre_proceso}'."
    return f"Procesos cerrados: {', '.join(cerrados)}."


def estado_sistema() -> str:
    """
    Obtiene telemetría real del sistema con psutil: CPU, RAM en GB y %,
    espacio en disco y los 5 procesos con mayor uso de memoria residente.

    Returns:
        Cadena estructurada con métricas actuales listas para diagnóstico.
    """
    cpu = psutil.cpu_percent(interval=0.5)
    nucleos = psutil.cpu_count(logical=True) or 1
    mem = psutil.virtual_memory()
    disco = psutil.disk_usage(os.path.abspath(os.sep))
    hora = datetime.now().strftime("%H:%M:%S")

    procesos: list[tuple[float, str]] = []
    for proc in psutil.process_iter(["name", "memory_info"]):
        try:
            info_mem = proc.info["memory_info"]
            if info_mem is None:
                continue
            rss_mb = info_mem.rss / (1024 * 1024)
            if rss_mb >= 50:
                procesos.append((rss_mb, proc.info["name"] or "desconocido"))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    top5 = sorted(procesos, reverse=True)[:5]
    top_txt = ", ".join(f"{name} ({mb:.0f} MB)" for mb, name in top5) or "sin datos"

    return (
        f"Hora: {hora} | CPU: {cpu:.1f}% ({nucleos} hilos) | "
        f"RAM: {mem.percent:.1f}% ({mem.used / (1024**3):.2f}/{mem.total / (1024**3):.2f} GB) | "
        f"Disco: {disco.percent:.1f}% ({disco.free / (1024**3):.1f} GB libres) | "
        f"Top RAM: {top_txt}"
    )


def gestionar_archivo(accion: str, ruta: str, contenido: str = "") -> str:
    """
    Crea, lee, lista o elimina archivos estrictamente confinados dentro de workspace/.

    Args:
        accion: Una de 'leer', 'escribir', 'listar' o 'eliminar'.
        ruta: Ruta relativa dentro de workspace/ (ej. 'test.py' o 'temp').
        contenido: Texto íntegro a escribir cuando accion='escribir'.

    Returns:
        Contenido leído, listado de archivos o resultado de la operación.
    """
    op = accion.lower().strip()
    try:
        objetivo = _resolver_ruta_workspace(ruta)
    except ValueError as exc:
        return str(exc)

    if op == "listar":
        if not objetivo.exists():
            return f"Ruta inexistente en workspace/: '{ruta}'."
        if objetivo.is_file():
            return f"{objetivo.relative_to(WORKSPACE_ROOT)} ({objetivo.stat().st_size} bytes)"
        items = []
        for p in sorted(objetivo.rglob("*"))[:60]:
            rel = p.relative_to(WORKSPACE_ROOT)
            if p.is_dir():
                items.append(f"{rel}/")
            else:
                hoy = datetime.fromtimestamp(p.stat().st_mtime).date() == date.today()
                marca = " [MODIFICADO HOY]" if hoy else ""
                items.append(f"{rel} ({p.stat().st_size} B){marca}")
        return "\n".join(items) if items else "Directorio vacío."

    if op == "leer":
        if not objetivo.is_file():
            return f"Archivo no encontrado en workspace/: '{ruta}'."
        if objetivo.stat().st_size > 512 * 1024:
            return f"Archivo '{ruta}' excede el límite seguro de 512 KB."
        texto = objetivo.read_text(encoding="utf-8")
        numerado = "\n".join(f"{i + 1:3d} | {linea}" for i, linea in enumerate(texto.splitlines()))
        return f"Archivo: {objetivo.relative_to(WORKSPACE_ROOT)}\n{numerado}"

    if op == "escribir":
        if objetivo == WORKSPACE_ROOT:
            return "No se puede sobrescribir la raíz de workspace/."
        objetivo.parent.mkdir(parents=True, exist_ok=True)
        objetivo.write_text(contenido, encoding="utf-8")
        return (
            f"Archivo guardado en workspace/{objetivo.relative_to(WORKSPACE_ROOT)} "
            f"({len(contenido.splitlines())} líneas, {objetivo.stat().st_size} bytes)."
        )

    if op == "eliminar":
        if objetivo == WORKSPACE_ROOT or not objetivo.exists():
            return f"Ruta inválida o inexistente para eliminar: '{ruta}'."

        candidatos = (
            [objetivo] if objetivo.is_file() else [p for p in objetivo.rglob("*") if p.is_file()]
        )
        if not candidatos:
            return f"No hay archivos que eliminar en '{ruta}'."

        py_hoy = [
            p
            for p in candidatos
            if p.suffix.lower() == ".py"
            and datetime.fromtimestamp(p.stat().st_mtime).date() == date.today()
        ]
        print("\n[PROTOCOLO DE SEGURIDAD :: ELIMINACIÓN EN WORKSPACE]")
        print(f"  Ruta     : {objetivo.relative_to(WORKSPACE_ROOT)}")
        print(f"  Archivos : {len(candidatos)}")
        if py_hoy:
            print(
                f"  ALERTA   : {len(py_hoy)} archivo(s) .py modificados hoy: "
                f"{[p.name for p in py_hoy]}"
            )
        confirm = input("  Escribe 'CONFIRMAR' para eliminar permanentemente: ").strip()
        if confirm != "CONFIRMAR":
            return (
                f"Acción bloqueada por protocolo. Se conservaron {len(candidatos)} archivo(s)"
                + (f" ({len(py_hoy)} .py modificados hoy)." if py_hoy else ".")
            )

        for archivo in candidatos:
            archivo.unlink(missing_ok=True)
        return f"Confirmación recibida. Eliminados {len(candidatos)} archivo(s) en '{ruta}'."

    return f"Acción '{accion}' no reconocida. Usa: leer, escribir, listar o eliminar."


def ejecutar_python(ruta_script: str) -> str:
    """
    Ejecuta un script Python de workspace/ con timeout de 20 segundos si el usuario
    habilitó explícitamente esta capacidad en la configuración. No es una sandbox.

    Args:
        ruta_script: Ruta relativa del script .py dentro de workspace/.

    Returns:
        Bloqueo o salida formateada con exit_code, stdout y stderr.
    """
    if not CONFIG.allow_python_execution:
        return (
            "Ejecución bloqueada: configura JASPER_ALLOW_PYTHON_EXECUTION=true en .env "
            "para habilitarla explícitamente. workspace/ no es una sandbox de seguridad."
        )

    try:
        objetivo = _resolver_ruta_workspace(ruta_script)
    except ValueError as exc:
        return str(exc)

    if not objetivo.is_file() or objetivo.suffix.lower() != ".py":
        return f"Script Python válido no encontrado en workspace/: '{ruta_script}'."

    try:
        proc = subprocess.run(
            [sys.executable, str(objetivo)],
            cwd=str(WORKSPACE_ROOT),
            capture_output=True,
            text=True,
            timeout=20,
            shell=False,
        )
        stdout = (proc.stdout or "").strip()[:3000]
        stderr = (proc.stderr or "").strip()[:3000]
        return (
            f"Script: {objetivo.relative_to(WORKSPACE_ROOT)} | Exit code: {proc.returncode}\n"
            f"STDOUT:\n{stdout or '(vacío)'}\n"
            f"STDERR:\n{stderr or '(sin errores)'}"
        )
    except subprocess.TimeoutExpired:
        return f"Ejecución abortada: '{ruta_script}' excedió el límite de 20 segundos."
    except Exception as exc:
        return f"Error al ejecutar '{ruta_script}': {exc}"


def accion_gui(accion: str, x: int = 0, y: int = 0, texto: str = "") -> str:
    """
    Ejecuta automatización controlada de ratón o teclado en Windows vía pyautogui.

    Args:
        accion: Una de 'click', 'doble_click', 'mover', 'escribir', 'tecla', 'atajo'.
        x: Coordenada horizontal en píxeles (para click/doble_click/mover).
        y: Coordenada vertical en píxeles (para click/doble_click/mover).
        texto: Texto a escribir, tecla individual (ej. 'enter') o atajo separado por '+' (ej. 'ctrl+s').

    Returns:
        Resultado de la acción GUI ejecutada.
    """
    op = accion.lower().strip()
    ancho, alto = pyautogui.size()

    if op in ("click", "doble_click", "mover"):
        if not (0 <= x < ancho and 0 <= y < alto):
            return f"Coordenadas ({x}, {y}) fuera de pantalla ({ancho}x{alto})."

    try:
        if op == "mover":
            pyautogui.moveTo(x, y, duration=0.2)
            return f"Cursor movido a ({x}, {y})."
        if op == "click":
            pyautogui.click(x, y)
            return f"Click ejecutado en ({x}, {y})."
        if op == "doble_click":
            pyautogui.doubleClick(x, y)
            return f"Doble click ejecutado en ({x}, {y})."
        if op == "escribir":
            if not texto:
                return "Texto vacío para escritura GUI."
            pyautogui.write(texto, interval=0.02)
            return f"Texto escrito ({len(texto)} caracteres)."
        if op == "tecla":
            if not texto:
                return "Especifica el nombre de la tecla (ej. 'enter', 'esc')."
            pyautogui.press(texto.lower().strip())
            return f"Tecla '{texto}' presionada."
        if op == "atajo":
            teclas = [t.strip().lower() for t in texto.split("+") if t.strip()]
            if len(teclas) < 2:
                return "Formato de atajo inválido. Ejemplo: 'ctrl+s'."
            pyautogui.hotkey(*teclas)
            return f"Atajo {'+'.join(teclas)} ejecutado."
        return "Acción GUI inválida. Usa: click, doble_click, mover, escribir, tecla o atajo."
    except pyautogui.FailSafeException:
        return "Acción GUI abortada por FailSafe (cursor en esquina superior izquierda)."
    except Exception as exc:
        return f"Fallo en acción GUI '{accion}': {exc}"
