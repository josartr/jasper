"""Herramientas de sistema multiplataforma (telemetría, procesos, apps, GUI normalizada, portapapeles)."""
from __future__ import annotations

import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlsplit

from core.policy import RiskLevel
from modules.vision import capturar_pantalla_meta, map_normalized_coords
from tools.registry import ToolContext, ToolSpec

PROGRAMAS_AUTORIZADOS_WINDOWS: dict[str, list[str]] = {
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

PROGRAMAS_AUTORIZADOS_UNIX: dict[str, list[str]] = {
    "vscode": ["code"],
    "code": ["code"],
    "chrome": ["google-chrome"],
    "navegador": ["xdg-open", "about:blank"],
    "terminal": ["x-terminal-emulator"],
    "calculadora": ["gnome-calculator"],
}

PROCESOS_CRITICOS_BLOQUEADOS: set[str] = {
    # Windows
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
    # Linux / macOS
    "systemd",
    "init",
    "kthreadd",
    "launchd",
    "kernel_task",
    "sshd",
    "dbus-daemon",
}

_BOOT_TIME_FALLBACK = time.time()


def _round2(n: float) -> float:
    return round(float(n), 2)


def _read_linux_cpu_load() -> tuple[float, list[dict[str, Any]]]:
    try:
        cores = os.cpu_count() or 1
        load1 = os.getloadavg()[0] if hasattr(os, "getloadavg") else 0.0
        pct = _round2(min(100.0, (load1 / max(1, cores)) * 100.0))
        per_core = [
            {"core": i, "model": platform.processor() or "CPU", "speedMhz": 0, "usagePercent": pct}
            for i in range(cores)
        ]
        return pct, per_core
    except Exception:
        return 0.0, []


def _read_linux_meminfo() -> dict[str, float]:
    info: dict[str, int] = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split(":")
                if len(parts) != 2:
                    continue
                val_parts = parts[1].strip().split()
                if val_parts and val_parts[0].isdigit():
                    info[parts[0].strip()] = int(val_parts[0]) * 1024
    except OSError:
        pass
    total = info.get("MemTotal", 0)
    avail = info.get("MemAvailable", info.get("MemFree", 0))
    used = max(0, total - avail)
    pct = _round2((used / total) * 100.0) if total > 0 else 0.0
    return {
        "totalGb": _round2(total / (1024**3)),
        "usedGb": _round2(used / (1024**3)),
        "freeGb": _round2(avail / (1024**3)),
        "usagePercent": pct,
    }


def _read_linux_processes(limit: int = 14) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    if not os.path.isdir("/proc"):
        return results
    state_map = {"R": "Ejecución", "S": "En espera", "D": "E/S disco", "Z": "Zombi", "T": "Detenido"}
    try:
        with open("/proc/uptime", encoding="utf-8") as fh:
            uptime_sec = max(1.0, float(fh.read().split()[0]))
    except Exception:
        uptime_sec = max(1.0, time.time() - _BOOT_TIME_FALLBACK)

    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            with open(f"/proc/{pid}/stat", "r", encoding="utf-8") as fh:
                stat_raw = fh.read()
            rparen = stat_raw.rfind(")")
            lparen = stat_raw.find("(")
            if rparen == -1 or lparen == -1:
                continue
            name = stat_raw[lparen + 1 : rparen]
            fields = stat_raw[rparen + 2 :].split()
            state_code = fields[0] if fields else "S"
            utime = int(fields[11]) if len(fields) > 11 else 0
            stime = int(fields[12]) if len(fields) > 12 else 0
            rss_pages = int(fields[21]) if len(fields) > 21 else 0
            mem_mb = _round2((rss_pages * 4.0) / 1024.0)
            cpu_pct = _round2(min(100.0, ((utime + stime) / 100.0 / uptime_sec) * 100.0))
            if mem_mb >= 0.2 or pid == os.getpid():
                results.append(
                    {
                        "pid": pid,
                        "name": name,
                        "cpuPercent": cpu_pct,
                        "memoryMb": mem_mb,
                        "state": state_map.get(state_code, state_code),
                    }
                )
        except OSError:
            continue
    results.sort(key=lambda x: x["memoryMb"], reverse=True)
    return results[:limit]


def collect_telemetry_snapshot(process_limit: int = 14) -> dict[str, Any]:
    """Recolecta telemetría real usando psutil si está instalado o fallback nativo /proc."""
    now_iso = datetime.now(timezone.utc).isoformat()
    mount = os.path.abspath(os.sep)
    disk_usage = shutil.disk_usage(mount)
    disk_pct = _round2((disk_usage.used / max(1, disk_usage.total)) * 100.0)
    disk_data = {
        "totalGb": _round2(disk_usage.total / (1024**3)),
        "usedGb": _round2(disk_usage.used / (1024**3)),
        "freeGb": _round2(disk_usage.free / (1024**3)),
        "usagePercent": disk_pct,
        "mount": mount,
    }

    try:
        import psutil  # type: ignore

        cpu_pct = _round2(psutil.cpu_percent(interval=0.15))
        per_core_raw = psutil.cpu_percent(interval=None, percpu=True)
        cpu_freq = psutil.cpu_freq()
        freq_mhz = int(cpu_freq.current) if cpu_freq else 0
        per_core = [
            {"core": i, "model": platform.processor() or "CPU", "speedMhz": freq_mhz, "usagePercent": _round2(v)}
            for i, v in enumerate(per_core_raw)
        ]
        mem = psutil.virtual_memory()
        memory_data = {
            "totalGb": _round2(mem.total / (1024**3)),
            "usedGb": _round2(mem.used / (1024**3)),
            "freeGb": _round2(mem.available / (1024**3)),
            "usagePercent": _round2(mem.percent),
        }
        procs: list[dict[str, Any]] = []
        for proc in psutil.process_iter(["pid", "name", "cpu_percent", "memory_info", "status"]):
            try:
                mi = proc.info.get("memory_info")
                mem_mb = _round2(mi.rss / (1024 * 1024)) if mi else 0.0
                if mem_mb >= 10.0 or proc.info["pid"] == os.getpid():
                    procs.append(
                        {
                            "pid": int(proc.info["pid"]),
                            "name": str(proc.info.get("name") or "desconocido"),
                            "cpuPercent": _round2(proc.info.get("cpu_percent") or 0.0),
                            "memoryMb": mem_mb,
                            "state": str(proc.info.get("status") or "activo"),
                        }
                    )
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        procs.sort(key=lambda x: x["memoryMb"], reverse=True)
        procs = procs[:process_limit]
        uptime_sec = int(max(0.0, time.time() - psutil.boot_time()))
        proc_self = psutil.Process(os.getpid())
        rss_mb = _round2(proc_self.memory_info().rss / (1024 * 1024))
        load_avg = list(os.getloadavg()) if hasattr(os, "getloadavg") else [0.0, 0.0, 0.0]
        cores = psutil.cpu_count(logical=True) or 1
    except ImportError:
        cpu_pct, per_core = _read_linux_cpu_load()
        memory_data = _read_linux_meminfo()
        procs = _read_linux_processes(process_limit)
        try:
            with open("/proc/uptime", encoding="utf-8") as fh:
                uptime_sec = int(float(fh.read().split()[0]))
        except Exception:
            uptime_sec = int(max(0.0, time.time() - _BOOT_TIME_FALLBACK))
        load_avg = list(os.getloadavg()) if hasattr(os, "getloadavg") else [0.0, 0.0, 0.0]
        cores = os.cpu_count() or 1
        rss_mb = 0.0
        for p in procs:
            if p["pid"] == os.getpid():
                rss_mb = p["memoryMb"]
                break

    return {
        "timestamp": now_iso,
        "hostname": platform.node() or "local-node",
        "platform": platform.system().lower(),
        "release": platform.release(),
        "arch": platform.machine(),
        "uptimeSeconds": uptime_sec,
        "cpu": {
            "model": platform.processor() or f"{cores} núcleos",
            "cores": cores,
            "usagePercent": cpu_pct,
            "loadAvg": [_round2(load_avg[0]), _round2(load_avg[1]), _round2(load_avg[2])],
            "perCore": per_core,
        },
        "memory": memory_data,
        "disk": disk_data,
        "runtime": {
            "nodeVersion": f"Python {platform.python_version()}",
            "pid": os.getpid(),
            "rssMb": rss_mb,
            "heapUsedMb": rss_mb,
            "heapTotalMb": max(rss_mb, 64.0),
        },
        "processes": procs,
    }


def _clipboard_get() -> str:
    try:
        import pyperclip  # type: ignore

        return str(pyperclip.paste())
    except ImportError:
        pass
    if sys.platform == "win32":
        proc = subprocess.run(["powershell", "-Command", "Get-Clipboard"], capture_output=True, text=True, timeout=5)
        return proc.stdout
    for cmd in (["xclip", "-o", "-selection", "clipboard"], ["pbpaste"]):
        if shutil.which(cmd[0]):
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            return proc.stdout
    raise RuntimeError("No se encontró utilidad de portapapeles (instala pyperclip o xclip).")


def _clipboard_set(text: str) -> None:
    try:
        import pyperclip  # type: ignore

        pyperclip.copy(text)
        return
    except ImportError:
        pass
    if sys.platform == "win32":
        subprocess.run(["clip"], input=text, text=True, check=True, timeout=5)
        return
    for cmd in (["xclip", "-selection", "clipboard"], ["pbcopy"]):
        if shutil.which(cmd[0]):
            subprocess.run(cmd, input=text, text=True, check=True, timeout=5)
            return
    raise RuntimeError("No se encontró utilidad de portapapeles (instala pyperclip o xclip).")


def _write_unicode_gui(pyautogui_mod: Any, text: str) -> None:
    """Escribe texto Unicode (tildes, ñ) usando portapapeles si es no-ASCII."""
    if text.isascii():
        pyautogui_mod.write(text, interval=0.015)
        return
    try:
        _clipboard_set(text)
        hotkey_mod = "command" if sys.platform == "darwin" else "ctrl"
        pyautogui_mod.hotkey(hotkey_mod, "v")
    except Exception:
        pyautogui_mod.write(text.encode("ascii", errors="ignore").decode("ascii"), interval=0.015)


def _parse_proc_net_tcp(path: str, is_ipv6: bool = False) -> list[dict[str, Any]]:
    ports: list[dict[str, Any]] = []
    if not os.path.isfile(path):
        return ports
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh.readlines()[1:]:
                cols = line.split()
                if len(cols) < 4 or cols[3] != "0A":
                    continue
                local_addr = cols[1]
                if ":" not in local_addr:
                    continue
                ip_hex, port_hex = local_addr.rsplit(":", 1)
                port = int(port_hex, 16)
                if is_ipv6:
                    ip = "::" if ip_hex == "0" * 32 else "::1" if ip_hex.endswith("00000001") else "ipv6"
                else:
                    try:
                        octets = [str(int(ip_hex[i : i + 2], 16)) for i in (6, 4, 2, 0)]
                        ip = ".".join(octets)
                    except (ValueError, IndexError):
                        ip = "0.0.0.0"
                ports.append({"port": port, "ip": ip, "pid": None})
    except OSError:
        return ports
    return ports


def _read_listening_ports(limit: int = 20) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    try:
        import psutil  # type: ignore

        try:
            for conn in psutil.net_connections(kind="inet"):
                if getattr(conn, "status", "") != "LISTEN" or not conn.laddr:
                    continue
                entries.append(
                    {
                        "port": int(conn.laddr.port),
                        "ip": str(conn.laddr.ip),
                        "pid": conn.pid,
                    }
                )
        except (psutil.AccessDenied, PermissionError, OSError):
            entries = []
    except ImportError:
        entries = []

    if not entries:
        entries.extend(_parse_proc_net_tcp("/proc/net/tcp", is_ipv6=False))
        entries.extend(_parse_proc_net_tcp("/proc/net/tcp6", is_ipv6=True))

    seen: set[tuple[int, str]] = set()
    unique: list[dict[str, Any]] = []
    for item in sorted(entries, key=lambda e: (e["port"], e["ip"])):
        key = (int(item["port"]), str(item["ip"]))
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique[:limit]


def collect_network_diagnostics(
    ollama_host: str = "http://127.0.0.1:11434",
    check_host: str = "",
) -> dict[str, Any]:
    """Recolecta diagnóstico de red local de solo lectura sin ejecutar shell externo."""
    hostname = socket.gethostname() or "localhost"
    local_ips: list[str] = []
    try:
        _, _, ips = socket.gethostbyname_ex(hostname)
        for ip in ips:
            if ip and ip not in local_ips:
                local_ips.append(ip)
    except OSError:
        pass
    if not local_ips:
        local_ips = ["127.0.0.1"]

    parsed = urlsplit(ollama_host or "http://127.0.0.1:11434")
    ollama_target_host = parsed.hostname or "127.0.0.1"
    ollama_target_port = parsed.port or (443 if parsed.scheme == "https" else 11434)
    t0 = time.monotonic()
    ollama_info: dict[str, Any] = {
        "host": ollama_host,
        "reachable": False,
        "latency_ms": None,
    }
    try:
        with socket.create_connection((ollama_target_host, ollama_target_port), timeout=1.0):
            ollama_info["reachable"] = True
            ollama_info["latency_ms"] = _round2((time.monotonic() - t0) * 1000.0)
    except OSError as exc:
        ollama_info["error"] = str(exc)

    result: dict[str, Any] = {
        "hostname": hostname,
        "local_ips": local_ips,
        "ollama": ollama_info,
        "listening_ports": _read_listening_ports(limit=20),
    }

    host_dns = (check_host or "").strip()
    if host_dns:
        if len(host_dns) > 253 or any(ch.isspace() or ord(ch) < 32 for ch in host_dns):
            result["dns_check"] = {
                "host": host_dns[:80],
                "resolved": False,
                "error": "Nombre de host inválido para consulta DNS.",
            }
        else:
            try:
                infos = socket.getaddrinfo(host_dns, None)
                addrs: list[str] = []
                for info in infos:
                    addr = str(info[4][0])
                    if addr not in addrs:
                        addrs.append(addr)
                result["dns_check"] = {
                    "host": host_dns,
                    "resolved": True,
                    "addresses": addrs[:10],
                }
            except OSError as exc:
                result["dns_check"] = {
                    "host": host_dns,
                    "resolved": False,
                    "error": str(exc),
                }

    return result


def register_system_tools(registry: Any) -> None:
    def estado_sistema(args: dict[str, Any], ctx: ToolContext) -> str:
        snap = collect_telemetry_snapshot(process_limit=5)
        hora = datetime.now().strftime("%H:%M:%S")
        top_txt = ", ".join(
            f"{p['name']} ({p['memoryMb']:.0f} MB)" for p in snap["processes"][:5]
        ) or "sin datos"
        return (
            f"Hora: {hora} | CPU: {snap['cpu']['usagePercent']:.1f}% ({snap['cpu']['cores']} hilos) | "
            f"RAM: {snap['memory']['usagePercent']:.1f}% ({snap['memory']['usedGb']:.2f}/{snap['memory']['totalGb']:.2f} GB) | "
            f"Disco: {snap['disk']['usagePercent']:.1f}% ({snap['disk']['freeGb']:.1f} GB libres) | "
            f"Top RAM: {top_txt}"
        )

    def inspeccionar_procesos(args: dict[str, Any], ctx: ToolContext) -> str:
        limite = max(1, min(20, int(args.get("limite") or 8)))
        snap = collect_telemetry_snapshot(process_limit=limite)
        return json.dumps({"procesos": snap["processes"]}, ensure_ascii=False)

    def diagnostico_red(args: dict[str, Any], ctx: ToolContext) -> str:
        ollama_host = getattr(ctx.config, "ollama_host", "http://127.0.0.1:11434") if ctx.config else "http://127.0.0.1:11434"
        host_dns = str(args.get("host_dns") or "")
        diag = collect_network_diagnostics(ollama_host=ollama_host, check_host=host_dns)
        return json.dumps(diag, ensure_ascii=False)

    def abrir_programa(args: dict[str, Any], ctx: ToolContext) -> str:
        nombre = str(args.get("nombre") or "").lower().strip()
        tabla = PROGRAMAS_AUTORIZADOS_WINDOWS if sys.platform == "win32" else PROGRAMAS_AUTORIZADOS_UNIX
        argv = tabla.get(nombre)
        if not argv:
            return f"Aplicación '{nombre}' no autorizada. Disponibles: {', '.join(sorted(tabla.keys()))}."
        exe = argv[0]
        if exe != "cmd" and shutil.which(exe) is None and not os.path.exists(exe):
            return f"Ejecutable '{exe}' no encontrado en el PATH."
        try:
            subprocess.Popen(argv, shell=False)
            return f"Proceso '{nombre}' inicializado correctamente."
        except Exception as exc:
            return f"Error al iniciar '{nombre}': {exc}"

    def cerrar_programa(args: dict[str, Any], ctx: ToolContext) -> str:
        objetivo = str(args.get("nombre_proceso") or "").lower().strip()
        if not objetivo:
            return "Especifica el nombre del proceso a cerrar."
        if objetivo in PROCESOS_CRITICOS_BLOQUEADOS or f"{objetivo}.exe" in PROCESOS_CRITICOS_BLOQUEADOS:
            return f"Acción bloqueada por protocolo: '{objetivo}' es un proceso crítico del sistema operativo."

        def _do_close() -> str:
            try:
                import psutil  # type: ignore
            except ImportError:
                return "psutil no está instalado; no es posible cerrar procesos en este entorno."
            cerrados = []
            for proc in psutil.process_iter(["pid", "name"]):
                try:
                    name = (proc.info["name"] or "").lower()
                    if name == objetivo or name == f"{objetivo}.exe":
                        if name in PROCESOS_CRITICOS_BLOQUEADOS:
                            continue
                        proc.terminate()
                        cerrados.append(f"{proc.info['name']} (PID {proc.info['pid']})")
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            if not cerrados:
                return f"No se encontraron procesos activos coincidentes con '{objetivo}'."
            return f"Procesos cerrados: {', '.join(cerrados)}."

        allowed, msg, req = ctx.policy.require_confirmation(
            session_id=ctx.session_id,
            tool_name="cerrar_programa",
            action_label=f"Terminar proceso '{objetivo}'",
            target_path=objetivo,
            risk_summary=f"Se enviará señal de terminación a todas las instancias de '{objetivo}'.",
            risk_enum=RiskLevel.SYSTEM_ACTION,
            args={"nombre_proceso": objetivo},
            execute_fn=_do_close,
        )
        if not allowed and req is not None and req.status == "pending":
            ctx.pending_confirmation = req
        return msg

    def portapapeles(args: dict[str, Any], ctx: ToolContext) -> str:
        accion = str(args.get("accion") or "leer").lower().strip()
        if accion == "leer":
            try:
                txt = _clipboard_get()
                return txt[:4000] if txt else "(portapapeles vacío)"
            except Exception as exc:
                return f"No se pudo leer el portapapeles: {exc}"
        if accion == "escribir":
            texto = str(args.get("texto") or "")
            try:
                _clipboard_set(texto)
                return f"Texto copiado al portapapeles ({len(texto)} caracteres)."
            except Exception as exc:
                return f"No se pudo escribir en el portapapeles: {exc}"
        return "Acción inválida. Usa 'leer' o 'escribir'."

    def ventana_activa(args: dict[str, Any], ctx: ToolContext) -> str:
        try:
            import pygetwindow as gw  # type: ignore

            win = gw.getActiveWindow()
            if win is None:
                return "No hay ventana activa detectable."
            return json.dumps(
                {
                    "title": win.title,
                    "left": win.left,
                    "top": win.top,
                    "width": win.width,
                    "height": win.height,
                },
                ensure_ascii=False,
            )
        except Exception as exc:
            return f"Detección de ventana activa no disponible en este entorno: {exc}"

    def accion_gui(args: dict[str, Any], ctx: ToolContext) -> str:
        op = str(args.get("accion") or "").lower().strip()
        x = float(args.get("x") or 0)
        y = float(args.get("y") or 0)
        texto = str(args.get("texto") or "")
        normalizado = bool(args.get("normalizado", True))

        try:
            import pyautogui  # type: ignore
        except Exception as exc:
            return f"pyautogui no disponible en este entorno: {exc}"

        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.08
        ancho, alto = pyautogui.size()

        if op in {"click", "doble_click", "mover"}:
            if normalizado:
                px, py = map_normalized_coords(x, y, ancho, alto)
            else:
                px, py = int(x), int(y)
            if not (0 <= px < ancho and 0 <= py < alto):
                return f"Coordenadas ({px}, {py}) fuera de pantalla ({ancho}x{alto})."
        else:
            px, py = 0, 0

        try:
            if op == "mover":
                pyautogui.moveTo(px, py, duration=0.2)
                return f"Cursor movido a ({px}, {py}) [{ancho}x{alto}]."
            if op == "click":
                pyautogui.click(px, py)
                return f"Click ejecutado en ({px}, {py}) [{ancho}x{alto}]."
            if op == "doble_click":
                pyautogui.doubleClick(px, py)
                return f"Doble click ejecutado en ({px}, {py}) [{ancho}x{alto}]."
            if op == "escribir":
                if not texto:
                    return "Texto vacío para escritura GUI."
                _write_unicode_gui(pyautogui, texto)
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
            return f"Fallo en acción GUI '{op}': {exc}"

    def capturar_pantalla_tool(args: dict[str, Any], ctx: ToolContext) -> str:
        monitor = int(args.get("monitor") or 1)
        max_lado = int(args.get("max_lado") or 1280)
        calidad = int(args.get("calidad_jpeg") or 82)
        try:
            res = capturar_pantalla_meta(monitor=monitor, max_lado=max_lado, calidad_jpeg=calidad)
            ctx.captured_image = res.to_dict()
            return (
                f"Captura almacenada ({res.original_width}x{res.original_height} -> "
                f"{res.scaled_width}x{res.scaled_height}, coord_space=0..1000). Analiza la imagen adjunta."
            )
        except Exception as exc:
            return f"No se pudo capturar la pantalla: {exc}"

    for spec in [
        ToolSpec(
            name="estado_sistema",
            description="Obtiene telemetría real del equipo: CPU %, núcleos, RAM usada/total en GB y %, disco libre y top 5 procesos por RAM.",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=estado_sistema,
            risk_level=RiskLevel.READ_ONLY,
        ),
        ToolSpec(
            name="inspeccionar_procesos",
            description="Lista los procesos activos con mayor consumo de RAM y CPU aproximado.",
            parameters={
                "type": "object",
                "properties": {
                    "limite": {"type": "integer", "description": "Número máximo de procesos (1-20, defecto 8)."},
                },
                "required": [],
            },
            handler=inspeccionar_procesos,
            risk_level=RiskLevel.READ_ONLY,
        ),
        ToolSpec(
            name="diagnostico_red",
            description="Diagnóstico de red local de solo lectura: hostname, IPs, disponibilidad/latencia de Ollama, puertos en escucha y resolución DNS opcional.",
            parameters={
                "type": "object",
                "properties": {
                    "host_dns": {"type": "string", "description": "Nombre de host opcional para verificar resolución DNS."},
                },
                "required": [],
            },
            handler=diagnostico_red,
            risk_level=RiskLevel.READ_ONLY,
        ),
        ToolSpec(
            name="abrir_programa",
            description="Abre una aplicación autorizada del sistema sin shell arbitrario (vscode, chrome, terminal, calculadora, notepad, etc.).",
            parameters={
                "type": "object",
                "properties": {"nombre": {"type": "string", "description": "Nombre común de la app."}},
                "required": ["nombre"],
            },
            handler=abrir_programa,
            risk_level=RiskLevel.SYSTEM_ACTION,
            required=["nombre"],
        ),
        ToolSpec(
            name="cerrar_programa",
            description="Termina instancias de un proceso no crítico (bloquea procesos críticos de Windows/Linux; requiere confirmación).",
            parameters={
                "type": "object",
                "properties": {"nombre_proceso": {"type": "string", "description": "Nombre del proceso (ej. notepad.exe)."}},
                "required": ["nombre_proceso"],
            },
            handler=cerrar_programa,
            risk_level=RiskLevel.SYSTEM_ACTION,
            required=["nombre_proceso"],
        ),
        ToolSpec(
            name="portapapeles",
            description="Lee o escribe texto en el portapapeles del sistema.",
            parameters={
                "type": "object",
                "properties": {
                    "accion": {"type": "string", "enum": ["leer", "escribir"]},
                    "texto": {"type": "string", "description": "Texto a copiar cuando accion='escribir'."},
                },
                "required": ["accion"],
            },
            handler=portapapeles,
            risk_level=RiskLevel.SYSTEM_ACTION,
            required=["accion"],
        ),
        ToolSpec(
            name="ventana_activa",
            description="Obtiene el título y posición de la ventana activa actual.",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=ventana_activa,
            risk_level=RiskLevel.READ_ONLY,
        ),
        ToolSpec(
            name="accion_gui",
            description="Automatiza ratón o teclado vía pyautogui. Por defecto usa coordenadas normalizadas [0..1000] mapeadas al tamaño real de pantalla.",
            parameters={
                "type": "object",
                "properties": {
                    "accion": {"type": "string", "enum": ["click", "doble_click", "mover", "escribir", "tecla", "atajo"]},
                    "x": {"type": "number", "description": "Coordenada X (0..1000 si normalizado=true)."},
                    "y": {"type": "number", "description": "Coordenada Y (0..1000 si normalizado=true)."},
                    "texto": {"type": "string", "description": "Texto, tecla o atajo (ej. 'ctrl+s')."},
                    "normalizado": {"type": "boolean", "description": "Si es true, convierte [0..1000] a resolución real."},
                },
                "required": ["accion"],
            },
            handler=accion_gui,
            risk_level=RiskLevel.SYSTEM_ACTION,
            required=["accion"],
        ),
        ToolSpec(
            name="capturar_pantalla",
            description="Captura la pantalla actual en JPEG optimizado (coord_space=0..1000) para análisis visual y errores en pantalla.",
            parameters={
                "type": "object",
                "properties": {
                    "monitor": {"type": "integer", "description": "1 = principal, 0 = todos."},
                    "max_lado": {"type": "integer", "description": "Lado máximo en píxeles (defecto 1280)."},
                    "calidad_jpeg": {"type": "integer", "description": "Calidad 50-95 (defecto 82)."},
                },
                "required": [],
            },
            handler=capturar_pantalla_tool,
            risk_level=RiskLevel.READ_ONLY,
        ),
    ]:
        registry.register(spec)
