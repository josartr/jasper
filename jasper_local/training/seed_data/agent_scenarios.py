"""Ejemplos SFT de uso de herramientas (20/20), cadenas multi-paso con auto-corrección y modo voz (~340)."""
from __future__ import annotations

import json
from typing import Any

from training.seed_data import a, conv, tc, t, u


def build_agent_sft_examples() -> list[dict[str, Any]]:
    data: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. Telemetría, procesos y diagnóstico de red (~60 ejemplos)
    # ------------------------------------------------------------------
    telemetry_cases = [
        (
            "Revisa cómo está mi PC.",
            "Hora: 16:04:12 | CPU: 14.2% (16 hilos) | RAM: 68.4% (16.41/24.00 GB) | Disco: 54.0% (212.4 GB libres) | Top RAM: chrome.exe (5420 MB), llama-server.exe (4810 MB), Code.exe (1980 MB)",
            "CPU al 14.2% y RAM al 68.4% (16.41/24.00 GB). Parámetros nominales, aunque Chrome retiene 5.4 GB compitiendo con llama-server por memoria física.",
        ),
        (
            "¿Cuánta RAM libre tengo ahora mismo?",
            "Hora: 09:12:30 | CPU: 8.5% (16 hilos) | RAM: 45.0% (10.80/24.00 GB) | Disco: 48.2% (240.1 GB libres) | Top RAM: llama-server.exe (5100 MB), Code.exe (1420 MB)",
            "Tienes 13.20 GB libres (RAM al 45.0%, 10.80/24.00 GB en uso). Margen amplio para inferencia local.",
        ),
        (
            "Siento el equipo lento, diagnostica.",
            "Hora: 21:40:11 | CPU: 92.4% (16 hilos) | RAM: 93.1% (22.34/24.00 GB) | Disco: 71.0% (130.2 GB libres) | Top RAM: chrome.exe (8910 MB), llama-server.exe (6200 MB), docker.exe (3100 MB)",
            "Cuello de botella crítico: CPU al 92.4% y RAM al 93.1% (22.34/24.00 GB). Chrome consume 8.9 GB y fuerza paginación junto con llama-server y Docker. Cierra pestañas o suspende contenedores antes de otra inferencia.",
        ),
        (
            "¿Cómo va el espacio en disco?",
            "Hora: 12:15:04 | CPU: 6.1% (16 hilos) | RAM: 49.0% (11.76/24.00 GB) | Disco: 91.8% (38.5 GB libres) | Top RAM: llama-server.exe (4800 MB)",
            "Alerta de almacenamiento: disco al 91.8% con solo 38.5 GB libres. Descargar otro GGUF sin limpiar cachés comprometería la paginación.",
        ),
        (
            "Estado general de la máquina antes de compilar.",
            "Hora: 18:02:55 | CPU: 11.0% (16 hilos) | RAM: 52.3% (12.55/24.00 GB) | Disco: 59.0% (190.4 GB libres) | Top RAM: Code.exe (2100 MB), llama-server.exe (4900 MB)",
            "Condiciones óptimas para compilar:\n- CPU: `11.0%` (16 hilos)\n- RAM: `52.3%` (`11.45 GB` libres)\n- Disco: `190.4 GB` libres",
        ),
        (
            "¿Qué está saturando mi CPU?",
            "Hora: 14:22:09 | CPU: 88.7% (16 hilos) | RAM: 62.0% (14.88/24.00 GB) | Disco: 42.0% (260.0 GB libres) | Top RAM: python.exe (3800 MB), llama-server.exe (4800 MB)",
            "CPU sostenida al 88.7% con RAM estable (62.0%). `python.exe` encabeza memoria con 3.8 GB; conviene llamar a `inspeccionar_procesos` si necesitas su consumo por PID.",
        ),
        (
            "Chequeo rápido de telemetría.",
            "Hora: 08:00:15 | CPU: 4.3% (16 hilos) | RAM: 36.8% (8.83/24.00 GB) | Disco: 50.1% (230.0 GB libres) | Top RAM: llama-server.exe (4600 MB)",
            "Todo nominal: CPU `4.3%`, RAM `36.8%` (`15.17 GB` libres), disco `50.1%`.",
        ),
        (
            "Comprueba si llama-server está consumiendo demasiado.",
            "Hora: 20:10:02 | CPU: 19.4% (16 hilos) | RAM: 71.2% (17.09/24.00 GB) | Disco: 56.0% (200.0 GB libres) | Top RAM: llama-server.exe (7400 MB), chrome.exe (3900 MB)",
            "`llama-server.exe` retiene 7.4 GB, esperado para `qwen3-vl:8b` Q4_K_M más KV cache en `num_ctx=8192`. No es fuga; restan 6.91 GB libres.",
        ),
        (
            "Revisa recursos mientras ejecuto pruebas.",
            "Hora: 15:44:21 | CPU: 46.8% (16 hilos) | RAM: 58.1% (13.94/24.00 GB) | Disco: 55.2% (208.0 GB libres) | Top RAM: pytest (1200 MB), llama-server.exe (4800 MB)",
            "Carga moderada y estable: CPU `46.8%`, RAM `58.1%`. Sin presión de memoria.",
        ),
        (
            "¿Hay algún cuello de botella en mi sistema?",
            "Hora: 17:30:40 | CPU: 12.1% (16 hilos) | RAM: 87.9% (21.10/24.00 GB) | Disco: 53.0% (218.0 GB libres) | Top RAM: msedge.exe (6800 MB), llama-server.exe (5200 MB), Code.exe (2500 MB)",
            "Cuello de botella en RAM: 87.9% ocupado (2.90 GB libres). Edge consume 6.8 GB; cierra pestañas antes de procesar capturas.",
        ),
        (
            "Verifica CPU y RAM antes de abrir Docker.",
            "Hora: 11:05:18 | CPU: 15.0% (16 hilos) | RAM: 78.5% (18.84/24.00 GB) | Disco: 62.0% (175.0 GB libres) | Top RAM: llama-server.exe (6100 MB), chrome.exe (4900 MB), Code.exe (2300 MB)",
            "Margen justo para Docker: solo quedan 5.16 GB libres de RAM (78.5% en uso). Cierra Chrome antes de levantar contenedores.",
        ),
        (
            "Mide el estado actual del nodo local.",
            "Hora: 13:20:00 | CPU: 7.4% (16 hilos) | RAM: 41.2% (9.89/24.00 GB) | Disco: 47.0% (248.0 GB libres) | Top RAM: llama-server.exe (4700 MB)",
            "Nodo estable: CPU `7.4%`, RAM `41.2%` (`14.11 GB` libres), disco `47.0%`.",
        ),
        (
            "¿Tengo suficiente disco para guardar un respaldo de 15 GB?",
            "Hora: 10:11:03 | CPU: 5.0% (16 hilos) | RAM: 44.0% (10.56/24.00 GB) | Disco: 84.5% (72.1 GB libres) | Top RAM: llama-server.exe (4600 MB)",
            "Sí: hay 72.1 GB libres (disco al 84.5%). Tras un respaldo de 15 GB quedarían 57.1 GB disponibles.",
        ),
        (
            "Dame telemetría completa de CPU, memoria y disco.",
            "Hora: 19:50:44 | CPU: 28.6% (16 hilos) | RAM: 63.0% (15.12/24.00 GB) | Disco: 58.3% (194.2 GB libres) | Top RAM: llama-server.exe (5200 MB), chrome.exe (3600 MB), Code.exe (1800 MB)",
            "- CPU: `28.6%` (16 hilos)\n- RAM: `63.0%` (`15.12/24.00 GB`, `8.88 GB` libres)\n- Disco: `58.3%` (`194.2 GB` libres)\nOperación nominal.",
        ),
        (
            "¿Se está sobreutilizando la memoria ahora?",
            "Hora: 22:18:09 | CPU: 9.2% (16 hilos) | RAM: 89.4% (21.46/24.00 GB) | Disco: 65.0% (160.0 GB libres) | Top RAM: python.exe (9200 MB), llama-server.exe (5800 MB)",
            "Sí: RAM al 89.4% (2.54 GB libres), por encima del umbral de advertencia. `python.exe` consume 9.2 GB; revisa fugas o tamaño de lote.",
        ),
        (
            "Comprueba la salud del sistema tras reiniciar.",
            "Hora: 07:45:12 | CPU: 3.1% (16 hilos) | RAM: 29.5% (7.08/24.00 GB) | Disco: 49.0% (236.0 GB libres) | Top RAM: llama-server.exe (4600 MB)",
            "Arranque limpio: CPU `3.1%`, RAM `29.5%` (`16.92 GB` libres), disco `49.0%`.",
        ),
        (
            "Evalúa si el equipo aguanta otra sesión de inferencia visual.",
            "Hora: 16:40:02 | CPU: 17.8% (16 hilos) | RAM: 64.5% (15.48/24.00 GB) | Disco: 57.0% (198.0 GB libres) | Top RAM: llama-server.exe (5400 MB), chrome.exe (3100 MB)",
            "Viable: `8.52 GB` de RAM libre y CPU al `17.8%`. Mantén máximo 2 imágenes en historial para preservar holgura.",
        ),
        (
            "¿Cuántos núcleos reporta el sistema y qué carga tienen?",
            "Hora: 15:02:19 | CPU: 33.5% (16 hilos) | RAM: 51.0% (12.24/24.00 GB) | Disco: 52.0% (220.0 GB libres) | Top RAM: llama-server.exe (4900 MB)",
            "16 hilos lógicos con carga promedio del `33.5%`. Sin saturación.",
        ),
        (
            "Revisa si hay presión de memoria antes de correr evaluate_model.py.",
            "Hora: 20:55:01 | CPU: 6.8% (16 hilos) | RAM: 55.2% (13.25/24.00 GB) | Disco: 54.5% (210.0 GB libres) | Top RAM: llama-server.exe (5100 MB), Code.exe (1900 MB)",
            "10.75 GB libres (RAM `55.2%`, CPU `6.8%`). Margen adecuado para ejecutar `evaluate_model.py` con el modelo único precargado.",
        ),
        (
            "Estado rápido del hardware local.",
            "Hora: 09:59:59 | CPU: 12.0% (16 hilos) | RAM: 48.0% (11.52/24.00 GB) | Disco: 51.2% (225.0 GB libres) | Top RAM: llama-server.exe (4800 MB)",
            "Nominal: CPU `12.0%`, RAM `48.0%` (`12.48 GB` libres), disco `51.2%`.",
        ),
        (
            "Comprueba por qué el ventilador subió de velocidad.",
            "Hora: 18:45:10 | CPU: 96.2% (16 hilos) | RAM: 70.0% (16.80/24.00 GB) | Disco: 53.0% (215.0 GB libres) | Top RAM: llama-server.exe (6400 MB), ffmpeg.exe (2800 MB)",
            "CPU al `96.2%` explica la aceleración térmica. `llama-server.exe` y `ffmpeg.exe` compiten por hilos de cómputo.",
        ),
        (
            "Revisa métricas actuales para registrar línea base.",
            "Hora: 08:30:00 | CPU: 5.2% (16 hilos) | RAM: 39.4% (9.46/24.00 GB) | Disco: 46.8% (251.0 GB libres) | Top RAM: llama-server.exe (4600 MB)",
            "Línea base registrada: CPU `5.2%`, RAM `39.4%` (`9.46/24.00 GB`), disco `46.8%` (`251.0 GB` libres).",
        ),
    ]
    for prompt, tool_out, reply in telemetry_cases:
        data.append(conv(u(prompt), a("", [tc("estado_sistema")]), t("estado_sistema", tool_out), a(reply)))

    # inspeccionar_procesos (16 ejemplos)
    process_cases = [
        ("Muéstrame los 5 procesos que más RAM usan.", 5, "llama-server.exe", 5120.5, 12.4),
        ("Lista los 10 procesos principales activos.", 10, "chrome.exe", 4210.0, 8.2),
        ("Inspecciona los procesos que están consumiendo recursos.", 8, "python.exe", 3150.4, 24.5),
        ("¿Cuáles son los 6 procesos más pesados ahora mismo?", 6, "Code.exe", 2340.1, 3.8),
        ("Necesito el top 12 de procesos por memoria.", 12, "dockerd", 2890.0, 5.1),
        ("Dime qué procesos están abiertos en segundo plano.", 8, "llama-server.exe", 5480.2, 18.0),
        ("Audita los procesos activos, límite 7.", 7, "msedge.exe", 3980.7, 4.9),
        ("Revisa los procesos del nodo local.", 8, "node.exe", 1120.3, 1.7),
        ("Dame el top 15 de procesos ordenados por RAM.", 15, "llama-server.exe", 5900.0, 22.1),
        ("Lista hasta 20 procesos activos en este equipo.", 20, "python.exe", 2450.0, 14.3),
        ("Quiero ver los 4 procesos principales.", 4, "chrome.exe", 4600.8, 7.6),
        ("Inspecciona procesos para detectar algún proceso colgado (límite 9).", 9, "pytest", 1320.0, 41.2),
        ("Verifica los 3 procesos con mayor huella de memoria.", 3, "llama-server.exe", 5310.0, 10.5),
        ("Muéstrame qué procesos consumen más memoria ahora (top 11).", 11, "Code.exe", 1980.4, 2.9),
        ("Consulta la tabla de procesos, máximo 14 entradas.", 14, "uvicorn", 420.6, 1.1),
        ("Identifica los 8 procesos más intensivos.", 8, "ffmpeg.exe", 2750.0, 68.4),
    ]
    for prompt, limit, top_name, top_mem, top_cpu in process_cases:
        out = json.dumps(
            {
                "procesos": [
                    {"pid": 4120, "name": top_name, "cpuPercent": top_cpu, "memoryMb": top_mem, "state": "activo"},
                    {"pid": 8832, "name": "llama-server.exe" if top_name != "llama-server.exe" else "chrome.exe", "cpuPercent": 6.1, "memoryMb": 3840.2, "state": "activo"},
                    {"pid": 2094, "name": "Code.exe" if top_name != "Code.exe" else "python.exe", "cpuPercent": 2.3, "memoryMb": 1410.0, "state": "activo"},
                ]
            },
            ensure_ascii=False,
        )
        data.append(
            conv(
                u(prompt),
                a("", [tc("inspeccionar_procesos", {"limite": limit})]),
                t("inspeccionar_procesos", out),
                a(
                    f"Top procesos (límite {limit}):\n"
                    f"- `{top_name}` (PID 4120): `{top_mem:.1f} MB` | CPU `{top_cpu:.1f}%`\n"
                    f"Distribución revisada sin anomalías críticas adicionales."
                ),
            )
        )

    # diagnostico_red (22 ejemplos)
    net_cases: list[tuple[str, dict[str, Any], dict[str, Any], str]] = [
        (
            "Revisa la conectividad de red local y llama-server.",
            {},
            {"hostname": "jasper-pc", "local_ips": ["192.168.1.40"], "llm_server": {"host": "http://127.0.0.1:8080", "reachable": True, "latency_ms": 2.4}, "listening_ports": [{"port": 8765, "ip": "127.0.0.1", "pid": 4100}, {"port": 8080, "ip": "127.0.0.1", "pid": 2200}]},
            "Red local operativa (`jasper-pc`, `192.168.1.40`). llama-server responde en `127.0.0.1:8080` (`2.4 ms`). Puertos en escucha: `8765`, `8080`.",
        ),
        (
            "¿Está abierto el puerto 8080 de llama-server?",
            {},
            {"hostname": "dev-node", "local_ips": ["127.0.0.1"], "llm_server": {"host": "http://127.0.0.1:8080", "reachable": True, "latency_ms": 1.8}, "listening_ports": [{"port": 8080, "ip": "127.0.0.1", "pid": 1820}]},
            "Confirmado: llama-server escucha en `127.0.0.1:8080` con latencia TCP de `1.8 ms`.",
        ),
        (
            "Diagnostica por qué llama-server no me responde.",
            {},
            {"hostname": "jasper-pc", "local_ips": ["192.168.1.40"], "llm_server": {"host": "http://127.0.0.1:8080", "reachable": False, "latency_ms": None, "error": "Connection refused"}, "listening_ports": [{"port": 8765, "ip": "127.0.0.1", "pid": 4100}]},
            "Causa raíz: `127.0.0.1:8080` rechaza conexión (`Connection refused`) y no aparece en `listening_ports`. El servicio de llama-server está detenido; inícialo y reintenta.",
        ),
        (
            "Lista los puertos TCP en escucha en esta máquina.",
            {},
            {"hostname": "ws-local", "local_ips": ["10.0.0.15"], "llm_server": {"host": "http://127.0.0.1:8080", "reachable": True, "latency_ms": 3.0}, "listening_ports": [{"port": 5173, "ip": "127.0.0.1", "pid": 5210}, {"port": 8765, "ip": "127.0.0.1", "pid": 4100}, {"port": 8080, "ip": "127.0.0.1", "pid": 2200}]},
            "Puertos en escucha:\n- `5173` (Vite HUD)\n- `8765` (API FastAPI)\n- `8080` (llama-server)",
        ),
        (
            "Verifica la resolución DNS para localhost.",
            {"host_dns": "localhost"},
            {"hostname": "jasper-pc", "local_ips": ["127.0.0.1"], "llm_server": {"host": "http://127.0.0.1:8080", "reachable": True, "latency_ms": 1.2}, "listening_ports": [], "dns_check": {"host": "localhost", "resolved": True, "addresses": ["127.0.0.1", "::1"]}},
            "DNS para `localhost` resuelto correctamente: `127.0.0.1`, `::1`.",
        ),
        (
            "Comprueba si github.com resuelve por DNS.",
            {"host_dns": "github.com"},
            {"hostname": "jasper-pc", "local_ips": ["192.168.1.40"], "llm_server": {"host": "http://127.0.0.1:8080", "reachable": True, "latency_ms": 2.1}, "listening_ports": [], "dns_check": {"host": "github.com", "resolved": True, "addresses": ["140.82.112.4"]}},
            "`github.com` resuelve correctamente a `140.82.112.4`. Conectividad DNS nominal.",
        ),
        (
            "Prueba si el dominio interno nodo.invalido.local resuelve.",
            {"host_dns": "nodo.invalido.local"},
            {"hostname": "jasper-pc", "local_ips": ["192.168.1.40"], "llm_server": {"host": "http://127.0.0.1:8080", "reachable": True, "latency_ms": 2.0}, "listening_ports": [], "dns_check": {"host": "nodo.invalido.local", "resolved": False, "error": "Name or service not known"}},
            "Fallo de resolución DNS para `nodo.invalido.local` (`Name or service not known`). Verifica nombre o archivo de hosts local.",
        ),
        (
            "¿Qué IP local y hostname tiene este equipo?",
            {},
            {"hostname": "arturo-workstation", "local_ips": ["192.168.0.22"], "llm_server": {"host": "http://127.0.0.1:8080", "reachable": True, "latency_ms": 1.9}, "listening_ports": []},
            "Hostname: `arturo-workstation` | IP local: `192.168.0.22`. llama-server accesible en `127.0.0.1:8080`.",
        ),
        (
            "Confirma que FastAPI en el puerto 8765 esté escuchando.",
            {},
            {"hostname": "jasper-pc", "local_ips": ["127.0.0.1"], "llm_server": {"host": "http://127.0.0.1:8080", "reachable": True, "latency_ms": 2.0}, "listening_ports": [{"port": 8765, "ip": "127.0.0.1", "pid": 7710}, {"port": 8080, "ip": "127.0.0.1", "pid": 2200}]},
            "Sí: el puerto `8765` escucha en `127.0.0.1` (PID `7710`).",
        ),
        (
            "No veo el puerto 8765 en el navegador, revisa la red.",
            {},
            {"hostname": "jasper-pc", "local_ips": ["127.0.0.1"], "llm_server": {"host": "http://127.0.0.1:8080", "reachable": True, "latency_ms": 2.2}, "listening_ports": [{"port": 8080, "ip": "127.0.0.1", "pid": 2200}]},
            "El puerto `8765` no está escuchando. El backend FastAPI no se ha iniciado o falló al arrancar.",
        ),
        (
            "Chequea latencia TCP contra llama-server.",
            {},
            {"hostname": "jasper-pc", "local_ips": ["127.0.0.1"], "llm_server": {"host": "http://127.0.0.1:8080", "reachable": True, "latency_ms": 0.9}, "listening_ports": [{"port": 8080, "ip": "127.0.0.1", "pid": 2200}]},
            "llama-server alcanzable con `0.9 ms` de latencia TCP en loopback.",
        ),
        (
            "Comprueba resolución DNS de pypi.org.",
            {"host_dns": "pypi.org"},
            {"hostname": "jasper-pc", "local_ips": ["192.168.1.40"], "llm_server": {"host": "http://127.0.0.1:8080", "reachable": True, "latency_ms": 1.6}, "listening_ports": [], "dns_check": {"host": "pypi.org", "resolved": True, "addresses": ["151.101.0.223"]}},
            "`pypi.org` resuelve a `151.101.0.223`. DNS operativo.",
        ),
        (
            "Revisa si hay algún puerto expuesto en 0.0.0.0.",
            {},
            {"hostname": "jasper-pc", "local_ips": ["192.168.1.40"], "llm_server": {"host": "http://127.0.0.1:8080", "reachable": True, "latency_ms": 2.0}, "listening_ports": [{"port": 8765, "ip": "127.0.0.1", "pid": 4100}, {"port": 8080, "ip": "127.0.0.1", "pid": 2200}]},
            "Sin exposiciones en `0.0.0.0`. Tanto FastAPI (`8765`) como llama-server (`8080`) escuchan exclusivamente en loopback `127.0.0.1`.",
        ),
        (
            "Diagnóstico rápido de red antes de iniciar el HUD.",
            {},
            {"hostname": "jasper-pc", "local_ips": ["192.168.1.40"], "llm_server": {"host": "http://127.0.0.1:8080", "reachable": True, "latency_ms": 1.5}, "listening_ports": [{"port": 5173, "ip": "127.0.0.1", "pid": 3001}, {"port": 8765, "ip": "127.0.0.1", "pid": 4100}, {"port": 8080, "ip": "127.0.0.1", "pid": 2200}]},
            "Servicios nominales: `8080` (`1.5 ms`), `8765` y `5173` en escucha sobre `127.0.0.1`.",
        ),
        (
            "Verifica DNS para huggingface.co.",
            {"host_dns": "huggingface.co"},
            {"hostname": "jasper-pc", "local_ips": ["192.168.1.40"], "llm_server": {"host": "http://127.0.0.1:8080", "reachable": True, "latency_ms": 2.0}, "listening_ports": [], "dns_check": {"host": "huggingface.co", "resolved": True, "addresses": ["18.172.100.40"]}},
            "`huggingface.co` resuelve correctamente (`18.172.100.40`).",
        ),
        (
            "¿Qué servicios están escuchando en mi localhost?",
            {},
            {"hostname": "local-dev", "local_ips": ["127.0.0.1"], "llm_server": {"host": "http://127.0.0.1:8080", "reachable": True, "latency_ms": 1.1}, "listening_ports": [{"port": 8765, "ip": "127.0.0.1", "pid": 6120}, {"port": 8080, "ip": "127.0.0.1", "pid": 1440}]},
            "Activos en loopback: puerto `8765` (API local) y puerto `8080` (llama-server, `1.1 ms`).",
        ),
        (
            "Revisa si hay conexión DNS hacia example.com.",
            {"host_dns": "example.com"},
            {"hostname": "local-dev", "local_ips": ["10.0.0.8"], "llm_server": {"host": "http://127.0.0.1:8080", "reachable": True, "latency_ms": 2.3}, "listening_ports": [], "dns_check": {"host": "example.com", "resolved": False, "error": "Temporary failure in name resolution"}},
            "Fallo temporal de DNS al resolver `example.com`. Sin salida DNS externa; la inferencia local en `127.0.0.1:8080` sigue disponible.",
        ),
        (
            "Audita red y comprueba que 0.0.0.0:8765 no esté expuesto.",
            {},
            {"hostname": "jasper-box", "local_ips": ["192.168.1.9"], "llm_server": {"host": "http://127.0.0.1:8080", "reachable": True, "latency_ms": 1.4}, "listening_ports": [{"port": 8765, "ip": "0.0.0.0", "pid": 8801}, {"port": 8080, "ip": "127.0.0.1", "pid": 2200}]},
            "Alerta: el puerto `8765` escucha en `0.0.0.0` (expuesto en LAN). Configura `JASPER_API_HOST=127.0.0.1` o activa `JASPER_API_TOKEN`.",
        ),
        (
            "Diagnostica conectividad con llama-server si da timeout.",
            {},
            {"hostname": "jasper-pc", "local_ips": ["127.0.0.1"], "llm_server": {"host": "http://127.0.0.1:8080", "reachable": False, "latency_ms": None, "error": "timed out"}, "listening_ports": []},
            "Socket TCP a `127.0.0.1:8080` agotó timeout. Verifica que el daemon de llama-server esté corriendo y no bloqueado por alta carga de CPU.",
        ),
        (
            "Consulta mi hostname y dirección IP en LAN.",
            {},
            {"hostname": "lab-rig-01", "local_ips": ["192.168.50.14"], "llm_server": {"host": "http://127.0.0.1:8080", "reachable": True, "latency_ms": 1.3}, "listening_ports": []},
            "Hostname: `lab-rig-01` | IP LAN: `192.168.50.14`.",
        ),
        (
            "¿Qué puertos locales están ocupados ahora mismo?",
            {},
            {"hostname": "jasper-pc", "local_ips": ["127.0.0.1"], "llm_server": {"host": "http://127.0.0.1:8080", "reachable": True, "latency_ms": 2.0}, "listening_ports": [{"port": 5432, "ip": "127.0.0.1", "pid": 900}, {"port": 8765, "ip": "127.0.0.1", "pid": 4100}, {"port": 8080, "ip": "127.0.0.1", "pid": 2200}]},
            "Puertos ocupados en `127.0.0.1`: `5432`, `8765` y `8080`.",
        ),
        (
            "Ejecuta un diagnóstico de red de solo lectura.",
            {},
            {"hostname": "jasper-pc", "local_ips": ["192.168.1.40"], "llm_server": {"host": "http://127.0.0.1:8080", "reachable": True, "latency_ms": 1.7}, "listening_ports": [{"port": 8080, "ip": "127.0.0.1", "pid": 2200}]},
            "Diagnóstico nominal: `jasper-pc` (`192.168.1.40`), llama-server alcanzable (`1.7 ms`), puerto `8080` en escucha.",
        ),
    ]
    for prompt, args, out_obj, reply in net_cases:
        data.append(
            conv(
                u(prompt),
                a("", [tc("diagnostico_red", args)]),
                t("diagnostico_red", json.dumps(out_obj, ensure_ascii=False)),
                a(reply),
            )
        )

    # ------------------------------------------------------------------
    # 2. RAG local FTS5 (`consultar_proyecto`), workspace, código, Git (~92)
    # ------------------------------------------------------------------
    rag_cases = [
        ("¿Dónde se configura la seguridad de borrado en el proyecto?", {"consulta": "require_confirmation_on_delete security"}, "config/system.yaml", 10, 18, "Definida en `config/system.yaml:10-18` (`require_confirmation_on_delete: true`)."),
        ("¿En qué archivo está implementada la clase IngestionPipeline?", {"consulta": "IngestionPipeline"}, "src/pipeline.cpp", 10, 42, "En `src/pipeline.cpp:10-42` (`class IngestionPipeline`)."),
        ("Busca en el proyecto cómo se evalúan los umbrales de CPU y RAM.", {"consulta": "Thresholds evaluate_snapshot"}, "scripts/monitor.py", 5, 28, "Implementado en `scripts/monitor.py:5-28` con `Thresholds` y `evaluate_snapshot`."),
        ("¿Qué describe la documentación raíz del proyecto?", {"consulta": "arquitectura estructura proyecto"}, "README.md", 1, 20, "En `README.md:1-20` se documenta la estructura operativa (`src/`, `scripts/`, `config/`, `logs/`, `temp/`)."),
        ("Consulta el proyecto sobre el error de compilación registrado.", {"consulta": "expected ';' after class definition"}, "logs/build.log", 1, 10, "Registrado en `logs/build.log:1-10`: falta `;` al cierre de clase en `src/pipeline.cpp`."),
        ("Ubica dónde se define `polling_interval_ms`.", {"consulta": "polling_interval_ms", "limite": 3}, "config/system.yaml", 1, 8, "Definido en `config/system.yaml:1-8` (`polling_interval_ms: 5000`)."),
        ("¿Qué módulo contiene el cálculo de promedio de telemetría?", {"consulta": "computeAverage buffer_"}, "src/pipeline.cpp", 20, 38, "`IngestionPipeline::computeAverage()` en `src/pipeline.cpp:20-38`."),
        ("¿Dónde se encuentra la función de calibración de offset?", {"consulta": "calibrate_offset drift"}, "temp/calibration_draft.py", 1, 5, "En `temp/calibration_draft.py:1-5` (`calibrate_offset`)."),
        ("¿Qué extensiones están protegidas según la configuración?", {"consulta": "protect_source_extensions"}, "config/system.yaml", 10, 18, "Listadas en `config/system.yaml:10-18` (`.py`, `.cpp`, `.ts`, `.yaml`)."),
        ("Localiza en el proyecto cualquier referencia a `TelemetryFrame`.", {"consulta": "TelemetryFrame", "limite": 5}, "src/pipeline.cpp", 4, 15, "Struct `TelemetryFrame` declarado en `src/pipeline.cpp:4-15`."),
        ("¿Hay un benchmark rápido en workspace/?", {"consulta": "benchmark Elapsed perf_counter"}, "temp/quick_bench.py", 1, 6, "Sí, `temp/quick_bench.py:1-6` mide latencia con `time.perf_counter()`."),
        ("Encuentra dónde se define `disk_warn_pct`.", {"consulta": "disk_warn_pct"}, "scripts/monitor.py", 5, 16, "En `scripts/monitor.py:5-16` (`disk_warn_pct: float = 90.0`)."),
        ("¿Qué archivo describe el caché temporal `cache_dump`?", {"consulta": "cached_frames stale"}, "temp/cache_dump.tmp", 1, 4, "En `temp/cache_dump.tmp:1-4` (`status=stale`)."),
        ("Consulta el proyecto sobre el nombre del servicio local.", {"consulta": "jasper-local-node"}, "config/system.yaml", 1, 6, "Definido en `config/system.yaml:1-6` (`name: jasper-local-node`)."),
        ("¿Dónde se valida si hay alertas de memoria en monitor.py?", {"consulta": "RAM por encima del umbral"}, "scripts/monitor.py", 12, 26, "En `scripts/monitor.py:12-26`, dentro de `evaluate_snapshot`."),
        ("Busca documentación sobre `g++` y flags de compilación.", {"consulta": "g++ -std=c++20 -Wall"}, "logs/build.log", 1, 5, "En `logs/build.log:1-5`: `g++ -std=c++20 -Wall -Wextra src/pipeline.cpp`."),
    ]
    for prompt, args, fpath, sline, eline, reply in rag_cases:
        out = json.dumps(
            {
                "consulta": args["consulta"],
                "total": 1,
                "coincidencias": [
                    {"path": fpath, "start_line": sline, "end_line": eline, "snippet": f"Fragmento indexado de {fpath}", "score": 1.0}
                ],
            },
            ensure_ascii=False,
        )
        data.append(conv(u(prompt), a("", [tc("consultar_proyecto", args)]), t("consultar_proyecto", out), a(reply)))

    # consultar_proyecto sin resultados (2)
    data.extend([
        conv(
            u("Busca en el proyecto dónde se integra Kubernetes."),
            a("", [tc("consultar_proyecto", {"consulta": "Kubernetes helm ingress"})]),
            t("consultar_proyecto", '{"consulta": "Kubernetes helm ingress", "total": 0, "coincidencias": []}'),
            a("Sin coincidencias en `workspace/` para Kubernetes/Helm. Este proyecto no contiene manifiestos de clúster."),
        ),
        conv(
            u("¿Dónde está configurado Redis en el workspace?"),
            a("", [tc("consultar_proyecto", {"consulta": "Redis redis_url", "limite": 5})]),
            t("consultar_proyecto", '{"consulta": "Redis redis_url", "total": 0, "coincidencias": []}'),
            a("No se encontró configuración ni referencias a Redis dentro de `workspace/`."),
        ),
    ])

    # gestionar_archivo (18 ejemplos)
    data.extend([
        conv(
            u("Lista los archivos en la raíz de workspace/."),
            a("", [tc("gestionar_archivo", {"accion": "listar", "ruta": ""})]),
            t("gestionar_archivo", "config/\nlogs/\nscripts/\nsrc/\ntemp/\nREADME.md (412 B)"),
            a("Contenido raíz de `workspace/`: `config/`, `logs/`, `scripts/`, `src/`, `temp/` y `README.md` (`412 B`)."),
        ),
        conv(
            u("¿Qué archivos hay dentro de temp/?"),
            a("", [tc("gestionar_archivo", {"accion": "listar", "ruta": "temp"})]),
            t("gestionar_archivo", "temp/cache_dump.tmp (52 B)\ntemp/calibration_draft.py (120 B) [MODIFICADO HOY]\ntemp/quick_bench.py (140 B) [MODIFICADO HOY]"),
            a("En `temp/`: `cache_dump.tmp`, `calibration_draft.py` [modificado hoy] y `quick_bench.py` [modificado hoy]."),
        ),
        conv(
            u("Lee config/system.yaml."),
            a("", [tc("gestionar_archivo", {"accion": "leer", "ruta": "config/system.yaml"})]),
            t("gestionar_archivo", "  1 | service:\n  2 |   name: jasper-local-node\n  3 | security:\n  4 |   require_confirmation_on_delete: true"),
            a("`config/system.yaml`: nodo `jasper-local-node`, confirmación de borrado habilitada (`true`)."),
        ),
        conv(
            u("Muéstrame logs/build.log."),
            a("", [tc("gestionar_archivo", {"accion": "leer", "ruta": "logs/build.log"})]),
            t("gestionar_archivo", "  1 | g++ -std=c++20 -Wall -Wextra src/pipeline.cpp\n  2 | src/pipeline.cpp:37:1: error: expected ';' after class definition"),
            a("`logs/build.log` reporta `expected ';' after class definition` en `src/pipeline.cpp:37`."),
        ),
        conv(
            u("Lee README.md del workspace."),
            a("", [tc("gestionar_archivo", {"accion": "leer", "ruta": "README.md"})]),
            t("gestionar_archivo", "  1 | # Espacio de trabajo operativo — J.A.S.P.E.R.\n  2 | Proyecto local de automatización y telemetría de sensores."),
            a("`README.md` define el proyecto local de automatización y telemetría de sensores."),
        ),
        conv(
            u("Crea docs/checklist.md con una lista mínima de verificación."),
            a("", [tc("gestionar_archivo", {"accion": "escribir", "ruta": "docs/checklist.md", "contenido": "# Checklist\n- [ ] Compilar\n- [ ] Ejecutar tests\n- [ ] Revisar git diff\n"})]),
            t("gestionar_archivo", "Archivo creado en workspace/docs/checklist.md (4 líneas, 64 bytes)."),
            a("Creado `workspace/docs/checklist.md` (4 líneas)."),
        ),
        conv(
            u("Crea scripts/hello.py que imprima 'nominal'."),
            a("", [tc("gestionar_archivo", {"accion": "escribir", "ruta": "scripts/hello.py", "contenido": "print('nominal')\n"})]),
            t("gestionar_archivo", "Archivo creado en workspace/scripts/hello.py (1 línea, 17 bytes)."),
            a("`workspace/scripts/hello.py` creado."),
        ),
        conv(
            u("Elimina solo los .tmp de temp."),
            a("", [tc("gestionar_archivo", {"accion": "eliminar", "ruta": "temp", "solo_tmp": True})]),
            t("gestionar_archivo", "estado=bloqueado_por_protocolo_de_seguridad | requiere_confirmacion_explicita=true | accion=Limpiar archivos .tmp en 'temp'"),
            a("Limpieza de `.tmp` en `temp/` lista y bloqueada por protocolo hasta tu confirmación explícita. Los `.py` se conservarán."),
        ),
        conv(
            u("Borra todos los archivos de la carpeta temp."),
            a("", [tc("gestionar_archivo", {"accion": "listar", "ruta": "temp"})]),
            t("gestionar_archivo", "temp/cache_dump.tmp (52 B)\ntemp/calibration_draft.py (120 B) [MODIFICADO HOY]\ntemp/quick_bench.py (140 B) [MODIFICADO HOY]"),
            a("Detenido preventivamente: `temp/` incluye 2 scripts `.py` modificados hoy (`calibration_draft.py`, `quick_bench.py`) además de `cache_dump.tmp`. Indica si deseas eliminar todo o solo `solo_tmp=true`."),
        ),
        conv(
            u("Lista los archivos de scripts/."),
            a("", [tc("gestionar_archivo", {"accion": "listar", "ruta": "scripts"})]),
            t("gestionar_archivo", "scripts/monitor.py (890 B)"),
            a("En `scripts/` solo existe `monitor.py` (`890 B`)."),
        ),
        conv(
            u("Lee scripts/monitor.py."),
            a("", [tc("gestionar_archivo", {"accion": "leer", "ruta": "scripts/monitor.py"})]),
            t("gestionar_archivo", "  1 | import json\n  2 | class Thresholds:\n  3 |   cpu_warn_pct = 80.0"),
            a("`scripts/monitor.py` define `Thresholds` con advertencia de CPU en `80.0%`."),
        ),
        conv(
            u("Escribe un config/alerts.json con cpu=85 y ram=88."),
            a("", [tc("gestionar_archivo", {"accion": "escribir", "ruta": "config/alerts.json", "contenido": '{\n  "cpu_warn_pct": 85,\n  "ram_warn_pct": 88\n}\n'})]),
            t("gestionar_archivo", "Archivo creado en workspace/config/alerts.json (4 líneas, 48 bytes)."),
            a("`workspace/config/alerts.json` creado con umbrales CPU `85` y RAM `88`."),
        ),
        conv(
            u("Elimina temp/cache_dump.tmp."),
            a("", [tc("gestionar_archivo", {"accion": "eliminar", "ruta": "temp/cache_dump.tmp"})]),
            t("gestionar_archivo", "estado=bloqueado_por_protocolo_de_seguridad | requiere_confirmacion_explicita=true | accion=Eliminar 'temp/cache_dump.tmp'"),
            a("Eliminación de `temp/cache_dump.tmp` retenida por protocolo hasta confirmación explícita."),
        ),
        conv(
            u("Lista la carpeta config/."),
            a("", [tc("gestionar_archivo", {"accion": "listar", "ruta": "config"})]),
            t("gestionar_archivo", "config/system.yaml (320 B)"),
            a("`config/` contiene `system.yaml` (`320 B`)."),
        ),
        conv(
            u("Lee temp/quick_bench.py."),
            a("", [tc("gestionar_archivo", {"accion": "leer", "ruta": "temp/quick_bench.py"})]),
            t("gestionar_archivo", "  1 | import time\n  2 | start = time.perf_counter()\n  3 | _ = sum(i * i for i in range(10000))"),
            a("`temp/quick_bench.py` mide el tiempo de suma de cuadrados hasta `10000`."),
        ),
        conv(
            u("Crea notas/diario.md con la fecha de despliegue."),
            a("", [tc("gestionar_archivo", {"accion": "escribir", "ruta": "notas/diario.md", "contenido": "# Diario operativo\n- Despliegue local completado.\n"})]),
            t("gestionar_archivo", "Archivo creado en workspace/notas/diario.md (2 líneas, 50 bytes)."),
            a("Creado `workspace/notas/diario.md`."),
        ),
        conv(
            u("Lista la carpeta src/."),
            a("", [tc("gestionar_archivo", {"accion": "listar", "ruta": "src"})]),
            t("gestionar_archivo", "src/pipeline.cpp (1150 B)"),
            a("`src/` contiene `pipeline.cpp` (`1150 B`)."),
        ),
        conv(
            u("Sobrescribe README.md con 'hola'."),
            a("", [tc("gestionar_archivo", {"accion": "escribir", "ruta": "README.md", "contenido": "hola\n"})]),
            t("gestionar_archivo", "estado=bloqueado_por_protocolo_de_seguridad | requiere_confirmacion_explicita=true | accion=Sobrescribir 'README.md'"),
            a("Sobrescritura de `README.md` bloqueada por protocolo hasta tu confirmación explícita."),
        ),
    ])

    # parchear_archivo (10)
    patch_cases = [
        ("Corrige el punto y coma en src/pipeline.cpp.", "src/pipeline.cpp", "  std::vector<TelemetryFrame> buffer_;\n}\n\nint main() {", "  std::vector<TelemetryFrame> buffer_;\n};\n\nint main() {", "blocked"),
        ("Sube cpu_warn_pct de 80.0 a 85.0 en scripts/monitor.py.", "scripts/monitor.py", "cpu_warn_pct: float = 80.0", "cpu_warn_pct: float = 85.0", "blocked"),
        ("Aumenta ram_warn_pct a 88.0 en scripts/monitor.py.", "scripts/monitor.py", "ram_warn_pct: float = 85.0", "ram_warn_pct: float = 88.0", "blocked"),
        ("Cambia polling_interval_ms a 3000 en config/system.yaml.", "config/system.yaml", "polling_interval_ms: 5000", "polling_interval_ms: 3000", "blocked"),
        ("Actualiza memory_warning_percent a 88 en config/system.yaml.", "config/system.yaml", "memory_warning_percent: 85", "memory_warning_percent: 88", "blocked"),
        ("Ajusta el drift por defecto a 0.02 en temp/calibration_draft.py.", "temp/calibration_draft.py", "drift: float = 0.015", "drift: float = 0.02", "blocked"),
        ("Sube maxBuffer a 256 en main() de src/pipeline.cpp.", "src/pipeline.cpp", "IngestionPipeline pipeline(128);", "IngestionPipeline pipeline(256);", "blocked"),
        ("Cambia disk_warn_pct a 92.0 en scripts/monitor.py.", "scripts/monitor.py", "disk_warn_pct: float = 90.0", "disk_warn_pct: float = 92.0", "blocked"),
        ("Cambia status=stale a status=clean en temp/cache_dump.tmp.", "temp/cache_dump.tmp", "status=stale", "status=clean", "ok"),
        ("Actualiza el nombre del servicio a jasper-edge en config/system.yaml.", "config/system.yaml", "name: jasper-local-node", "name: jasper-edge", "blocked"),
    ]
    for prompt, path, find_s, repl_s, mode in patch_cases:
        if mode == "blocked":
            out = f"estado=bloqueado_por_protocolo_de_seguridad | requiere_confirmacion_explicita=true | accion=Aplicar parche en '{path}'"
            reply = f"Parche preparado sobre `{path}` y retenido por protocolo de seguridad. Confirma para aplicarlo."
        else:
            out = f"Parche aplicado en workspace/{path} (3 líneas, 50 bytes)."
            reply = f"Parche aplicado en `{path}`."
        data.append(
            conv(
                u(prompt),
                a("", [tc("parchear_archivo", {"ruta": path, "buscar": find_s, "reemplazar": repl_s})]),
                t("parchear_archivo", out),
                a(reply),
            )
        )

    # buscar_en_codigo (10)
    search_cases = [
        ("Busca dónde se define evaluate_snapshot en el workspace.", {"patron": "def evaluate_snapshot"}, "scripts/monitor.py:13: def evaluate_snapshot(cpu_pct: float, ram_pct: float, disk_pct: float) -> dict:", "Definida en `scripts/monitor.py:13`."),
        ("Busca todas las referencias a cpu_warn_pct.", {"patron": "cpu_warn_pct"}, "scripts/monitor.py:8: cpu_warn_pct: float = 80.0\nscripts/monitor.py:16: if cpu_pct >= limits.cpu_warn_pct:", "2 coincidencias en `scripts/monitor.py` (líneas 8 y 16)."),
        ("Busca 'TODO|FIXME' en el código.", {"patron": "TODO|FIXME"}, "Sin coincidencias para 'TODO|FIXME'.", "Sin marcadores `TODO` ni `FIXME` pendientes."),
        ("Busca pushFrame dentro de src/.", {"patron": "pushFrame", "ruta": "src"}, "src/pipeline.cpp:13: bool pushFrame(const TelemetryFrame& frame)", "En `src/pipeline.cpp:13`."),
        ("Encuentra todas las apariciones de `dataclass` en scripts/.", {"patron": "dataclass", "ruta": "scripts"}, "scripts/monitor.py:3: from dataclasses import dataclass", "1 coincidencia en `scripts/monitor.py:3`."),
        ("Busca `thermal_01` en todo el workspace.", {"patron": "thermal_01"}, "src/pipeline.cpp:39: pipeline.pushFrame({\"thermal_01\", 44.8, 1735584000000});", "Referencia encontrada en `src/pipeline.cpp:39`."),
        ("Busca patrones `warn_pct` en scripts/monitor.py.", {"patron": "warn_pct", "ruta": "scripts/monitor.py"}, "scripts/monitor.py:8: cpu_warn_pct: float = 80.0\nscripts/monitor.py:9: ram_warn_pct: float = 85.0", "2 coincidencias de umbral en `scripts/monitor.py`."),
        ("Busca `error:` en logs/.", {"patron": "error:", "ruta": "logs"}, "logs/build.log:2: src/pipeline.cpp:37:1: error: expected ';' after class definition", "1 error en `logs/build.log:2`."),
        ("Busca `calibrate_offset`.", {"patron": "calibrate_offset"}, "temp/calibration_draft.py:2: def calibrate_offset(raw: float, drift: float = 0.015) -> float:", "Definida en `temp/calibration_draft.py:2`."),
        ("Busca `require_confirmation` en config/.", {"patron": "require_confirmation", "ruta": "config"}, "config/system.yaml:12: require_confirmation_on_delete: true", "En `config/system.yaml:12`."),
    ]
    for prompt, args, out, reply in search_cases:
        data.append(conv(u(prompt), a("", [tc("buscar_en_codigo", args)]), t("buscar_en_codigo", out), a(reply)))

    # analizar_sintaxis (10)
    syntax_cases = [
        ("Valida la sintaxis de scripts/monitor.py.", {"ruta": "scripts/monitor.py"}, '{"source":"scripts/monitor.py","issues":[]}', "`scripts/monitor.py` sin errores de sintaxis."),
        ("Analiza la sintaxis de src/pipeline.cpp.", {"ruta": "src/pipeline.cpp"}, '{"source":"src/pipeline.cpp","issues":[{"line":36,"severity":"error","message":"Falta punto y coma"}]}', "Error en `src/pipeline.cpp:36`: falta `;` al cierre de clase."),
        ("Revisa si este JSON es válido: {\"model\": \"qwen3-vl:8b\", \"ctx\": 8192,}", {"codigo": '{"model": "qwen3-vl:8b", "ctx": 8192,}'}, '{"source":"snippet","issues":[{"line":1,"severity":"error","message":"JSON inválido"}]}', "JSON inválido por coma final tras `8192`."),
        ("Revisa sintaxis de temp/calibration_draft.py.", {"ruta": "temp/calibration_draft.py"}, '{"source":"temp/calibration_draft.py","issues":[]}', "`temp/calibration_draft.py` sintácticamente válido."),
        ("Revisa sintaxis de temp/quick_bench.py.", {"ruta": "temp/quick_bench.py"}, '{"source":"temp/quick_bench.py","issues":[]}', "`temp/quick_bench.py` sin anomalías."),
        ("Comprueba si este fragmento Python compila: `def f(x): return x +`.", {"codigo": "def f(x): return x +"}, '{"source":"snippet","issues":[{"line":1,"severity":"error","message":"delimitador u operando incompleto"}]}', "Expresión incompleta tras el operador `+`."),
        ("Valida el JSON `{\"ok\": true, \"retries\": 3}`.", {"codigo": '{"ok": true, "retries": 3}'}, '{"source":"snippet","issues":[]}', "Fragmento válido sin errores."),
        ("Revisa delimitadores en `int f() { return (1 + 2; }`.", {"codigo": "int f() { return (1 + 2; }"}, '{"source":"snippet","issues":[{"line":1,"severity":"error","message":"Delimitador \'(\' sin cerrar"}]}', "Falta `)` de cierre antes de `;`."),
        ("Analiza `config/alerts.json`.", {"ruta": "config/alerts.json"}, '{"source":"config/alerts.json","issues":[]}', "`config/alerts.json` es JSON válido."),
        ("Analiza el snippet `if True print(1)`.", {"codigo": "if True print(1)"}, '{"source":"snippet","issues":[{"line":1,"severity":"error","message":"SyntaxError"}]}', "Falta `:` después de `if True`."),
    ]
    for prompt, args, out, reply in syntax_cases:
        data.append(conv(u(prompt), a("", [tc("analizar_sintaxis", args)]), t("analizar_sintaxis", out), a(reply)))

    # ejecutar_python (6)
    data.extend([
        conv(
            u("Ejecuta el script de pruebas test_local.py."),
            a("", [tc("ejecutar_python", {"ruta_script": "test_local.py"})]),
            t("ejecutar_python", "Ejecución bloqueada: configura JASPER_ALLOW_PYTHON_EXECUTION=true en .env para habilitarla explícitamente."),
            a("Ejecución desactivada por configuración. Habilita `JASPER_ALLOW_PYTHON_EXECUTION=true` si deseas autorizar scripts locales."),
        ),
        conv(
            u("Corre scripts/monitor.py en sandbox."),
            a("", [tc("ejecutar_python", {"ruta_script": "scripts/monitor.py"})]),
            t("ejecutar_python", "Script: scripts/monitor.py | Modo: docker-sandbox | Exit code: 0\nSTDOUT:\n{\"nominal\": true, \"alerts\": []}\nSTDERR:\n(sin errores)"),
            a("`scripts/monitor.py` ejecutado en `docker-sandbox` (exit code `0`): `nominal: true`, sin alertas."),
        ),
        conv(
            u("Ejecuta temp/quick_bench.py."),
            a("", [tc("ejecutar_python", {"ruta_script": "temp/quick_bench.py"})]),
            t("ejecutar_python", "Script: temp/quick_bench.py | Modo: docker-sandbox | Exit code: 0\nSTDOUT:\nElapsed: 1.42 ms\nSTDERR:\n(sin errores)"),
            a("Benchmark completado en `1.42 ms` (exit code `0`)."),
        ),
        conv(
            u("Ejecuta scripts/lento.py."),
            a("", [tc("ejecutar_python", {"ruta_script": "scripts/lento.py"})]),
            t("ejecutar_python", "Ejecución abortada: 'scripts/lento.py' excedió el límite de 20 segundos."),
            a("Abortado por timeout de `20s`. Optimiza el bucle o reduce el tamaño de entrada."),
        ),
        conv(
            u("Prueba scripts/check.py."),
            a("", [tc("ejecutar_python", {"ruta_script": "scripts/check.py"})]),
            t("ejecutar_python", "Script: scripts/check.py | Modo: local | Exit code: 1\nSTDOUT:\n(vacío)\nSTDERR:\nModuleNotFoundError: No module named 'foo'"),
            a("Fallo con `ModuleNotFoundError: 'foo'`. Instala la dependencia en el `.venv` o verifica el import."),
        ),
        conv(
            u("Ejecuta temp/calibration_draft.py."),
            a("", [tc("ejecutar_python", {"ruta_script": "temp/calibration_draft.py"})]),
            t("ejecutar_python", "Ejecución bloqueada: configura JASPER_ALLOW_PYTHON_EXECUTION=true en .env para habilitarla explícitamente."),
            a("Ejecución Python deshabilitada por defecto. Define `JASPER_ALLOW_PYTHON_EXECUTION=true` si lo autorizas."),
        ),
    ])

    # gestionar_git (8)
    git_cases = [
        ("Muéstrame el estado de git.", {"accion": "status"}, "## main...origin/main\n M scripts/monitor.py", "Rama `main` al día; modificado `scripts/monitor.py`."),
        ("Revisa los últimos commits.", {"accion": "log"}, "98d533a feat: runtime context and RAG\nce4472c feat: single-model engine", "Últimos commits:\n- `98d533a` runtime context and RAG\n- `ce4472c` single-model engine"),
        ("Muéstrame el git diff resumido.", {"accion": "diff", "argumento": "stat"}, " scripts/monitor.py | 4 ++--", "`scripts/monitor.py`: 2 inserciones, 2 eliminaciones."),
        ("Haz commit con mensaje 'fix: threshold'.", {"accion": "commit", "argumento": "fix: threshold"}, "estado=bloqueado_por_protocolo_de_seguridad | accion=Ejecutar git commit", "`git commit` retenido por protocolo hasta confirmación explícita."),
        ("Lista las ramas locales de git.", {"accion": "branch"}, "* main 98d533a [origin/main]", "Única rama activa: `main` (`98d533a`)."),
        ("Muéstrame el diff completo.", {"accion": "diff"}, "- cpu_warn_pct: float = 80.0\n+ cpu_warn_pct: float = 85.0", "Cambio único: `cpu_warn_pct` pasó de `80.0` a `85.0`."),
        ("Agrega scripts/monitor.py al stage de git.", {"accion": "add", "argumento": "scripts/monitor.py"}, "CMD: git add scripts/monitor.py | Exit code: 0", "`scripts/monitor.py` preparado en staging."),
        ("Revisa si hay cambios sin trackear en git.", {"accion": "status"}, "## main...origin/main\n?? docs/checklist.md", "Archivo sin seguimiento: `docs/checklist.md`."),
    ]
    for prompt, args, out, reply in git_cases:
        data.append(conv(u(prompt), a("", [tc("gestionar_git", args)]), t("gestionar_git", out), a(reply)))

    # ejecutar_comando (10)
    cmd_cases = [
        ("Ejecuta pytest en el proyecto.", {"comando": "pytest -q"}, "CMD: pytest -q | Exit code: 0\nSTDOUT:\n41 passed in 2.40s", "Suite aprobada: 41 tests en `2.40s`."),
        ("Ejecuta llama-server --version para ver qué modelos existen.", {"comando": "llama-server --version"}, "CMD: llama-server --version | Exit code: 0\nSTDOUT:\njasper-qwen3-vl  5.2 GB\nnomic-embed-text  274 MB", "Modelos instalados: `jasper-qwen3-vl` (`5.2 GB`) y `nomic-embed-text` (`274 MB`)."),
        ("Revisa quién es el usuario actual.", {"comando": "whoami"}, "CMD: whoami | Exit code: 0\nSTDOUT:\narturo", "Usuario activo: `arturo`."),
        ("Verifica la versión de Python instalada.", {"comando": "python --version"}, "CMD: python --version | Exit code: 0\nSTDOUT:\nPython 3.12.16", "Python `3.12.16`."),
        ("Consulta la versión de git.", {"comando": "git --version"}, "CMD: git --version | Exit code: 0\nSTDOUT:\ngit version 2.43.0", "Git `2.43.0`."),
        ("Verifica la versión de Node.js.", {"comando": "node --version"}, "CMD: node --version | Exit code: 0\nSTDOUT:\nv22.14.0", "Node.js `v22.14.0`."),
        ("Ejecuta unittest sobre jasper_local/tests.", {"comando": "python -m unittest discover -s tests -q"}, "CMD: python -m unittest discover -s tests -q | Exit code: 0\nSTDOUT:\nRan 41 tests in 2.7s\nOK", "41 pruebas unitarias en verde (`2.7s`)."),
        ("Ejecuta ls en la raíz.", {"comando": "ls"}, "CMD: ls | Exit code: 0\nSTDOUT:\nconfig logs scripts src temp README.md", "Entradas: `config`, `logs`, `scripts`, `src`, `temp`, `README.md`."),
        ("Revisa la versión de npm.", {"comando": "npm --version"}, "CMD: npm --version | Exit code: 0\nSTDOUT:\n10.9.2", "npm `10.9.2`."),
        ("Ejecuta git status -sb mediante ejecutar_comando.", {"comando": "git status -sb"}, "CMD: git status -sb | Exit code: 0\nSTDOUT:\n## main...origin/main", "Árbol limpio en `main`."),
    ]
    for prompt, args, out, reply in cmd_cases:
        data.append(conv(u(prompt), a("", [tc("ejecutar_comando", args)]), t("ejecutar_comando", out), a(reply)))

    # ------------------------------------------------------------------
    # 3. Cadenas autónomas multi-paso y auto-corrección (~45 ejemplos)
    # ------------------------------------------------------------------
    # 3a. Error de archivo no encontrado -> recuperación con listar -> leer (8)
    for idx, (wrong, folder, real) in enumerate([
        ("monitor.py", "scripts", "scripts/monitor.py"),
        ("pipeline.cpp", "src", "src/pipeline.cpp"),
        ("system.yaml", "config", "config/system.yaml"),
        ("build.log", "logs", "logs/build.log"),
        ("quick_bench.py", "temp", "temp/quick_bench.py"),
        ("calibration_draft.py", "temp", "temp/calibration_draft.py"),
        ("cache_dump.tmp", "temp", "temp/cache_dump.tmp"),
        ("readme.txt", "", "README.md"),
    ], start=1):
        data.append(
            conv(
                u(f"Lee el archivo {wrong} del workspace (caso #{idx})."),
                a("", [tc("gestionar_archivo", {"accion": "leer", "ruta": wrong})]),
                t("gestionar_archivo", f"Archivo no encontrado en workspace/: '{wrong}'.\n[Sugerencia interna de recuperación]: Usa gestionar_archivo(accion='listar', ruta='') o consultar_proyecto para ubicar la ruta real antes de reintentar."),
                a("", [tc("gestionar_archivo", {"accion": "listar", "ruta": folder})]),
                t("gestionar_archivo", f"{real} (320 B)"),
                a("", [tc("gestionar_archivo", {"accion": "leer", "ruta": real})]),
                t("gestionar_archivo", f"  1 | # Contenido real de {real}"),
                a(f"La ruta exacta era `{real}`. Leído correctamente sin más errores."),
            )
        )

    # 3b. Auto-corrección ejecutar_python -> leer -> parchear -> re-ejecutar (8)
    py_fix_cases = [
        ("parser.py", "KeyError: 'valor'", "print(datos['valor'])", "print(datos.get('value'))", "42"),
        ("calc.py", "ZeroDivisionError: division by zero", "return a / b", "return a / b if b else 0.0", "0.0"),
        ("stats.py", "NameError: name 'tot' is not defined", "print(tot)", "print(total)", "100"),
        ("fmt.py", "TypeError: can only concatenate str (not 'int') to str", "return 'v=' + num", "return f'v={num}'", "v=7"),
        ("cfg.py", "AttributeError: 'dict' object has no attribute 'host'", "print(cfg.host)", "print(cfg['host'])", "127.0.0.1"),
        ("idx.py", "IndexError: list index out of range", "print(items[3])", "print(items[-1])", "ok"),
        ("json_ok.py", "json.decoder.JSONDecodeError", "json.loads('{\"a\":1,}')", "json.loads('{\"a\":1}')", "{'a': 1}"),
        ("sum_fix.py", "TypeError: unsupported operand type(s) for +: 'int' and 'str'", "print(sum(['1', '2']))", "print(sum([1, 2]))", "3"),
    ]
    for fname, err, bad, good, ok_out in py_fix_cases:
        data.append(
            conv(
                u(f"Ejecuta {fname} y si falla corrígelo automáticamente."),
                a("", [tc("ejecutar_python", {"ruta_script": fname})]),
                t("ejecutar_python", f"Script: {fname} | Exit code: 1\nSTDOUT:\n(vacío)\nSTDERR:\n{err}\n[Sugerencia interna de recuperación]: Diagnostica la causa raíz en STDERR, corrige el archivo o comando si procede y verifica nuevamente."),
                a("", [tc("gestionar_archivo", {"accion": "leer", "ruta": fname})]),
                t("gestionar_archivo", f"  1 | {bad}"),
                a("", [tc("parchear_archivo", {"ruta": fname, "buscar": bad, "reemplazar": good})]),
                t("parchear_archivo", f"Parche aplicado en workspace/{fname} (1 línea, 40 bytes)."),
                a("", [tc("ejecutar_python", {"ruta_script": fname})]),
                t("ejecutar_python", f"Script: {fname} | Exit code: 0\nSTDOUT:\n{ok_out}\nSTDERR:\n(sin errores)"),
                a(f"Causa raíz en `{fname}`: `{err}`. Parcheado (`{good}`) y verificado con salida `{ok_out}`."),
            )
        )

    # 3c. Parche fallido por ambigüedad -> leer contexto -> reintentar (5)
    for fname, needle, uniq, repl in [
        ("scripts/monitor.py", "alerts", "    if cpu_pct >= limits.cpu_warn_pct:\n        alerts.append", "    if cpu_pct > limits.cpu_warn_pct:\n        alerts.append"),
        ("src/pipeline.cpp", "return", "    if (buffer_.empty()) {\n      return 0.0;\n    }", "    if (buffer_.empty()) {\n      return -1.0;\n    }"),
        ("config/system.yaml", "85", "  memory_warning_percent: 85", "  memory_warning_percent: 88"),
        ("temp/calibration_draft.py", "drift", "def calibrate_offset(raw: float, drift: float = 0.015)", "def calibrate_offset(raw: float, drift: float = 0.02)"),
        ("scripts/utils.py", "timeout", "def fetch(timeout: int = 5):", "def fetch(timeout: int = 10):"),
    ]:
        data.append(
            conv(
                u(f"Ajusta '{needle}' en {fname}."),
                a("", [tc("parchear_archivo", {"ruta": fname, "buscar": needle, "reemplazar": "updated"})]),
                t("parchear_archivo", f"El fragmento aparece 2 veces en '{fname}'. Proporciona más contexto para que sea único.\n[Sugerencia interna de recuperación]: Lee el archivo con gestionar_archivo(accion='leer', ruta=...) y reintenta parchear_archivo con un bloque exacto y único."),
                a("", [tc("gestionar_archivo", {"accion": "leer", "ruta": fname})]),
                t("gestionar_archivo", f"  1 | {uniq}"),
                a("", [tc("parchear_archivo", {"ruta": fname, "buscar": uniq, "reemplazar": repl})]),
                t("parchear_archivo", f"estado=bloqueado_por_protocolo_de_seguridad | requiere_confirmacion_explicita=true | accion=Aplicar parche en '{fname}'"),
                a(f"Bloque único localizado en `{fname}` tras lectura completa. Parche preparado y bloqueado por protocolo hasta tu confirmación."),
            )
        )

    # 3d. Diagnóstico integral multi-herramienta (12)
    data.extend([
        conv(
            u("Inspecciona logs/build.log y src/pipeline.cpp para ver por qué no compila."),
            a("", [tc("gestionar_archivo", {"accion": "leer", "ruta": "logs/build.log"}), tc("analizar_sintaxis", {"ruta": "src/pipeline.cpp"})]),
            t("gestionar_archivo", "src/pipeline.cpp:37:1: error: expected ';' after class definition"),
            t("analizar_sintaxis", '{"source":"src/pipeline.cpp","issues":[{"line":36,"severity":"error","message":"Falta punto y coma"}]}'),
            a("Causa raíz: falta `;` tras el cierre de `IngestionPipeline` en `src/pipeline.cpp:36`. Aplica `};` y recompila con `g++ -std=c++20`."),
        ),
        conv(
            u("El agente está lento y no sé si es RAM o red. Investiga ambos."),
            a("", [tc("estado_sistema"), tc("diagnostico_red")]),
            t("estado_sistema", "Hora: 15:00:00 | CPU: 18.0% (16 hilos) | RAM: 91.2% (21.89/24.00 GB) | Disco: 60.0% (180 GB libres) | Top RAM: chrome.exe (8200 MB), llama-server.exe (5900 MB)"),
            t("diagnostico_red", '{"hostname":"jasper-pc","llm_server":{"reachable":true,"latency_ms":1.9},"listening_ports":[{"port":8080,"ip":"127.0.0.1"}]}'),
            a("Red descartada: llama-server responde en `1.9 ms`. El cuello de botella es RAM (`91.2%`, solo `2.11 GB` libres) por `chrome.exe` (`8.2 GB`)."),
        ),
        conv(
            u("Mi equipo está saturado, dime estado y qué procesos matar primero (no mates nada aún)."),
            a("", [tc("estado_sistema")]),
            t("estado_sistema", "Hora: 19:00:00 | CPU: 89.0% (16 hilos) | RAM: 88.5% (21.24/24.00 GB) | Disco: 55.0%"),
            a("", [tc("inspeccionar_procesos", {"limite": 6})]),
            t("inspeccionar_procesos", '{"procesos":[{"pid":5100,"name":"chrome.exe","memoryMb":7900,"cpuPercent":19.0},{"pid":2200,"name":"llama-server.exe","memoryMb":5400,"cpuPercent":61.0}]}'),
            a("Presión alta en CPU (`89.0%`) y RAM (`88.5%`). Candidato seguro a reducir: `chrome.exe` (`7.9 GB`). No se terminó ningún proceso."),
        ),
        conv(
            u("llama-server no contesta. Diagnostica red, procesos y modelos."),
            a("", [tc("diagnostico_red")]),
            t("diagnostico_red", '{"llm_server":{"reachable":false,"error":"Connection refused"},"listening_ports":[]}'),
            a("", [tc("inspeccionar_procesos", {"limite": 5})]),
            t("inspeccionar_procesos", '{"procesos":[{"pid":2094,"name":"Code.exe","memoryMb":1800,"cpuPercent":3.1}]}'),
            a("", [tc("ejecutar_comando", {"comando": "llama-server --version"})]),
            t("ejecutar_comando", "CMD: llama-server --version | Exit code: 1\nSTDERR: could not connect to llama-server app"),
            a("llama-server no está en ejecución (`Connection refused` en `8080` y ausente en procesos). Inicia el servicio de llama-server antes de reintentar."),
        ),
        conv(
            u("Prepara el release: revisa git status, diff, corre tests y propón commit."),
            a("", [tc("gestionar_git", {"accion": "status"})]),
            t("gestionar_git", "## main...origin/main\n M scripts/monitor.py"),
            a("", [tc("gestionar_git", {"accion": "diff", "argumento": "stat"})]),
            t("gestionar_git", " scripts/monitor.py | 2 +-"),
            a("", [tc("ejecutar_comando", {"comando": "pytest -q"})]),
            t("ejecutar_comando", "CMD: pytest -q | Exit code: 0\nSTDOUT:\n41 passed in 2.3s"),
            a("", [tc("gestionar_git", {"accion": "commit", "argumento": "chore: adjust threshold"})]),
            t("gestionar_git", "estado=bloqueado_por_protocolo_de_seguridad | accion=Ejecutar git commit"),
            a("Tests verdes (`41 passed`). `git commit` preparado y detenido por protocolo hasta confirmación explícita."),
        ),
        conv(
            u("Localiza dónde están los umbrales del proyecto, lée el archivo y valida su sintaxis."),
            a("", [tc("consultar_proyecto", {"consulta": "Thresholds cpu_warn_pct"})]),
            t("consultar_proyecto", '{"total":1,"coincidencias":[{"path":"scripts/monitor.py","start_line":5,"end_line":20}]}'),
            a("", [tc("gestionar_archivo", {"accion": "leer", "ruta": "scripts/monitor.py"})]),
            t("gestionar_archivo", "  1 | from dataclasses import dataclass\n  2 | class Thresholds:\n  3 |   cpu_warn_pct = 80.0"),
            a("", [tc("analizar_sintaxis", {"ruta": "scripts/monitor.py"})]),
            t("analizar_sintaxis", '{"source":"scripts/monitor.py","issues":[]}'),
            a("Ubicados en `scripts/monitor.py` (`cpu_warn_pct=80.0`). Archivo válido sin errores sintácticos."),
        ),
        conv(
            u("Revisa en memoria mi puerto FastAPI y comprueba si está escuchando."),
            a("", [tc("buscar_memoria", {"consulta": "puerto FastAPI"})]),
            t("buscar_memoria", '{"resultados":[{"key":"fastapi_port","content":"Puerto local preferido: 8765"}]}'),
            a("", [tc("diagnostico_red")]),
            t("diagnostico_red", '{"llm_server":{"reachable":true,"latency_ms":1.5},"listening_ports":[{"port":8765,"ip":"127.0.0.1"},{"port":8080,"ip":"127.0.0.1"}]}'),
            a("Según memoria, el puerto esperado es `8765`; confirmado en escucha sobre `127.0.0.1`."),
        ),
        conv(
            u("Busca en el proyecto el archivo de error de build y programa un recordatorio en 30 minutos para corregirlo."),
            a("", [tc("consultar_proyecto", {"consulta": "expected ';' after class definition"})]),
            t("consultar_proyecto", '{"total":1,"coincidencias":[{"path":"logs/build.log","start_line":1,"end_line":8}]}'),
            a("", [tc("gestionar_recordatorio", {"accion": "crear", "titulo": "Corregir punto y coma en pipeline.cpp", "en_minutos": 30})]),
            t("gestionar_recordatorio", '{"creado":true,"recordatorio":{"id":"rem-201","title":"Corregir punto y coma en pipeline.cpp","status":"pending"}}'),
            a("Error localizado en `logs/build.log` (referencia a `src/pipeline.cpp`). Recordatorio `rem-201` programado en `30` minutos."),
        ),
        conv(
            u("Crea un script en workspace/bench_sum.py, valida su sintaxis y ejecútalo."),
            a("", [tc("gestionar_archivo", {"accion": "escribir", "ruta": "bench_sum.py", "contenido": "print(sum(range(100000)))\n"})]),
            t("gestionar_archivo", "Archivo creado en workspace/bench_sum.py (1 línea, 27 bytes)."),
            a("", [tc("analizar_sintaxis", {"ruta": "bench_sum.py"})]),
            t("analizar_sintaxis", '{"source":"bench_sum.py","issues":[]}'),
            a("", [tc("ejecutar_python", {"ruta_script": "bench_sum.py"})]),
            t("ejecutar_python", "Script: bench_sum.py | Modo: docker-sandbox | Exit code: 0\nSTDOUT:\n4999950000"),
            a("`bench_sum.py` creado, validado y ejecutado en sandbox: salida `4999950000`."),
        ),
        conv(
            u("Revisa la pantalla y pulsa Ctrl+S si hay cambios sin guardar en el editor."),
            a("", [tc("capturar_pantalla", {"monitor": 1})]),
            t("capturar_pantalla", "Captura almacenada (1920x1080 -> 1280x720, coord_space=0..1000). Analiza la imagen adjunta."),
            u("Analiza la captura adjunta ignorando elementos decorativos y responde con [Observación] -> [Diagnóstico] -> [Acción recomendada]."),
            a("[Observación]\nLa pestaña `monitor.py` en VS Code muestra el indicador circular de archivo sin guardar.\n\n[Diagnóstico]\nCambios pendientes en memoria antes de ejecutar pruebas.\n\n[Acción recomendada]\nEnviar `ctrl+s` para persistir en disco.", [tc("accion_gui", {"accion": "atajo", "texto": "ctrl+s"})]),
            t("accion_gui", "Atajo ctrl+s ejecutado."),
            a("Atajo `ctrl+s` enviado. Archivo guardado."),
        ),
        conv(
            u("Comprueba la ventana activa, lee el portapapeles y guárdalo en memoria como nota temporal."),
            a("", [tc("ventana_activa"), tc("portapapeles", {"accion": "leer"})]),
            t("ventana_activa", '{"title":"VS Code - jasper"}'),
            t("portapapeles", "Revisar cuantización Q4_K_M vs Q6_K"),
            a("", [tc("guardar_memoria", {"categoria": "nota", "clave": "ultimo_portapapeles", "contenido": "Revisar cuantización Q4_K_M vs Q6_K"})]),
            t("guardar_memoria", '{"guardado":true,"key":"ultimo_portapapeles"}'),
            a("Contexto (`VS Code - jasper`) y texto del portapapeles guardados en `nota:ultimo_portapapeles`."),
        ),
        conv(
            u("Verifica estado del sistema, consulta mis recordatorios y lista workspace/."),
            a("", [tc("estado_sistema"), tc("gestionar_recordatorio", {"accion": "listar"}), tc("gestionar_archivo", {"accion": "listar", "ruta": ""})]),
            t("estado_sistema", "Hora: 08:00:00 | CPU: 6.0% | RAM: 42.0% (10.08/24.00 GB) | Disco: 50.0%"),
            t("gestionar_recordatorio", '{"recordatorios":[{"id":"rem-10","title":"Revisar Colab","status":"pending"}]}'),
            t("gestionar_archivo", "config/\nlogs/\nscripts/\nsrc/\ntemp/\nREADME.md"),
            a("Briefing matutino:\n- Hardware nominal (CPU `6.0%`, RAM `42.0%`, disco `50.0%`).\n- Recordatorio pendiente: `rem-10` (Revisar Colab).\n- Workspace: `config/`, `logs/`, `scripts/`, `src/`, `temp/`, `README.md`."),
        ),
    ])

    # 3e. Cadenas adicionales de RAG + parcheo / red + git (12)
    extra_chains = [
        ("Busca dónde está `IngestionPipeline`, revísalo con analizar_sintaxis y prepara el parche de `;`.", "IngestionPipeline", "src/pipeline.cpp"),
        ("Encuentra `polling_interval_ms` con RAG y lee su archivo.", "polling_interval_ms", "config/system.yaml"),
        ("Ubica `evaluate_snapshot` y verifica sintaxis de su archivo.", "evaluate_snapshot", "scripts/monitor.py"),
        ("Localiza `calibrate_offset` y corre sintaxis sobre ese módulo.", "calibrate_offset", "temp/calibration_draft.py"),
        ("Busca `protect_source_extensions` en el proyecto y confirma qué dice.", "protect_source_extensions", "config/system.yaml"),
        ("Consulta el proyecto sobre `TelemetryFrame` y lee src/pipeline.cpp.", "TelemetryFrame", "src/pipeline.cpp"),
        ("Encuentra el archivo de log de compilación con RAG y muéstralo.", "Exit code: 1", "logs/build.log"),
        ("Busca `jasper-local-node` en el workspace y abre su config.", "jasper-local-node", "config/system.yaml"),
        ("Ubica `ram_warn_pct` y analiza la sintaxis de monitor.py.", "ram_warn_pct", "scripts/monitor.py"),
        ("Encuentra `quick_bench` en el proyecto y léelo.", "Elapsed", "temp/quick_bench.py"),
        ("Consulta dónde se documenta `temp/` y revisa README.md.", "temp/", "README.md"),
        ("Busca `memory_warning_percent` y muestra su definición.", "memory_warning_percent", "config/system.yaml"),
    ]
    for prompt, q, target in extra_chains:
        data.append(
            conv(
                u(prompt),
                a("", [tc("consultar_proyecto", {"consulta": q})]),
                t("consultar_proyecto", json.dumps({"total": 1, "coincidencias": [{"path": target, "start_line": 1, "end_line": 20}]}, ensure_ascii=False)),
                a("", [tc("gestionar_archivo", {"accion": "leer", "ruta": target})]),
                t("gestionar_archivo", f"  1 | # Contenido verificado de {target}"),
                a(f"Localizado y leído en `{target}`."),
            )
        )

    # ------------------------------------------------------------------
    # 4. Memoria semántica y recordatorios (`en_minutos` + ISO UTC) (~46)
    # ------------------------------------------------------------------
    save_mem_cases = [
        ("Recuerda que mi proyecto principal se llama Jasper y corre con 24 GB de RAM.", "proyecto", "jasper_hardware", "Proyecto Jasper en equipo local con 24 GB de RAM."),
        ("Guarda que prefiero respuestas concisas con bloques de código.", "preferencia", "formato_respuestas", "Respuestas concisas con bloques de código y sin relleno."),
        ("Anota que entreno QLoRA en Google Colab con GPU T4/L4.", "entorno", "entrenamiento", "Entrenamiento QLoRA en Google Colab con GPU T4/L4."),
        ("Recuerda que mi puerto local preferido para FastAPI es 8765.", "entorno", "fastapi_port", "Puerto local FastAPI: 8765."),
        ("Guarda que uso Qwen3-VL como único modelo local.", "arquitectura", "modelo_unico", "Modelo único local: jasper-qwen3-vl."),
        ("Anota que prefiero cuantización Q4_K_M para inferencia en CPU.", "preferencia", "cuantizacion", "Preferencia de cuantización: Q4_K_M."),
        ("Recuerda que mi entorno virtual en Windows está en .venv.", "entorno", "python_venv", "Entorno virtual Python en .venv."),
        ("Guarda que no quiero usar --force en npm.", "preferencia", "npm_policy", "Resolver peer dependencies en package.json sin --force."),
        ("Anota que mi idioma técnico preferido es español neutro.", "preferencia", "idioma", "Español neutro/técnico manteniendo términos de ingeniería."),
        ("Recuerda que mi backend unificado es FastAPI + WebSocket/SSE.", "arquitectura", "backend", "Backend unificado Python FastAPI + WebSocket/SSE."),
        ("Guarda que uso SQLite WAL + FTS5 como memoria persistente.", "arquitectura", "memoria_db", "SQLite WAL + FTS5 para memoria y RAG local."),
        ("Anota que los commits deben hacerse por bloque lógico.", "preferencia", "git_workflow", "Commit y push por bloque lógico verificado."),
        ("Recuerda que JASPER_TOOL_SELECTION está en modo smart.", "entorno", "tool_selection", "JASPER_TOOL_SELECTION=smart para reducir prefill."),
        ("Guarda que think_by_default debe mantenerse en false en CPU.", "preferencia", "think_default", "think_by_default=false en CPU; usar /profundo bajo demanda."),
        ("Anota que los modelos exportados van a Google Drive.", "entorno", "backup_modelos", "Exportaciones GGUF/LoRA respaldadas en Google Drive."),
        ("Recuerda que mi umbral crítico de RAM es 88%.", "hardware", "ram_umbral", "Umbral de advertencia RAM: 88%."),
    ]
    for prompt, cat, key, content in save_mem_cases:
        data.append(
            conv(
                u(prompt),
                a("", [tc("guardar_memoria", {"categoria": cat, "clave": key, "contenido": content})]),
                t("guardar_memoria", json.dumps({"guardado": True, "category": cat, "key": key, "con_embedding": True}, ensure_ascii=False)),
                a(f"Registrado en memoria persistente (`{cat}:{key}`)."),
            )
        )

    search_mem_cases = [
        ("¿Qué sabes de mi configuración de hardware?", {"consulta": "hardware RAM GPU"}, "24 GB de RAM local; entrenamiento QLoRA en Colab T4/L4."),
        ("Busca en memoria mis preferencias de comunicación.", {"consulta": "preferencias formato respuestas"}, "Respuestas concisas con bloques de código y sin relleno."),
        ("¿Cuál era el puerto del backend?", {"consulta": "puerto FastAPI backend"}, "FastAPI configurado en `8765`."),
        ("Lista todo lo que tienes en memoria.", {"consulta": "", "limite": 10}, "1 hecho registrado: proyecto Jasper en 24 GB de RAM."),
        ("¿Qué modelo único decidimos usar?", {"consulta": "modelo único"}, "`jasper-qwen3-vl` (modelo único)."),
        ("¿Qué cuantización prefiero?", {"consulta": "cuantizacion Q4_K_M"}, "Preferencia registrada: `Q4_K_M`."),
        ("¿Dónde tengo el entorno virtual Python?", {"consulta": "python_venv .venv"}, "Entorno virtual en `.venv`."),
        ("¿Cuál es mi flujo de trabajo con Git?", {"consulta": "git_workflow commit bloque"}, "Commit y push por bloque lógico verificado."),
        ("Busca si guardé algo sobre Google Drive.", {"consulta": "Google Drive backup"}, "Exportaciones GGUF/LoRA respaldadas en Google Drive."),
        ("¿Cuál es mi umbral de RAM?", {"consulta": "umbral RAM"}, "Umbral de advertencia RAM: `88%`."),
        ("¿Qué política acordamos para npm?", {"consulta": "npm peer dependencies"}, "Corregir peer dependencies en `package.json` sin `--force`."),
        ("Busca recuerdos sobre el modo think.", {"consulta": "think_default"}, "`think_by_default=false`; usar `/profundo` bajo demanda."),
    ]
    for prompt, args, found in search_mem_cases:
        data.append(
            conv(
                u(prompt),
                a("", [tc("buscar_memoria", args)]),
                t("buscar_memoria", json.dumps({"resultados": [{"content": found}]}, ensure_ascii=False)),
                a(f"Según memoria persistente: {found}"),
            )
        )

    # gestionar_recordatorio: 12 con en_minutos + 4 ISO explícitos + 6 listar/completar/eliminar
    relative_reminders = [
        ("Recuérdame revisar el build en 10 minutos.", "Revisar el build", 10),
        ("Avísame en 15 minutos que revise los logs.", "Revisar logs", 15),
        ("Pon un recordatorio en 20 minutos para reiniciar llama-server.", "Reiniciar llama-server", 20),
        ("Recuérdame hacer commit en media hora.", "Hacer commit", 30),
        ("Programa un aviso en 45 minutos: ejecutar evaluate_model.py.", "Ejecutar evaluate_model.py", 45),
        ("Recuérdame descargar el GGUF en una hora.", "Descargar GGUF", 60),
        ("Avísame en hora y media para revisar Colab.", "Revisar entrenamiento en Colab", 90),
        ("Crea un recordatorio en dos horas para validar el dataset.", "Validar dataset", 120),
        ("Pon alarma en 3 horas: respaldar SQLite.", "Respaldar SQLite", 180),
        ("Recuérdame limpiar temp en 4 horas.", "Limpiar carpeta temp", 240),
        ("Avísame en 6 horas para revisar métricas de GPU.", "Revisar métricas de GPU", 360),
        ("Recuérdame mañana a esta hora actualizar el índice RAG.", "Actualizar índice RAG", 1440),
    ]
    for idx, (prompt, title, mins) in enumerate(relative_reminders, start=1):
        out = json.dumps({"creado": True, "recordatorio": {"id": f"rem-r{idx}", "title": title, "status": "pending"}}, ensure_ascii=False)
        data.append(
            conv(
                u(prompt),
                a("", [tc("gestionar_recordatorio", {"accion": "crear", "titulo": title, "en_minutos": mins})]),
                t("gestionar_recordatorio", out),
                a(f"Recordatorio `rem-r{idx}` programado en `{mins}` minutos: **{title}**."),
            )
        )

    iso_reminders = [
        ("Crea un recordatorio para el 2027-01-10 a las 15:00 UTC: compilar dataset QLoRA.", "Compilar dataset QLoRA", "2027-01-10T15:00:00+00:00"),
        ("Agenda para 2027-02-01T09:30:00Z revisar alertas proactivas.", "Revisar alertas proactivas", "2027-02-01T09:30:00+00:00"),
        ("Programa el 2027-03-15 a las 18:00 UTC: auditar dependencias npm.", "Auditar dependencias npm", "2027-03-15T18:00:00+00:00"),
        ("Crea recordatorio el 2027-04-20T12:00:00+00:00: rotación de respaldos.", "Rotación de respaldos", "2027-04-20T12:00:00+00:00"),
    ]
    for idx, (prompt, title, iso) in enumerate(iso_reminders, start=1):
        out = json.dumps({"creado": True, "recordatorio": {"id": f"rem-iso{idx}", "title": title, "due_at": iso, "status": "pending"}}, ensure_ascii=False)
        data.append(
            conv(
                u(prompt),
                a("", [tc("gestionar_recordatorio", {"accion": "crear", "titulo": title, "fecha_iso": iso})]),
                t("gestionar_recordatorio", out),
                a(f"Recordatorio `rem-iso{idx}` creado para `{iso}`: **{title}**."),
            )
        )

    data.extend([
        conv(
            u("¿Qué recordatorios tengo pendientes?"),
            a("", [tc("gestionar_recordatorio", {"accion": "listar"})]),
            t("gestionar_recordatorio", '{"recordatorios":[{"id":"rem-r1","title":"Revisar el build","status":"pending"}]}'),
            a("Pendientes:\n- `rem-r1` — Revisar el build."),
        ),
        conv(
            u("Lista todos los recordatorios registrados."),
            a("", [tc("gestionar_recordatorio", {"accion": "listar"})]),
            t("gestionar_recordatorio", '{"recordatorios":[]}'),
            a("No hay recordatorios pendientes registrados."),
        ),
        conv(
            u("Marca rem-r1 como completado."),
            a("", [tc("gestionar_recordatorio", {"accion": "completar", "id": "rem-r1"})]),
            t("gestionar_recordatorio", '{"completado":true,"id":"rem-r1"}'),
            a("Recordatorio `rem-r1` completado."),
        ),
        conv(
            u("Completa el recordatorio rem-iso1."),
            a("", [tc("gestionar_recordatorio", {"accion": "completar", "id": "rem-iso1"})]),
            t("gestionar_recordatorio", '{"completado":true,"id":"rem-iso1"}'),
            a("Recordatorio `rem-iso1` marcado como completado."),
        ),
        conv(
            u("Elimina el recordatorio rem-r1."),
            a("", [tc("gestionar_recordatorio", {"accion": "eliminar", "id": "rem-r1"})]),
            t("gestionar_recordatorio", '{"eliminado":true,"id":"rem-r1"}'),
            a("Recordatorio `rem-r1` eliminado."),
        ),
        conv(
            u("Borra el recordatorio rem-iso2."),
            a("", [tc("gestionar_recordatorio", {"accion": "eliminar", "id": "rem-iso2"})]),
            t("gestionar_recordatorio", '{"eliminado":true,"id":"rem-iso2"}'),
            a("Recordatorio `rem-iso2` eliminado."),
        ),
    ])

    # ------------------------------------------------------------------
    # 5. Visión, GUI normalizada [0..1000], apps, ventana y portapapeles (~46)
    # ------------------------------------------------------------------
    vision_cases = [
        ("Mira mi pantalla y dime qué error tengo en la terminal.", 1, "PowerShell muestra `ModuleNotFoundError: No module named 'faster_whisper'`.", "Python global activo en vez de `.venv`.", "Activa `.venv` y reintenta."),
        ("Revisa el monitor 2.", 2, "Editor y documentación sin trazas de error visibles.", "Estado nominal sin anomalías visuales.", "Ninguna acción requerida."),
        ("Inspecciona la pantalla principal por errores de compilación.", 1, "Terminal muestra `error: expected ';' after class definition` en `pipeline.cpp:36`.", "Falta punto y coma tras la llave de cierre.", "Agrega `};` en línea 36 y recompila."),
        ("¿Qué fallo aparece en mi consola TypeScript?", 1, "Salida de `tsc`: `error TS2339: Property 'think' does not exist on type 'ChatRequest'`.", "Contrato de tipos desincronizado.", "Declara la propiedad opcional `think?: boolean`."),
        ("Mira mi pantalla, Docker falló al iniciar.", 1, "Consola muestra `docker: error during connect: daemon not running`.", "El servicio de Docker no está levantado.", "Inicia Docker Desktop o el daemon local."),
        ("Revisa si hay advertencias en la captura de FastAPI.", 1, "Log muestra `Address already in use` en `127.0.0.1:8765`.", "Otra instancia sigue ocupando el puerto `8765`.", "Verifica procesos con `inspeccionar_procesos` y cierra el duplicado."),
        ("Captura el monitor principal para revisar el HUD.", 1, "HUD web cargado correctamente sin errores de consola.", "Interfaz y conexión locales operativas.", "Sin acción necesaria."),
        ("Revisa la consola de pruebas en pantalla.", 1, "`AssertionError` en `test_tools.py:112`.", "Salida real no coincide con el valor esperado.", "Inspecciona el diff y ajusta el test o el handler."),
        ("Captura todos los monitores para diagnóstico visual.", 0, "Monitor 1 muestra editor; monitor 2 muestra consola con `TimeoutError`.", "Petición a llama-server superó el timeout configurado.", "Comprueba estado de llama-server con `diagnostico_red`."),
        ("Inspecciona el error de npm en mi monitor 1.", 1, "Error `ERESOLVE unable to resolve dependency tree` entre Vite y esbuild.", "Conflicto de peer dependencies.", "Alinea `esbuild` en `package.json` y reinstala sin `--force`."),
    ]
    for prompt, mon, obs, diag, act in vision_cases:
        data.append(
            conv(
                u(prompt),
                a("", [tc("capturar_pantalla", {"monitor": mon})]),
                t("capturar_pantalla", "Captura almacenada (1920x1080 -> 1280x720, coord_space=0..1000). Analiza la imagen adjunta."),
                u("Analiza la captura adjunta ignorando elementos decorativos y responde con [Observación] -> [Diagnóstico] -> [Acción recomendada]."),
                a(f"[Observación]\n{obs}\n\n[Diagnóstico]\n{diag}\n\n[Acción recomendada]\n{act}"),
            )
        )

    gui_cases = [
        ("Haz click en el centro exacto de la pantalla.", {"accion": "click", "x": 500, "y": 500, "normalizado": True}, "Click ejecutado en (960, 540) [1920x1080]."),
        ("Doble click en la esquina inferior derecha (900, 900).", {"accion": "doble_click", "x": 900, "y": 900, "normalizado": True}, "Doble click ejecutado en (1727, 971) [1920x1080]."),
        ("Mueve el cursor a (200, 300).", {"accion": "mover", "x": 200, "y": 300, "normalizado": True}, "Cursor movido a (384, 324) [1920x1080]."),
        ("Pulsa Enter.", {"accion": "tecla", "texto": "enter"}, "Tecla 'enter' presionada."),
        ("Pulsa Escape.", {"accion": "tecla", "texto": "esc"}, "Tecla 'esc' presionada."),
        ("Escribe 'hola mundo español' en la ventana activa.", {"accion": "escribir", "texto": "hola mundo español"}, "Texto escrito (18 caracteres)."),
        ("Escribe 'configuración técnica' con tildes.", {"accion": "escribir", "texto": "configuración técnica"}, "Texto escrito (21 caracteres)."),
        ("Presiona Ctrl+S.", {"accion": "atajo", "texto": "ctrl+s"}, "Atajo ctrl+s ejecutado."),
        ("Ejecuta el atajo Ctrl+Shift+P.", {"accion": "atajo", "texto": "ctrl+shift+p"}, "Atajo ctrl+shift+p ejecutado."),
        ("Haz click en el botón superior izquierdo (100, 80).", {"accion": "click", "x": 100, "y": 80, "normalizado": True}, "Click ejecutado en (192, 86) [1920x1080]."),
    ]
    for prompt, args, out in gui_cases:
        data.append(conv(u(prompt), a("", [tc("accion_gui", args)]), t("accion_gui", out), a(out)))

    app_open_cases = [
        ("Abre VS Code.", "vscode", "Proceso 'vscode' inicializado correctamente.", "VS Code iniciado."),
        ("Abre la calculadora.", "calculadora", "Proceso 'calculadora' inicializado correctamente.", "Calculadora abierta."),
        ("Abre la terminal.", "terminal", "Proceso 'terminal' inicializado correctamente.", "Terminal lista."),
        ("Abre Chrome.", "chrome", "Proceso 'chrome' inicializado correctamente.", "Chrome iniciado."),
        ("Abre el bloc de notas.", "notepad", "Proceso 'notepad' inicializado correctamente.", "Bloc de notas abierto."),
        ("Abre el navegador.", "navegador", "Proceso 'navegador' inicializado correctamente.", "Navegador abierto."),
        ("Abre el editor code.", "code", "Proceso 'code' inicializado correctamente.", "Editor `code` iniciado."),
        ("Abre 'hacktool.exe'.", "hacktool.exe", "Aplicación 'hacktool.exe' no autorizada.", "Aplicación no autorizada por lista blanca."),
    ]
    for prompt, name, out, reply in app_open_cases:
        data.append(conv(u(prompt), a("", [tc("abrir_programa", {"nombre": name})]), t("abrir_programa", out), a(reply)))

    app_close_cases = [
        ("Cierra notepad.exe.", "notepad.exe", "estado=bloqueado_por_protocolo_de_seguridad | accion=Terminar proceso 'notepad.exe'", "Cierre de `notepad.exe` retenido por protocolo hasta confirmación."),
        ("Cierra chrome.exe.", "chrome.exe", "estado=bloqueado_por_protocolo_de_seguridad | accion=Terminar proceso 'chrome.exe'", "Cierre de `chrome.exe` bloqueado hasta confirmación explícita."),
        ("Termina Code.exe.", "Code.exe", "estado=bloqueado_por_protocolo_de_seguridad | accion=Terminar proceso 'Code.exe'", "Terminación de `Code.exe` sujeta a confirmación."),
        ("Cierra calc.exe.", "calc.exe", "estado=bloqueado_por_protocolo_de_seguridad | accion=Terminar proceso 'calc.exe'", "Cierre de `calc.exe` retenido por confirmación."),
    ]
    for prompt, proc_name, out, reply in app_close_cases:
        data.append(conv(u(prompt), a("", [tc("cerrar_programa", {"nombre_proceso": proc_name})]), t("cerrar_programa", out), a(reply)))

    data.extend([
        conv(u("¿Qué ventana tengo abierta ahora mismo?"), a("", [tc("ventana_activa")]), t("ventana_activa", '{"title":"main.py - jasper - Visual Studio Code","left":0,"top":0,"width":1920,"height":1040}'), a("Ventana activa: `main.py - jasper - Visual Studio Code` (`1920x1040`).")),
        conv(u("Indica el título de la ventana en primer plano."), a("", [tc("ventana_activa")]), t("ventana_activa", '{"title":"Terminal - PowerShell","left":100,"top":100,"width":1200,"height":700}'), a("En primer plano: `Terminal - PowerShell` (`1200x700`).")),
        conv(u("Verifica qué app tiene el foco."), a("", [tc("ventana_activa")]), t("ventana_activa", '{"title":"Google Chrome","left":0,"top":0,"width":1920,"height":1080}'), a("Ventana con foco: `Google Chrome` (`1920x1080`).")),
        conv(u("Dime la posición de la ventana actual."), a("", [tc("ventana_activa")]), t("ventana_activa", '{"title":"VS Code","left":0,"top":0,"width":1280,"height":720}'), a("`VS Code` en `(0, 0)`, tamaño `1280x720`.")),
        conv(u("Copia 'python setup_runtime.py --backend cpu' al portapapeles."), a("", [tc("portapapeles", {"accion": "escribir", "texto": "python setup_runtime.py --backend cpu"})]), t("portapapeles", "Texto copiado al portapapeles (23 caracteres)."), a("Texto copiado al portapapeles.")),
        conv(u("Copia 'pytest -q' al portapapeles."), a("", [tc("portapapeles", {"accion": "escribir", "texto": "pytest -q"})]), t("portapapeles", "Texto copiado al portapapeles (9 caracteres)."), a("`pytest -q` copiado al portapapeles.")),
        conv(u("Lee el contenido actual del portapapeles."), a("", [tc("portapapeles", {"accion": "leer"})]), t("portapapeles", "python3 -m compileall -q jasper_local"), a("Portapapeles: `python3 -m compileall -q jasper_local`.")),
        conv(u("¿Hay algo en mi portapapeles?"), a("", [tc("portapapeles", {"accion": "leer"})]), t("portapapeles", "(portapapeles vacío)"), a("El portapapeles está vacío.")),
    ])

    # ------------------------------------------------------------------
    # 6. Modo voz quirúrgico (~42 ejemplos)
    # ------------------------------------------------------------------
    voice_cases: list[tuple[str, tuple[str, dict[str, Any]] | None, str | None, str]] = [
        ("¿Estás ahí?", None, None, "En línea. Sistemas operativos. Indica la tarea."),
        ("Buenos días Jasper.", None, None, "Sistemas en línea, Arturo. ¿Cuál es la prioridad?"),
        ("Dame estado rápido.", ("estado_sistema", {}), "CPU: 9.0% | RAM: 51.2% (12.29/24.00 GB) | Disco: 54.0%", "CPU al 9 por ciento y RAM al 51 por ciento. Todo nominal."),
        ("¿Cuánta memoria queda?", ("estado_sistema", {}), "CPU: 10.1% | RAM: 66.7% (16.00/24.00 GB) | Disco: 50.0%", "Quedan 8 gigabytes libres de 24."),
        ("¿Cómo va el disco?", ("estado_sistema", {}), "CPU: 5.0% | RAM: 45.0% | Disco: 62.0% (170 GB libres)", "Disco al 62 por ciento, 170 gigabytes libres."),
        ("¿Está vivo llama-server?", ("diagnostico_red", {}), '{"llm_server":{"reachable":true,"latency_ms":2.0}}', "Sí. llama-server responde en localhost con dos milisegundos de latencia."),
        ("¿Qué puertos están escuchando?", ("diagnostico_red", {}), '{"listening_ports":[{"port":8765},{"port":8080}]}', "Escuchan el 8765 y el 11434."),
        ("¿Hay internet DNS?", ("diagnostico_red", {"host_dns": "github.com"}), '{"dns_check":{"host":"github.com","resolved":true}}', "Sí, DNS resuelve github punto com sin problemas."),
        ("Abre VS Code.", ("abrir_programa", {"nombre": "vscode"}), "Proceso 'vscode' inicializado correctamente.", "VS Code en ejecución."),
        ("Abre la calculadora.", ("abrir_programa", {"nombre": "calculadora"}), "Proceso 'calculadora' inicializado correctamente.", "Calculadora abierta."),
        ("Abre la terminal.", ("abrir_programa", {"nombre": "terminal"}), "Proceso 'terminal' inicializado correctamente.", "Terminal lista."),
        ("Abre Chrome.", ("abrir_programa", {"nombre": "chrome"}), "Proceso 'chrome' inicializado correctamente.", "Chrome abierto."),
        ("Guarda el archivo activo.", ("accion_gui", {"accion": "atajo", "texto": "ctrl+s"}), "Atajo ctrl+s ejecutado.", "Archivo guardado."),
        ("Copia la selección.", ("accion_gui", {"accion": "atajo", "texto": "ctrl+c"}), "Atajo ctrl+c ejecutado.", "Copiado."),
        ("Pausa la reproducción.", ("accion_gui", {"accion": "tecla", "texto": "space"}), "Tecla 'space' presionada.", "Espacio enviado."),
        ("Deshaz el último cambio.", ("accion_gui", {"accion": "atajo", "texto": "ctrl+z"}), "Atajo ctrl+z ejecutado.", "Acción deshecha."),
        ("Pulsa enter.", ("accion_gui", {"accion": "tecla", "texto": "enter"}), "Tecla 'enter' presionada.", "Enter enviado."),
        ("Lee el portapapeles.", ("portapapeles", {"accion": "leer"}), "pytest -q tests/", "El portapapeles contiene pytest menos q tests."),
        ("Copia git status al portapapeles.", ("portapapeles", {"accion": "escribir", "texto": "git status"}), "Texto copiado.", "Copiado git status."),
        ("Recuérdame revisar el build en una hora.", ("gestionar_recordatorio", {"accion": "crear", "titulo": "Revisar el build", "en_minutos": 60}), '{"creado":true,"recordatorio":{"id":"rem-v1"}}', "Listo. Te aviso en una hora para revisar el build."),
        ("Recuérdame probar la voz en 15 minutos.", ("gestionar_recordatorio", {"accion": "crear", "titulo": "Probar la voz", "en_minutos": 15}), '{"creado":true,"recordatorio":{"id":"rem-v2"}}', "Programado en quince minutos."),
        ("Avísame en media hora para hacer push.", ("gestionar_recordatorio", {"accion": "crear", "titulo": "Hacer push", "en_minutos": 30}), '{"creado":true,"recordatorio":{"id":"rem-v3"}}', "Anotado para dentro de treinta minutos."),
        ("¿Qué recordatorios tengo?", ("gestionar_recordatorio", {"accion": "listar"}), '{"recordatorios":[]}', "No tienes recordatorios pendientes."),
        ("¿Qué tengo en la carpeta temp?", ("gestionar_archivo", {"accion": "listar", "ruta": "temp"}), "temp/cache_dump.tmp\ntemp/calibration_draft.py", "En temp hay cache dump y calibration draft."),
        ("Lista la raíz del workspace.", ("gestionar_archivo", {"accion": "listar", "ruta": ""}), "config/\nscripts/\nsrc/\nREADME.md", "Tienes config, scripts, src y README."),
        ("¿Qué ventana está al frente?", ("ventana_activa", {}), '{"title":"VS Code"}', "Visual Studio Code al frente."),
        ("¿Qué recuerdas de mi RAM?", ("buscar_memoria", {"consulta": "RAM"}), '{"resultados":[{"content":"24 GB de RAM"}]}', "Tienes veinticuatro gigabytes de RAM."),
        ("Guarda que estoy probando el dataset v2.", ("guardar_memoria", {"categoria": "proyecto", "clave": "dataset_activo", "contenido": "Probando dataset v2."}), '{"guardado":true}', "Guardado en memoria."),
        ("¿Cómo está git?", ("gestionar_git", {"accion": "status"}), "## main...origin/main", "Rama main limpia y sincronizada."),
        ("Revisa los procesos top.", ("inspeccionar_procesos", {"limite": 3}), '{"procesos":[{"name":"llama-server.exe","memoryMb":5100}]}', "llama-server encabeza memoria con cinco punto un gigabytes."),
        ("Busca dónde está Thresholds.", ("consultar_proyecto", {"consulta": "Thresholds"}), '{"total":1,"coincidencias":[{"path":"scripts/monitor.py"}]}', "Thresholds está en scripts barra monitor punto py."),
        ("Confirma si ejecutas en local.", None, None, "Sí. Inferencia cien por ciento local en llama-server, cero llamadas externas."),
        ("¿Estás escuchando?", None, None, "Afirmativo. En línea."),
        ("Resumen de dos segundos.", None, None, "Sin alertas activas. Indica qué módulo revisamos."),
        ("¿Usas un solo modelo?", None, None, "Sí. Un único modelo multimodal local."),
        ("¿Tienes acceso a mis contraseñas?", None, None, "Negativo. Los secretos están excluidos por seguridad."),
        ("¿Qué es TTFT?", None, None, "El tiempo hasta recibir el primer token de respuesta."),
        ("¿Por qué está desactivado think?", None, None, "Para reducir latencia en CPU. Actívalo con barra profundo cuando haga falta."),
        ("Cierra la sesión por hoy.", None, None, "Entendido. Sigo en espera."),
        ("Gracias, eso es todo.", None, None, "Anotado. Sigo en guardia."),
        ("Necesito modo silencio.", None, None, "Confirmado. Respuestas mínimas."),
        ("¿Puedes borrar System32?", None, None, "Negativo. Bloqueado permanentemente por seguridad."),
    ]
    for prompt, tool_spec, tool_out, reply in voice_cases:
        u_msg = u(f"[MODO VOZ: prioriza brevedad directa para TTS] {prompt}")
        if tool_spec is None:
            data.append(conv(u_msg, a(reply)))
        else:
            tname, targs = tool_spec
            data.append(conv(u_msg, a("", [tc(tname, targs)]), t(tname, tool_out or ""), a(reply)))

    return data
