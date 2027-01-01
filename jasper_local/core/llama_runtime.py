"""Gestor de ciclo de vida para `llama-server` (llama.cpp) local auto-gestionado."""
from __future__ import annotations

import atexit
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


def _is_localhost_url(url: str) -> bool:
    """Devuelve True si la URL apunta al loopback local."""
    host = (urlsplit((url or "").strip()).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"}


def discover_gguf_pair(
    models_dir: Path,
    explicit_model: str = "",
    explicit_mmproj: str = "",
) -> tuple[Path | None, Path | None]:
    """Localiza el par (modelo.gguf, mmproj.gguf) en disco."""
    model_path: Path | None = None
    if (explicit_model or "").strip():
        cand = Path(explicit_model.strip())
        if cand.is_file():
            model_path = cand.resolve()

    if model_path is None and models_dir.is_dir():
        ggufs = [
            p.resolve()
            for p in sorted(models_dir.glob("*.gguf"))
            if "mmproj" not in p.name.lower()
        ]
        if ggufs:
            # Priorizar modelos jasper o qwen3 si hay varios archivos en models/
            ggufs.sort(
                key=lambda p: (
                    0 if "jasper" in p.name.lower() else 1 if "qwen3" in p.name.lower() else 2,
                    p.name.lower(),
                )
            )
            model_path = ggufs[0]

    mmproj_path: Path | None = None
    if (explicit_mmproj or "").strip():
        cand_mm = Path(explicit_mmproj.strip())
        if cand_mm.is_file():
            mmproj_path = cand_mm.resolve()

    if mmproj_path is None:
        search_dirs = [models_dir]
        if model_path is not None and model_path.parent != models_dir:
            search_dirs.insert(0, model_path.parent)
        for sdir in search_dirs:
            if not sdir.is_dir():
                continue
            mms = sorted(p.resolve() for p in sdir.glob("*mmproj*.gguf"))
            if mms:
                mmproj_path = mms[0]
                break

    return model_path, mmproj_path


def find_llama_server_bin(configured_bin: str, base_dir: Path) -> Path | None:
    """Busca el ejecutable llama-server en config, PATH o jasper_local/bin/."""
    raw = (configured_bin or "").strip()
    if raw:
        cand = Path(raw)
        if cand.is_file():
            return cand.resolve()
        found = shutil.which(raw)
        if found:
            return Path(found).resolve()

    for rel in (
        base_dir / "bin" / "llama-server.exe",
        base_dir / "bin" / "llama-server",
    ):
        if rel.is_file():
            return rel.resolve()
    return None


def _detect_cpu_threads(configured_threads: int) -> tuple[int, int]:
    """Devuelve (threads_gen, threads_batch) evitando thrashing SMT/Hyper-Threading en CPU."""
    if configured_threads > 0:
        return configured_threads, configured_threads
    logical = os.cpu_count() or 4
    physical = 0
    try:
        import psutil  # type: ignore

        physical = int(psutil.cpu_count(logical=False) or 0)
    except Exception:
        physical = 0
    if physical <= 0:
        physical = max(1, logical // 2)
    batch = max(physical, logical if logical <= 4 else logical - 1)
    return physical, batch


class LlamaServerManager:
    """Arranca, supervisa y detiene limpiamente un proceso local de `llama-server`."""

    def __init__(self, config: Any, base_dir: Path | None = None) -> None:
        self.config = config
        self.base_dir = Path(base_dir or Path(__file__).resolve().parents[1]).resolve()
        self.log_path = self.base_dir / "core" / "llama_server.log"
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_handle: Any = None
        self._started_by_us = False
        self._last_error = ""
        atexit.register(self.stop)

    @property
    def is_managed_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def last_error(self) -> str:
        return self._last_error

    def _parse_host_port(self) -> tuple[str, int]:
        parsed = urlsplit(getattr(self.config, "llm_url", "http://127.0.0.1:8080"))
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 8080)
        return host, int(port)

    def build_command(
        self,
        bin_path: Path,
        model_path: Path,
        mmproj_path: Path | None = None,
    ) -> list[str]:
        host, port = self._parse_host_port()
        cfg_threads = int(getattr(self.config, "llm_threads", 0) or 0)
        threads, batch_threads = _detect_cpu_threads(cfg_threads)
        cmd = [
            str(bin_path),
            "--model", str(model_path),
            "--host", host,
            "--port", str(port),
            "--ctx-size", str(getattr(self.config, "num_ctx", 8192)),
            "--parallel", "1",
            "--alias", str(getattr(self.config, "model", "jasper-qwen3-vl")),
            "--jinja",
            "--threads", str(threads),
            "--threads-batch", str(batch_threads),
        ]
        if mmproj_path is not None:
            cmd.extend(["--mmproj", str(mmproj_path)])
        else:
            cmd.extend(["--cache-reuse", "256"])
        gpu_layers = int(getattr(self.config, "n_gpu_layers", 0) or 0)
        if gpu_layers != 0:
            cmd.extend(["--n-gpu-layers", str(gpu_layers)])
        return cmd

    def _read_log_tail(self, max_chars: int = 400) -> str:
        try:
            if self.log_path.is_file():
                text = self.log_path.read_text(encoding="utf-8", errors="replace").strip()
                return text[-max_chars:] if len(text) > max_chars else text
        except Exception:
            pass
        return ""

    def _close_log(self) -> None:
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except Exception:
                pass
            self._log_handle = None

    def is_endpoint_reachable(self, timeout: float = 1.5) -> bool:
        base_url = str(getattr(self.config, "llm_url", "http://127.0.0.1:8080")).rstrip("/")
        headers: dict[str, str] = {"User-Agent": "JASPER-Local-Agent/2.0"}
        api_key = str(getattr(self.config, "llm_api_key", "") or "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        for path in ("/health", "/v1/models"):
            try:
                req = urllib.request.Request(f"{base_url}{path}", headers=headers, method="GET")
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    if 200 <= getattr(resp, "status", 200) < 300:
                        return True
            except Exception:
                continue
        return False

    def ensure_started(self, wait_timeout_sec: float = 90.0) -> tuple[bool, str]:
        if str(getattr(self.config, "llm_provider", "llamacpp")).strip().lower() == "gemini":
            self._last_error = ""
            model = getattr(self.config, "model", "gemini-3.5-flash-lite")
            return True, f"Proveedor Gemini API activo ({model})."
        base_url = str(getattr(self.config, "llm_url", "http://127.0.0.1:8080")).rstrip("/")
        if not _is_localhost_url(base_url):
            if self.is_endpoint_reachable(timeout=5.0):
                self._last_error = ""
                return True, f"Conectado a servidor LLM remoto ({base_url})."
            msg = (
                f"No se pudo conectar al servidor LLM remoto en {base_url}. "
                "Verifica que el notebook de Colab siga activo y que "
                "JASPER_LLM_URL / JASPER_LLM_API_KEY en .env estén actualizados."
            )
            self._last_error = msg
            return False, msg

        if self.is_endpoint_reachable(timeout=1.5):
            self._last_error = ""
            return True, "Conectado a servidor LLM local existente."

        if not getattr(self.config, "auto_start_llm", True):
            msg = (
                f"Servidor LLM no responde en {self.config.llm_url} y "
                "JASPER_AUTO_START_LLM=false. Inicia llama-server manualmente."
            )
            self._last_error = msg
            return False, msg

        bin_path = find_llama_server_bin(
            getattr(self.config, "llama_server_bin", "llama-server"),
            self.base_dir,
        )
        if bin_path is None:
            msg = (
                "No se encontró `llama-server`. Ejecuta `python setup_runtime.py` "
                "para descargar el binario oficial de llama.cpp en jasper_local/bin/."
            )
            self._last_error = msg
            return False, msg

        models_dir = Path(getattr(self.config, "models_dir", self.base_dir / "models"))
        model_path, mmproj_path = discover_gguf_pair(
            models_dir,
            explicit_model=str(getattr(self.config, "model_path", "") or ""),
            explicit_mmproj=str(getattr(self.config, "mmproj_path", "") or ""),
        )
        if model_path is None:
            msg = (
                f"No se encontró ningún archivo `.gguf` en `{models_dir}`. "
                "Copia tu modelo (y opcionalmente `mmproj-*.gguf`) desde Google Drive "
                "o define JASPER_MODEL_PATH en .env."
            )
            self._last_error = msg
            return False, msg

        cmd = self.build_command(bin_path, model_path, mmproj_path=mmproj_path)
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._close_log()
            self._log_handle = self.log_path.open("wb")
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(bin_path.parent),
                stdout=self._log_handle,
                stderr=subprocess.STDOUT,
                shell=False,
            )
            self._started_by_us = True
        except Exception as exc:
            self._close_log()
            msg = f"No se pudo iniciar llama-server: {exc}"
            self._last_error = msg
            return False, msg

        deadline = time.monotonic() + max(5.0, float(wait_timeout_sec))
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                tail = self._read_log_tail(400)
                detail = f" Detalle: {tail}" if tail else ""
                msg = f"llama-server terminó inesperadamente (exit code {self._proc.returncode}).{detail}"
                self._close_log()
                self._last_error = msg
                return False, msg
            if self.is_endpoint_reachable(timeout=1.5):
                self._last_error = ""
                vision_lbl = f" + {mmproj_path.name}" if mmproj_path else " (solo texto)"
                return True, f"llama-server operativo con {model_path.name}{vision_lbl}."
            time.sleep(0.5)

        msg = (
            f"llama-server no respondió en {wait_timeout_sec:.0f}s "
            f"en {self.config.llm_url} mientras cargaba {model_path.name}. "
            f"Revisa {self.log_path}."
        )
        self._last_error = msg
        return False, msg

    def stop(self) -> None:
        if not self._started_by_us or self._proc is None:
            self._close_log()
            return
        proc = self._proc
        self._proc = None
        self._started_by_us = False
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self._close_log()
