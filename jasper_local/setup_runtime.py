"""
Instalador oficial del motor local `llama-server` (llama.cpp) sin compilar C++.

Uso:
  python setup_runtime.py --check
  python setup_runtime.py --backend cpu
  python setup_runtime.py --backend cuda
  python setup_runtime.py --archive ruta/al/llama-bin.zip
"""
from __future__ import annotations

import argparse
import io
import json
import os
import platform
import shutil
import stat
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
BIN_DIR = BASE_DIR / "bin"
MODELS_DIR = BASE_DIR / "models"
RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"


def _select_release_asset(assets: list[dict[str, Any]], backend: str) -> dict[str, Any] | None:
    system = platform.system().lower()
    machine = platform.machine().lower()
    is_arm = "arm" in machine or "aarch64" in machine

    scored: list[tuple[int, dict[str, Any]]] = []
    for asset in assets:
        name = str(asset.get("name") or "").lower()
        if not (name.endswith(".zip") or name.endswith(".tar.gz") or name.endswith(".tgz")):
            continue
        if "xcframework" in name or "cudart" in name:
            continue

        score = 0
        if system == "windows" and "win" in name:
            score += 50
            if "x64" in name and not is_arm:
                score += 20
            if "arm64" in name and is_arm:
                score += 20
        elif system == "darwin" and ("macos" in name or "darwin" in name):
            score += 50
            if "arm64" in name and is_arm:
                score += 20
            if "x64" in name and not is_arm:
                score += 20
        elif system == "linux" and "ubuntu" in name:
            score += 50
            if "x64" in name and not is_arm:
                score += 20
        else:
            continue

        if backend == "cuda" and "cuda" in name:
            score += 30
        elif backend == "vulkan" and "vulkan" in name:
            score += 30
        elif backend == "metal" and ("macos" in name or "metal" in name):
            score += 30
        elif backend == "cpu":
            if "cpu" in name or "avx2" in name:
                score += 30
            elif any(gpu in name for gpu in ("cuda", "vulkan", "rocm", "sycl", "opencl")):
                score -= 20

        if score >= 50:
            scored.append((score, asset))

    if not scored:
        return None
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored[0][1]


def _extract_archive_bytes(raw_bytes: bytes, filename: str, dest_dir: Path) -> list[str]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    lower = filename.lower()

    if lower.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                target_name = Path(member.filename).name
                if not target_name:
                    continue
                target_path = dest_dir / target_name
                with zf.open(member) as src, target_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                if target_name in {"llama-server", "llama-cli"}:
                    target_path.chmod(target_path.stat().st_mode | stat.S_IXUSR)
                extracted.append(target_name)
    elif lower.endswith(".tar.gz") or lower.endswith(".tgz"):
        with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                target_name = Path(member.name).name
                if not target_name:
                    continue
                src = tf.extractfile(member)
                if src is None:
                    continue
                target_path = dest_dir / target_name
                with src, target_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                if target_name in {"llama-server", "llama-cli"}:
                    target_path.chmod(target_path.stat().st_mode | stat.S_IXUSR)
                extracted.append(target_name)
    else:
        raise ValueError(f"Formato de archivo no soportado: {filename}")
    return extracted


def _check_status() -> int:
    from config import CONFIG
    from core.llama_runtime import discover_gguf_pair, find_llama_server_bin

    bin_path = find_llama_server_bin(CONFIG.llama_server_bin, BASE_DIR)
    model_path, mmproj_path = discover_gguf_pair(
        CONFIG.models_dir, CONFIG.model_path, CONFIG.mmproj_path
    )
    print(f"Sistema        : {platform.system()} {platform.machine()}")
    print(f"llama-server   : {bin_path or 'NO ENCONTRADO (ejecuta: python setup_runtime.py)'}")
    print(f"Carpeta models : {CONFIG.models_dir}")
    print(f"Modelo GGUF    : {model_path or 'NO ENCONTRADO (coloca tu .gguf en models/)'}")
    print(f"Proyector mmproj: {mmproj_path or 'no detectado (modo solo texto)'}")
    print(f"URL local      : {CONFIG.llm_url}")
    return 0 if (bin_path and model_path) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Descarga e instala llama-server (llama.cpp) en jasper_local/bin/.")
    parser.add_argument("--backend", choices=["cpu", "cuda", "vulkan", "metal"], default="cpu")
    parser.add_argument("--archive", type=Path, default=None, help="Instala desde un .zip o .tar.gz local.")
    parser.add_argument("--check", action="store_true", help="Verifica binario llama-server y archivos .gguf.")
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if args.check:
        return _check_status()

    if args.archive is not None:
        if not args.archive.is_file():
            print(f"Error: archivo no encontrado: {args.archive}")
            return 1
        files = _extract_archive_bytes(args.archive.read_bytes(), args.archive.name, BIN_DIR)
        print(f"Extraídos {len(files)} archivo(s) en {BIN_DIR}.")
        return _check_status()

    print(f"Consultando última versión de llama.cpp ({args.backend})...")
    req = urllib.request.Request(RELEASES_API, headers={"User-Agent": "JASPER-Runtime-Setup"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            release = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        print(f"Error consultando GitHub Releases: {exc}")
        print("Descarga manualmente desde https://github.com/ggml-org/llama.cpp/releases y usa --archive.")
        return 1

    asset = _select_release_asset(release.get("assets") or [], args.backend)
    if not asset:
        print(f"No se encontró paquete compatible para {platform.system()}/{platform.machine()} ({args.backend}).")
        print("Descarga manualmente desde https://github.com/ggml-org/llama.cpp/releases y usa --archive.")
        return 1

    dl_url = str(asset["browser_download_url"])
    dl_name = str(asset["name"])
    print(f"Descargando {dl_name} ({release.get('tag_name', 'latest')})...")
    dl_req = urllib.request.Request(dl_url, headers={"User-Agent": "JASPER-Runtime-Setup"})
    try:
        with urllib.request.urlopen(dl_req, timeout=180) as resp:
            raw = resp.read()
    except Exception as exc:
        print(f"Error descargando {dl_name}: {exc}")
        return 1

    files = _extract_archive_bytes(raw, dl_name, BIN_DIR)
    print(f"Instalado en {BIN_DIR} ({len(files)} archivos).")
    return _check_status()


if __name__ == "__main__":
    sys.exit(main())
