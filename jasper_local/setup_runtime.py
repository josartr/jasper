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
import re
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
RELEASES_LIST_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15"
RELEASE_BY_TAG_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{tag}"
_EXCLUDED_TOKENS = ("xcframework", "cudart", "android", "s390x", "snapdragon", "adreno", "-ui.")
_GPU_TOKENS = ("cuda", "vulkan", "rocm", "sycl", "opencl", "openvino", "zdnn", "hip", "kompute")
_CUDA_VER_RE = re.compile(r"cuda-\d+(?:\.\d+)?")


def _select_release_asset(
    assets: list[dict[str, Any]],
    backend: str,
    *,
    system: str | None = None,
    machine: str | None = None,
) -> dict[str, Any] | None:
    eff_system = (system if system is not None else platform.system()).lower()
    eff_machine = (machine if machine is not None else platform.machine()).lower()
    is_arm = "arm" in eff_machine or "aarch64" in eff_machine

    scored: list[tuple[int, dict[str, Any]]] = []
    for asset in assets:
        name = str(asset.get("name") or "").lower()
        if not (name.endswith(".zip") or name.endswith(".tar.gz") or name.endswith(".tgz")):
            continue
        if any(tok in name for tok in _EXCLUDED_TOKENS):
            continue

        # Rechazar arquitectura de CPU incompatible.
        if is_arm and "x64" in name:
            continue
        if not is_arm and "arm64" in name:
            continue

        score = 0
        if eff_system == "windows" and ("-win-" in name or "win" in name) and "darwin" not in name:
            score += 50
            if is_arm and "arm64" in name:
                score += 20
            elif not is_arm and "x64" in name:
                score += 20
        elif eff_system == "darwin" and ("macos" in name or "darwin" in name):
            score += 50
            if is_arm and "arm64" in name:
                score += 20
            elif not is_arm and "x64" in name:
                score += 20
        elif eff_system == "linux" and ("ubuntu" in name or "linux" in name):
            score += 50
            if is_arm and "arm64" in name:
                score += 20
            elif not is_arm and "x64" in name:
                score += 20
        else:
            continue

        if backend == "cuda":
            if "cuda" not in name:
                continue
            score += 30
            if "cuda-12." in name:
                score += 5
        elif backend == "vulkan":
            if "vulkan" not in name:
                continue
            score += 30
        elif backend == "metal":
            if "macos" not in name and "metal" not in name:
                continue
            score += 30
        elif backend == "cpu":
            if any(gpu in name for gpu in _GPU_TOKENS):
                continue
            if "cpu" in name or "avx2" in name:
                score += 30
        else:
            continue

        scored.append((score, asset))

    if not scored:
        return None
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored[0][1]


def _select_cudart_asset(
    assets: list[dict[str, Any]],
    main_asset_name: str,
) -> dict[str, Any] | None:
    """Encuentra el paquete cudart-* complementario para una compilación CUDA."""
    low = (main_asset_name or "").lower()
    if "cuda" not in low:
        return None

    os_tok = "win" if ("-win-" in low or "win" in low) and "darwin" not in low else "ubuntu" if "ubuntu" in low else ""
    arch_tok = "arm64" if "arm64" in low else "x64" if "x64" in low else ""
    ver_match = _CUDA_VER_RE.search(low)
    cuda_tok = ver_match.group(0) if ver_match else ""
    if not (os_tok and arch_tok and cuda_tok):
        return None

    for asset in assets:
        name = str(asset.get("name") or "").lower()
        if not name.startswith("cudart-"):
            continue
        if not (name.endswith(".zip") or name.endswith(".tar.gz") or name.endswith(".tgz")):
            continue
        if os_tok in name and arch_tok in name and cuda_tok in name:
            return asset
    return None


def _find_compatible_release(
    releases: list[dict[str, Any]],
    backend: str,
    *,
    system: str | None = None,
    machine: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Devuelve la primera release no borrador con un binario compatible."""
    for rel in releases:
        if not isinstance(rel, dict) or rel.get("draft"):
            continue
        asset = _select_release_asset(
            rel.get("assets") or [],
            backend,
            system=system,
            machine=machine,
        )
        if asset is not None:
            return rel, asset
    return None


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
                target_name = Path(member.name).name
                if not target_name:
                    continue
                target_path = dest_dir / target_name
                if member.issym():
                    linkname = member.linkname
                    if (
                        "/" not in linkname
                        and "\\" not in linkname
                        and linkname not in {"", ".", ".."}
                    ):
                        try:
                            if target_path.exists() or target_path.is_symlink():
                                target_path.unlink()
                            target_path.symlink_to(linkname)
                            extracted.append(target_name)
                        except OSError:
                            pass
                    continue
                if not member.isfile():
                    continue
                src = tf.extractfile(member)
                if src is None:
                    continue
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


def _download_and_extract(asset: dict[str, Any], tag: str) -> list[str]:
    dl_url = str(asset["browser_download_url"])
    dl_name = str(asset["name"])
    print(f"Descargando {dl_name} ({tag})...")
    dl_req = urllib.request.Request(dl_url, headers={"User-Agent": "JASPER-Runtime-Setup"})
    with urllib.request.urlopen(dl_req, timeout=180) as resp:
        raw = resp.read()
    return _extract_archive_bytes(raw, dl_name, BIN_DIR)


def main() -> int:
    parser = argparse.ArgumentParser(description="Descarga e instala llama-server (llama.cpp) en jasper_local/bin/.")
    parser.add_argument("--backend", choices=["cpu", "cuda", "vulkan", "metal"], default="cpu")
    parser.add_argument("--tag", default=None, help="Etiqueta específica de release de llama.cpp (ej. b13876).")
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

    headers = {
        "User-Agent": "JASPER-Runtime-Setup",
        "Accept": "application/vnd.github+json",
    }
    if args.tag:
        api_url = RELEASE_BY_TAG_API.format(tag=args.tag.strip())
        print(f"Consultando release {args.tag} de llama.cpp ({args.backend})...")
    else:
        api_url = RELEASES_LIST_API
        print(f"Consultando última versión de llama.cpp ({args.backend})...")

    req = urllib.request.Request(api_url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        releases = [payload] if args.tag else (payload if isinstance(payload, list) else [])
    except Exception as exc:
        print(f"Error consultando GitHub Releases: {exc}")
        print("Descarga manualmente desde https://github.com/ggml-org/llama.cpp/releases y usa --archive.")
        return 1

    match = _find_compatible_release(releases, args.backend)
    if not match:
        print(f"No se encontró paquete compatible para {platform.system()}/{platform.machine()} ({args.backend}).")
        print("Descarga manualmente desde https://github.com/ggml-org/llama.cpp/releases y usa --archive.")
        return 1

    release, asset = match
    tag = str(release.get("tag_name") or args.tag or "latest")
    dl_name = str(asset["name"])
    try:
        files = _download_and_extract(asset, tag)
    except Exception as exc:
        print(f"Error descargando {dl_name}: {exc}")
        return 1

    if args.backend == "cuda":
        cudart_asset = _select_cudart_asset(release.get("assets") or [], dl_name)
        if cudart_asset is not None:
            try:
                files.extend(_download_and_extract(cudart_asset, tag))
            except Exception as exc:
                print(f"Advertencia: no se pudo descargar {cudart_asset.get('name')}: {exc}")

    print(f"Instalado en {BIN_DIR} ({len(files)} archivos).")
    return _check_status()


if __name__ == "__main__":
    sys.exit(main())
