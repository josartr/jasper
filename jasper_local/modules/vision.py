"""Módulo de percepción visual rápida con mss + redimensionado para qwen3-vl:8b."""
from __future__ import annotations

import tempfile
import uuid
from pathlib import Path

import mss
from PIL import Image


def capturar_pantalla(monitor: int = 1, max_lado: int = 1280, calidad_jpeg: int = 82) -> str:
    """
    Captura la pantalla del monitor indicado usando mss y la redimensiona a un
    máximo de `max_lado` píxeles en formato JPEG para evitar saturar el contexto
    visual y la memoria en equipos con 24 GB de RAM.

    Args:
        monitor: Índice de monitor (1 = pantalla principal, 0 = todos los monitores).
        max_lado: Dimensión máxima en píxeles (por defecto 1280).
        calidad_jpeg: Calidad de compresión JPEG entre 50 y 95 (por defecto 82).

    Returns:
        Ruta absoluta al archivo JPEG temporal generado.
    """
    max_lado = max(640, min(1920, int(max_lado)))
    calidad_jpeg = max(50, min(95, int(calidad_jpeg)))

    ruta_salida = (
        Path(tempfile.gettempdir()) / f"jasper_vision_{uuid.uuid4().hex[:8]}.jpg"
    )

    with mss.mss() as sct:
        total_monitores = len(sct.monitors)
        indice = monitor if 0 <= monitor < total_monitores else 1
        captura = sct.grab(sct.monitors[indice])
        imagen = Image.frombytes("RGB", captura.size, captura.rgb)
        imagen.thumbnail((max_lado, max_lado), Image.Resampling.LANCZOS)
        imagen.save(ruta_salida, format="JPEG", quality=calidad_jpeg, optimize=True)

    return str(ruta_salida)
