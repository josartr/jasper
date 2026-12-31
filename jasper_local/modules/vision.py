"""Percepción visual rápida con lazy imports (mss + Pillow) y coordenadas normalizadas [0..1000]."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_TEMP_CAPTURES_LOCK = threading.Lock()
_TEMP_CAPTURES: set[str] = set()


@dataclass
class CaptureResult:
    """Metadatos de una captura de pantalla para precisión visual y control GUI."""

    path: str
    monitor: int
    original_width: int
    original_height: int
    scaled_width: int
    scaled_height: int
    coord_space: str = "0..1000"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


def map_normalized_coords(
    norm_x: int | float,
    norm_y: int | float,
    screen_width: int,
    screen_height: int,
) -> tuple[int, int]:
    """Convierte coordenadas normalizadas [0..1000] en píxeles reales de pantalla."""
    cx = max(0.0, min(1000.0, float(norm_x)))
    cy = max(0.0, min(1000.0, float(norm_y)))
    px = int(round((cx / 1000.0) * max(1, screen_width - 1)))
    py = int(round((cy / 1000.0) * max(1, screen_height - 1)))
    return px, py


def cleanup_temp_captures(paths: list[str] | None = None) -> int:
    """Elimina capturas JPEG temporales generadas por el módulo de visión."""
    removed = 0
    with _TEMP_CAPTURES_LOCK:
        targets = list(paths) if paths is not None else list(_TEMP_CAPTURES)
        for path in targets:
            _TEMP_CAPTURES.discard(path)
            if isinstance(path, str) and path and os.path.exists(path):
                try:
                    os.remove(path)
                    removed += 1
                except OSError:
                    pass
    return removed


def capturar_pantalla_meta(
    monitor: int = 1,
    max_lado: int = 1280,
    calidad_jpeg: int = 82,
    region: dict[str, int] | None = None,
) -> CaptureResult:
    """
    Captura la pantalla (o región específica) usando mss y redimensiona a `max_lado`
    píxeles en JPEG manteniendo relación de aspecto y metadatos de escala reales.
    """
    import mss  # lazy import: permite ejecutar tests/API en entornos headless sin mss
    from PIL import Image

    max_lado = max(640, min(1920, int(max_lado)))
    calidad_jpeg = max(50, min(95, int(calidad_jpeg)))

    ruta_salida = Path(tempfile.gettempdir()) / f"jasper_vision_{uuid.uuid4().hex[:10]}.jpg"

    with mss.mss() as sct:
        total_monitores = len(sct.monitors)
        indice = monitor if 0 <= monitor < total_monitores else 1
        base_box = sct.monitors[indice]

        if region and all(k in region for k in ("left", "top", "width", "height")):
            box = {
                "left": int(region["left"]),
                "top": int(region["top"]),
                "width": max(16, int(region["width"])),
                "height": max(16, int(region["height"])),
            }
        else:
            box = base_box

        captura = sct.grab(box)
        orig_w, orig_h = captura.size
        imagen = Image.frombytes("RGB", captura.size, captura.rgb)
        imagen.thumbnail((max_lado, max_lado), Image.Resampling.LANCZOS)
        scaled_w, scaled_h = imagen.size
        imagen.save(ruta_salida, format="JPEG", quality=calidad_jpeg, optimize=True)

    path_str = str(ruta_salida)
    with _TEMP_CAPTURES_LOCK:
        _TEMP_CAPTURES.add(path_str)

    return CaptureResult(
        path=path_str,
        monitor=indice,
        original_width=orig_w,
        original_height=orig_h,
        scaled_width=scaled_w,
        scaled_height=scaled_h,
    )


def capturar_pantalla(monitor: int = 1, max_lado: int = 1280, calidad_jpeg: int = 82) -> str:
    """Wrapper compatible que devuelve la ruta JPEG de la captura optimizada."""
    return capturar_pantalla_meta(
        monitor=monitor,
        max_lado=max_lado,
        calidad_jpeg=calidad_jpeg,
    ).path
