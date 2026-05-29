"""
Utilidades para manejo de archivos y rutas de salida.
"""

import os
import datetime
from app.config import OUTPUT_IMAGES, OUTPUT_PLOTS, OUTPUT_REPORTS, ensure_output_dirs


def get_timestamp() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_image_output_path(filename: str = "puntos_detectados.png") -> str:
    ensure_output_dirs()
    return os.path.join(OUTPUT_IMAGES, filename)


def get_plot_output_path(filename: str = "regresion_resultado.png") -> str:
    ensure_output_dirs()
    return os.path.join(OUTPUT_PLOTS, filename)


def get_report_output_path(filename: str = "reporte_regresion.txt") -> str:
    ensure_output_dirs()
    return os.path.join(OUTPUT_REPORTS, filename)


def save_report(content: str, path: str | None = None) -> str:
    """Guarda el reporte en texto plano. Devuelve la ruta guardada."""
    if path is None:
        path = get_report_output_path()
    ensure_output_dirs()
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path
