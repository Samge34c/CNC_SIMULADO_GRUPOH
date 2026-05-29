"""
Calibración píxel → milímetro.
Conversión simple basada en el tamaño conocido del área de trabajo.
"""

import numpy as np
from typing import List, Tuple


def pixels_to_mm(
    points_px: List[Tuple[int, int]],
    img_w: int,
    img_h: int,
    area_w_mm: float,
    area_h_mm: float,
    invert_y: bool = True,
) -> List[Tuple[float, float]]:
    """
    Convierte coordenadas de píxeles a milímetros.

    El eje Y se invierte por defecto porque en imágenes crece hacia abajo,
    pero en el plano cartesiano y en la CNC crece hacia arriba.

    Args:
        points_px   : lista de (x_px, y_px)
        img_w, img_h: resolución de la imagen original (no redimensionada)
        area_w_mm   : ancho real del área en mm
        area_h_mm   : alto real del área en mm
        invert_y    : True → y_mm = area_h - (y_px * area_h / img_h)

    Returns:
        lista de (x_mm, y_mm)
    """
    points_mm: List[Tuple[float, float]] = []
    for (xp, yp) in points_px:
        x_mm = xp * area_w_mm / img_w
        if invert_y:
            y_mm = area_h_mm - (yp * area_h_mm / img_h)
        else:
            y_mm = yp * area_h_mm / img_h
        points_mm.append((round(x_mm, 3), round(y_mm, 3)))
    return points_mm


def mm_to_pixels(
    points_mm: List[Tuple[float, float]],
    img_w: int,
    img_h: int,
    area_w_mm: float,
    area_h_mm: float,
    invert_y: bool = True,
) -> List[Tuple[int, int]]:
    """Inversa de pixels_to_mm. Útil para superponer resultados sobre imagen."""
    result = []
    for (xm, ym) in points_mm:
        xp = int(xm * img_w / area_w_mm)
        if invert_y:
            yp = int((area_h_mm - ym) * img_h / area_h_mm)
        else:
            yp = int(ym * img_h / area_h_mm)
        result.append((xp, yp))
    return result
