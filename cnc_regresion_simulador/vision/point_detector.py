"""
Detección automática de puntos rojos sobre una imagen usando HSV + morfología.
"""

import cv2
import numpy as np
from typing import List, Tuple
from app.config import (RED_LOWER1, RED_UPPER1, RED_LOWER2, RED_UPPER2,
                         MIN_AREA, MAX_AREA, MIN_DIST_PX)


def detect_red_points(
    img_bgr: np.ndarray,
    min_area: int = MIN_AREA,
    max_area: int = MAX_AREA,
    lower1: list = RED_LOWER1,
    upper1: list = RED_UPPER1,
    lower2: list = RED_LOWER2,
    upper2: list = RED_UPPER2,
    min_dist: int = MIN_DIST_PX,
) -> Tuple[List[Tuple[int, int]], np.ndarray]:
    """
    Detecta puntos rojos en la imagen.

    Returns:
        points_px: lista de (x, y) en píxeles, ordenada por X.
        img_result: imagen BGR con los puntos marcados.
    """
    img_result = img_bgr.copy()
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # Rojo ocupa dos rangos en HSV
    mask1 = cv2.inRange(hsv,
                        np.array(lower1, dtype=np.uint8),
                        np.array(upper1, dtype=np.uint8))
    mask2 = cv2.inRange(hsv,
                        np.array(lower2, dtype=np.uint8),
                        np.array(upper2, dtype=np.uint8))
    mask = cv2.bitwise_or(mask1, mask2)

    # Operaciones morfológicas para limpiar ruido
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Detección de contornos
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)

    raw_points: List[Tuple[int, int]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (min_area <= area <= max_area):
            continue
        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        raw_points.append((cx, cy))

    # Eliminar duplicados cercanos (< min_dist píxeles)
    points_px = _remove_duplicates(raw_points, min_dist)

    # Ordenar por X
    points_px.sort(key=lambda p: p[0])

    # Dibujar resultados sobre la imagen
    for i, (px, py) in enumerate(points_px):
        cv2.circle(img_result, (px, py), 14, (0, 255, 0), 2)   # círculo verde
        cv2.circle(img_result, (px, py),  3, (0, 255, 0), -1)  # centro
        cv2.putText(img_result, str(i + 1), (px + 16, py - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 0), 2)

    # Info en imagen
    cv2.putText(img_result,
                f"Puntos detectados: {len(points_px)}",
                (10, img_bgr.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 100), 2)

    return points_px, img_result


def _remove_duplicates(points: List[Tuple[int, int]],
                        min_dist: int) -> List[Tuple[int, int]]:
    """Elimina puntos demasiado cercanos conservando el primero encontrado."""
    kept: List[Tuple[int, int]] = []
    for p in points:
        too_close = False
        for k in kept:
            d = np.hypot(p[0] - k[0], p[1] - k[1])
            if d < min_dist:
                too_close = True
                break
        if not too_close:
            kept.append(p)
    return kept
