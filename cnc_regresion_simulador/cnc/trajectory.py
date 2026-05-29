"""
Cálculo de la trayectoria CNC a partir del resultado de regresión.
Determina los extremos de la recta dentro del área de trabajo y
genera puntos intermedios para animación.
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
from app.config import SIM_SAMPLES


def compute_trajectory(
    result: Dict,
    area_w_mm: float,
    area_h_mm: float,
    n_samples: int = SIM_SAMPLES,
) -> Dict:
    """
    Calcula los puntos de inicio, fin e intermedios de la trayectoria.

    Args:
        result     : dict de resultado de regresión (con m, b, is_vertical, etc.)
        area_w_mm  : ancho del área de trabajo en mm
        area_h_mm  : alto del área de trabajo en mm
        n_samples  : número de puntos interpolados

    Returns:
        dict con:
            p_start   : (x, y) en mm
            p_end     : (x, y) en mm
            waypoints : lista de (x, y) interpolados
            is_valid  : bool
            msg       : descripción
    """
    m          = result.get("m")
    b          = result.get("b")
    is_vert    = result.get("is_vertical", False)
    x_const    = result.get("x_const", 0.0)

    # ── Recta vertical x = c ──────────────────────────────────────────────────
    if is_vert:
        xc = float(np.clip(x_const, 0, area_w_mm))
        p_start = (xc, 0.0)
        p_end   = (xc, area_h_mm)
        waypoints = [(xc, y) for y in np.linspace(0, area_h_mm, n_samples)]
        return {
            "p_start":   p_start,
            "p_end":     p_end,
            "waypoints": waypoints,
            "is_valid":  True,
            "msg":       f"Recta vertical x = {xc:.3f} mm",
        }

    if m is None or b is None:
        return {"is_valid": False, "msg": "Sin datos de recta.", "waypoints": []}

    # ── Recta general y = m*x + b ────────────────────────────────────────────
    # Intersecciones con los 4 bordes del rectángulo [0, W] × [0, H]
    candidates: List[Tuple[float, float]] = []

    # Borde izquierdo (x=0)
    y_left = b
    if 0 <= y_left <= area_h_mm:
        candidates.append((0.0, y_left))

    # Borde derecho (x=W)
    y_right = m * area_w_mm + b
    if 0 <= y_right <= area_h_mm:
        candidates.append((area_w_mm, y_right))

    # Borde inferior (y=0)
    if abs(m) > 1e-10:
        x_bottom = -b / m
        if 0 <= x_bottom <= area_w_mm:
            candidates.append((x_bottom, 0.0))

    # Borde superior (y=H)
    if abs(m) > 1e-10:
        x_top = (area_h_mm - b) / m
        if 0 <= x_top <= area_w_mm:
            candidates.append((x_top, area_h_mm))
    elif abs(b - area_h_mm) < 1e-6:   # recta horizontal = borde superior
        candidates.append((0.0,       area_h_mm))
        candidates.append((area_w_mm, area_h_mm))

    if len(candidates) < 2:
        return {
            "is_valid":  False,
            "msg":       "La recta no intersecta el área de trabajo.",
            "waypoints": [],
        }

    # Tomar los dos extremos más alejados
    candidates = list(set(candidates))
    p_start = candidates[0]
    p_end   = candidates[-1]
    if len(candidates) > 2:
        # Elige los más alejados entre sí
        max_d, p_start, p_end = 0.0, candidates[0], candidates[1]
        for i in range(len(candidates)):
            for j in range(i + 1, len(candidates)):
                d = np.hypot(candidates[i][0] - candidates[j][0],
                             candidates[i][1] - candidates[j][1])
                if d > max_d:
                    max_d = d
                    p_start, p_end = candidates[i], candidates[j]

    # Ordenar por X
    if p_start[0] > p_end[0]:
        p_start, p_end = p_end, p_start

    # Interpolar
    xs = np.linspace(p_start[0], p_end[0], n_samples)
    ys = m * xs + b
    waypoints = list(zip(xs.tolist(), ys.tolist()))

    return {
        "p_start":   p_start,
        "p_end":     p_end,
        "waypoints": waypoints,
        "is_valid":  True,
        "msg":       f"Trayectoria de ({p_start[0]:.1f},{p_start[1]:.1f}) "
                     f"a ({p_end[0]:.1f},{p_end[1]:.1f}) mm",
    }
