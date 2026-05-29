"""
Regresión Theil-Sen implementada manualmente.
Robusto ante ruido moderado al usar mediana de pendientes.

Si todos los puntos tienen la misma coordenada X (recta vertical),
devuelve un resultado con is_vertical=True en lugar de lanzar excepción.
"""

import numpy as np
from typing import List, Tuple, Dict
from itertools import combinations


def theil_sen(points_mm: List[Tuple[float, float]]) -> Dict:
    """
    Método Theil-Sen:
      1. Calcula pendientes entre todos los pares (xi, xj) con xi ≠ xj.
      2. m = mediana de las pendientes.
      3. b = mediana de (yi - m*xi).

    Si no existe ningún par con xi ≠ xj (recta vertical), devuelve
    un resultado con is_vertical=True y x_const=media(xs).
    """
    xs = np.array([p[0] for p in points_mm], dtype=float)
    ys = np.array([p[1] for p in points_mm], dtype=float)
    n = len(xs)
    if n < 2:
        raise ValueError("Se necesitan al menos 2 puntos.")

    slopes: List[float] = []
    for (i, j) in combinations(range(n), 2):
        dx = xs[j] - xs[i]
        if abs(dx) > 1e-10:
            slopes.append((ys[j] - ys[i]) / dx)

    # ── Caso recta vertical: ningún par tiene X diferente ────────────────────
    if not slopes:
        x_const = float(np.mean(xs))
        y_pred  = np.full_like(ys, float(np.mean(ys)))
        return {
            "method":      "Theil-Sen",
            "m":           None,
            "b":           None,
            "y_pred":      y_pred,
            "equation":    f"x = {x_const:.4f}  (recta vertical)",
            "xs":          xs,
            "ys":          ys,
            "is_vertical": True,
            "x_const":     x_const,
            "inliers":     list(range(n)),
            "outliers":    [],
        }

    m = float(np.median(slopes))
    b = float(np.median(ys - m * xs))
    y_pred = m * xs + b

    sign = "+" if b >= 0 else "-"
    return {
        "method":      "Theil-Sen",
        "m":           m,
        "b":           b,
        "y_pred":      y_pred,
        "equation":    f"y = {m:.4f}·x {sign} {abs(b):.4f}",
        "xs":          xs,
        "ys":          ys,
        "is_vertical": False,
        "x_const":     None,
        "inliers":     list(range(n)),
        "outliers":    [],
    }
