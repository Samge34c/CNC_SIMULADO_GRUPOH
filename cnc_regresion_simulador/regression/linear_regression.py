"""
Regresión lineal por mínimos cuadrados (OLS).
Implementada con NumPy.

Si todos los puntos tienen la misma coordenada X (recta vertical),
devuelve is_vertical=True en lugar de un resultado numéricamente incorrecto.
"""

import numpy as np
from typing import List, Tuple, Dict


def least_squares(points_mm: List[Tuple[float, float]]) -> Dict:
    """
    Regresión lineal: y = m*x + b  (mínimos cuadrados).

    Detecta recta vertical antes de llamar a polyfit para evitar
    resultados silenciosamente incorrectos.
    """
    xs = np.array([p[0] for p in points_mm], dtype=float)
    ys = np.array([p[1] for p in points_mm], dtype=float)
    n = len(xs)
    if n < 2:
        raise ValueError("Se necesitan al menos 2 puntos para regresión.")

    # ── Detectar recta vertical ───────────────────────────────────────────────
    if np.ptp(xs) < 1e-10:   # ptp = max - min
        x_const = float(np.mean(xs))
        y_pred  = np.full_like(ys, float(np.mean(ys)))
        return {
            "method":      "Mínimos Cuadrados (OLS)",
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

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coeffs = np.polyfit(xs, ys, 1)

    m = float(coeffs[0])
    b = float(coeffs[1])
    y_pred = m * xs + b
    sign   = "+" if b >= 0 else "-"

    return {
        "method":      "Mínimos Cuadrados (OLS)",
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
