"""
Regresión ortogonal (Total Least Squares) usando SVD / PCA.
Minimiza la distancia perpendicular de los puntos a la recta.
"""

import numpy as np
from typing import List, Tuple, Dict


def orthogonal(points_mm: List[Tuple[float, float]]) -> Dict:
    """
    Regresión ortogonal via SVD.

    La recta pasa por el centroide y su dirección es el primer vector singular.

    Maneja rectas verticales (x = c) y horizontales (y = b) sin romper.

    Returns:
        dict con claves: m, b, y_pred, equation, method, xs, ys,
                         is_vertical (bool), x_const (float si vertical)
    """
    xs = np.array([p[0] for p in points_mm], dtype=float)
    ys = np.array([p[1] for p in points_mm], dtype=float)
    n = len(xs)
    if n < 2:
        raise ValueError("Se necesitan al menos 2 puntos.")

    # Centroide
    cx, cy = xs.mean(), ys.mean()
    X = np.column_stack([xs - cx, ys - cy])

    # SVD: el primer vector singular es la dirección principal
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    direction = Vt[0]          # (dx, dy)
    dx, dy = direction[0], direction[1]

    # ── Caso recta vertical (dx ≈ 0) ──────────────────────────────────────────
    if abs(dx) < 1e-8:
        x_const = cx
        # y_pred = cy para todos (proyección sobre la recta vertical)
        y_pred = np.full_like(ys, cy)
        return {
            "method":      "Orthogonal (SVD)",
            "m":           None,
            "b":           None,
            "y_pred":      y_pred,
            "equation":    f"x = {x_const:.4f}",
            "xs":          xs,
            "ys":          ys,
            "is_vertical": True,
            "x_const":     x_const,
            "inliers":     list(range(n)),
            "outliers":    [],
        }

    # ── Caso general: y = m*x + b ─────────────────────────────────────────────
    m = dy / dx
    b = cy - m * cx
    y_pred = m * xs + b

    sign = "+" if b >= 0 else "-"
    return {
        "method":      "Orthogonal (SVD)",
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
