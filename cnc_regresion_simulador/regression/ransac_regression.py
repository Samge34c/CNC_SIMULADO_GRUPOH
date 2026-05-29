"""
RANSAC (Random Sample Consensus) implementado manualmente.
Robusto ante puntos atípicos (outliers).

Si todos los puntos tienen la misma X, devuelve is_vertical=True.
"""

import numpy as np
import warnings
from typing import List, Tuple, Dict
from app.config import RANSAC_ITERATIONS, RANSAC_THRESHOLD_MM, RANSAC_MIN_INLIERS


def ransac(
    points_mm: List[Tuple[float, float]],
    iterations: int  = RANSAC_ITERATIONS,
    threshold: float = RANSAC_THRESHOLD_MM,
    min_inliers: int = RANSAC_MIN_INLIERS,
    seed: int        = 0,
) -> Dict:
    """
    RANSAC para regresión lineal robusta.

    1. Selecciona 2 puntos al azar.
    2. Calcula recta provisional.
    3. Mide error vertical de todos los puntos.
    4. Inliers = puntos con error < threshold.
    5. Guarda el modelo con más inliers.
    6. Ajuste OLS final sobre los inliers ganadores.
    """
    rng = np.random.default_rng(seed)
    xs  = np.array([p[0] for p in points_mm], dtype=float)
    ys  = np.array([p[1] for p in points_mm], dtype=float)
    n   = len(xs)
    if n < 2:
        raise ValueError("Se necesitan al menos 2 puntos.")

    # ── Detectar recta vertical antes de iterar ───────────────────────────────
    if np.ptp(xs) < 1e-10:
        x_const = float(np.mean(xs))
        y_pred  = np.full_like(ys, float(np.mean(ys)))
        return {
            "method":     "RANSAC",
            "m":          None,
            "b":          None,
            "y_pred":     y_pred,
            "equation":   f"x = {x_const:.4f}  (recta vertical)",
            "xs":         xs,
            "ys":         ys,
            "is_vertical": True,
            "x_const":    x_const,
            "inliers":    list(range(n)),
            "outliers":   [],
            "n_inliers":  n,
            "n_outliers": 0,
        }

    best_inliers: List[int] = []
    best_m, best_b = 0.0, 0.0

    for _ in range(iterations):
        idx = rng.choice(n, 2, replace=False)
        x1, y1 = xs[idx[0]], ys[idx[0]]
        x2, y2 = xs[idx[1]], ys[idx[1]]
        dx = x2 - x1
        if abs(dx) < 1e-10:
            continue
        m_try = (y2 - y1) / dx
        b_try = y1 - m_try * x1
        errors      = np.abs(ys - (m_try * xs + b_try))
        inlier_idx  = np.where(errors < threshold)[0].tolist()
        if len(inlier_idx) > len(best_inliers):
            best_inliers = inlier_idx
            best_m, best_b = m_try, b_try

    # Ajuste OLS final sobre los inliers ganadores
    if len(best_inliers) >= max(min_inliers, 2):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            coeffs = np.polyfit(xs[best_inliers], ys[best_inliers], 1)
        best_m = float(coeffs[0])
        best_b = float(coeffs[1])
    else:
        best_inliers = list(range(n))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            coeffs = np.polyfit(xs, ys, 1)
        best_m = float(coeffs[0])
        best_b = float(coeffs[1])

    outliers = [i for i in range(n) if i not in best_inliers]
    y_pred   = best_m * xs + best_b
    sign     = "+" if best_b >= 0 else "-"

    return {
        "method":     "RANSAC",
        "m":          best_m,
        "b":          best_b,
        "y_pred":     y_pred,
        "equation":   f"y = {best_m:.4f}·x {sign} {abs(best_b):.4f}",
        "xs":         xs,
        "ys":         ys,
        "is_vertical": False,
        "x_const":    None,
        "inliers":    best_inliers,
        "outliers":   outliers,
        "n_inliers":  len(best_inliers),
        "n_outliers": len(outliers),
    }
