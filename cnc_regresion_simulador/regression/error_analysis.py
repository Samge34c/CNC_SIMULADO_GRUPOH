"""
Análisis de errores para los resultados de regresión.
Calcula: error absoluto, relativo, RMSE, R², error ortogonal.
"""

import numpy as np
from typing import Dict


def compute_errors(result: Dict) -> Dict:
    """
    Recibe el dict de resultado de regresión y agrega métricas de error.

    Claves añadidas:
        mae         : Error Absoluto Promedio
        mre         : Error Relativo Promedio (%)
        rmse        : RMSE
        r2          : Coeficiente de determinación
        ortho_error : Error ortogonal promedio (mm)
        errors_abs  : array de errores absolutos individuales
    """
    xs     = result["xs"]
    ys     = result["ys"]
    y_pred = result["y_pred"]
    m      = result.get("m")
    b      = result.get("b")
    is_vert = result.get("is_vertical", False)

    # ── Error absoluto vertical ───────────────────────────────────────────────
    errors_abs = np.abs(ys - y_pred)
    mae  = float(np.mean(errors_abs))

    # ── Error relativo (evita división por cero) ──────────────────────────────
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(np.abs(ys) > 1e-10,
                       errors_abs / np.abs(ys) * 100.0,
                       0.0)
    mre = float(np.mean(rel))

    # ── RMSE ─────────────────────────────────────────────────────────────────
    rmse = float(np.sqrt(np.mean((ys - y_pred) ** 2)))

    # ── R² ───────────────────────────────────────────────────────────────────
    ss_res = np.sum((ys - y_pred) ** 2)
    ss_tot = np.sum((ys - np.mean(ys)) ** 2)
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 1.0

    # ── Error ortogonal (distancia perpendicular a la recta) ─────────────────
    if is_vert:
        x_const = result.get("x_const", 0.0)
        ortho_errors = np.abs(xs - x_const)
    elif m is not None and b is not None:
        # Distancia punto-recta: |m*xi - yi + b| / sqrt(m²+1)
        denom = np.sqrt(m ** 2 + 1.0)
        ortho_errors = np.abs(m * xs - ys + b) / denom
    else:
        ortho_errors = errors_abs

    ortho_error = float(np.mean(ortho_errors))

    result.update({
        "mae":         mae,
        "mre":         mre,
        "rmse":        rmse,
        "r2":          r2,
        "ortho_error": ortho_error,
        "errors_abs":  errors_abs,
    })
    return result


def recommend_method(comparison: Dict[str, Dict]) -> str:
    """
    Dado un dict {method_name: result_dict}, recomienda el método más adecuado.
    Las keys del dict vienen de gui.py: 'Mínimos Cuadrados', 'Theil-Sen',
    'RANSAC', 'Orthogonal'. Se usa la key del dict, no r['method'].
    """
    ransac = comparison.get("RANSAC", {})
    n_out  = ransac.get("n_outliers", 0)

    if n_out > 0:
        return "RANSAC — hay puntos atípicos detectados"

    rmses = {k: v.get("rmse", 1e9) for k, v in comparison.items()}
    best  = min(rmses, key=rmses.get)

    msgs = {
        "Mínimos Cuadrados": "Mínimos Cuadrados — datos limpios, sin ruido significativo",
        "Theil-Sen":         "Theil-Sen — ruido moderado, sin atípicos fuertes",
        "RANSAC":            "RANSAC — presencia de puntos atípicos",
        "Orthogonal":        "Orthogonal — error distribuido en ambos ejes X e Y",
    }
    return msgs.get(best, best)
