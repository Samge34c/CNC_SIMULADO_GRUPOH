"""
Configuración global del proyecto CNC Simulador de Regresión.
Universidad Santo Tomás – Métodos Numéricos | Grupo H – Sistemas 5A
"""

import os

# ─── Rutas del proyecto ────────────────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR     = os.path.join(BASE_DIR, "output")
OUTPUT_IMAGES  = os.path.join(OUTPUT_DIR, "images")
OUTPUT_PLOTS   = os.path.join(OUTPUT_DIR, "plots")
OUTPUT_REPORTS = os.path.join(OUTPUT_DIR, "reports")

# ─── Área de trabajo por defecto ──────────────────────────────────────────────
DEFAULT_WIDTH_MM  = 200.0   # mm
DEFAULT_HEIGHT_MM = 150.0   # mm

# ─── Detección de puntos rojos (HSV) ──────────────────────────────────────────
RED_LOWER1  = [0,   80,  80]
RED_UPPER1  = [10, 255, 255]
RED_LOWER2  = [160, 80,  80]
RED_UPPER2  = [180, 255, 255]
MIN_AREA    = 50      # px²
MAX_AREA    = 5000    # px²
MIN_DIST_PX = 15      # px mínimos entre puntos para no ser duplicado

# ─── RANSAC ───────────────────────────────────────────────────────────────────
RANSAC_ITERATIONS   = 200
RANSAC_THRESHOLD_MM = 5.0
RANSAC_MIN_INLIERS  = 2

# ─── Simulación visual CNC ────────────────────────────────────────────────────
SIM_STEP_MS  = 20     # ms entre frames de animación
SIM_SAMPLES  = 200    # puntos interpolados en la trayectoria

# ─── Interfaz gráfica ─────────────────────────────────────────────────────────
APP_TITLE  = "CNC Simulador – Regresión Lineal | Grupo H"
CANVAS_W   = 600
CANVAS_H   = 420

COLOR_BG        = "#1a1a2e"
COLOR_PANEL     = "#16213e"
COLOR_ACCENT    = "#0f3460"
COLOR_HIGHLIGHT = "#e94560"
COLOR_TEXT      = "#eaeaea"
COLOR_SUCCESS   = "#4ade80"
COLOR_WARNING   = "#fbbf24"


def ensure_output_dirs():
    """Crea las carpetas de salida si no existen."""
    for d in [OUTPUT_IMAGES, OUTPUT_PLOTS, OUTPUT_REPORTS]:
        os.makedirs(d, exist_ok=True)
