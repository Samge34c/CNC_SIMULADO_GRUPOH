"""
CNC Simulador — Regresión Lineal
Máquina tipo CNC para graficar funciones (modo simulación en PC)

Universidad Santo Tomás – Métodos Numéricos
Grupo H – Sistemas 5A

Ejecución:
    python main.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.config import ensure_output_dirs


def main():
    ensure_output_dirs()

    try:
        import tkinter
    except ImportError:
        print("ERROR: Tkinter no disponible. En Windows viene incluido con Python.")
        sys.exit(1)
    try:
        import cv2
    except ImportError:
        print("ERROR: OpenCV no instalado.  pip install opencv-python")
        sys.exit(1)
    try:
        import numpy
    except ImportError:
        print("ERROR: NumPy no instalado.   pip install numpy")
        sys.exit(1)
    try:
        import matplotlib
    except ImportError:
        print("ERROR: Matplotlib no instalado.  pip install matplotlib")
        sys.exit(1)
    try:
        from PIL import Image
    except ImportError:
        print("ERROR: Pillow no instalado.  pip install Pillow")
        sys.exit(1)

    from app.gui import App
    App().mainloop()


if __name__ == "__main__":
    main()
