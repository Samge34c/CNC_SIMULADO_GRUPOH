"""
Módulo para cargar, validar y preparar imágenes desde disco o cámara.
"""

import cv2
import numpy as np
import os
from typing import Optional, Tuple


MAX_DISPLAY_SIZE = (1200, 900)  # píxeles máximos para visualización


def load_image(path: str) -> Tuple[np.ndarray, str]:
    """
    Carga una imagen desde disco.

    Returns:
        (imagen BGR, mensaje de estado)
    Raises:
        FileNotFoundError, ValueError
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"No se encontró el archivo: {path}")

    ext = os.path.splitext(path)[1].lower()
    if ext not in (".png", ".jpg", ".jpeg", ".bmp", ".tiff"):
        raise ValueError(f"Formato no soportado: {ext}")

    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"No se pudo leer la imagen: {path}")

    msg = f"Imagen cargada: {os.path.basename(path)}  ({img.shape[1]}×{img.shape[0]} px)"
    return img, msg


def capture_from_camera(camera_index: int = 0,
                        timeout_s: float = 5.0) -> Tuple[Optional[np.ndarray], str]:
    """
    Intenta capturar un frame desde la cámara.

    Returns:
        (imagen BGR o None, mensaje)
    """
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)  # CAP_DSHOW para Windows
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)  # fallback genérico
    if not cap.isOpened():
        return None, "No se encontró cámara. Puede cargar una imagen desde archivo."

    # Intentar leer hasta 10 frames (algunos drivers tardan en iniciar)
    img = None
    for _ in range(10):
        ret, frame = cap.read()
        if ret and frame is not None:
            img = frame
            break
    cap.release()

    if img is None:
        return None, "Se abrió la cámara pero no se pudo capturar imagen."

    return img, f"Captura desde cámara {camera_index}: {img.shape[1]}×{img.shape[0]} px"


def resize_for_display(img: np.ndarray,
                       max_w: int = MAX_DISPLAY_SIZE[0],
                       max_h: int = MAX_DISPLAY_SIZE[1]) -> Tuple[np.ndarray, float]:
    """
    Redimensiona la imagen para visualización manteniendo la relación de aspecto.

    Returns:
        (imagen redimensionada, factor de escala)
    """
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        new_w = int(w * scale)
        new_h = int(h * scale)
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return resized, scale
    return img.copy(), 1.0


def bgr_to_pil(img: np.ndarray):
    """Convierte imagen BGR (OpenCV) a PIL Image para Tkinter."""
    from PIL import Image
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)
