"""
Simulador visual de CNC usando Tkinter Canvas.
Anima el movimiento del cabezal dibujando la recta de regresión.
"""

import tkinter as tk
from typing import List, Tuple, Dict, Callable, Optional
from app.config import SIM_STEP_MS


class CNCSimulator:
    """
    Dibuja el área de trabajo CNC y anima el cabezal virtual.
    Se incrusta en cualquier frame de Tkinter.
    """

    PAD   = 40          # margen interno del canvas (px)
    COLOR_BG     = "#0d1117"
    COLOR_GRID   = "#21262d"
    COLOR_AXIS   = "#58a6ff"
    COLOR_POINT  = "#f0883e"
    COLOR_LINE   = "#3fb950"
    COLOR_HEAD   = "#e94560"
    COLOR_PATH   = "#388bfd"
    COLOR_TEXT   = "#c9d1d9"

    def __init__(self, parent: tk.Widget,
                 canvas_w: int = 580,
                 canvas_h: int = 400,
                 status_var: Optional[tk.StringVar] = None):
        self.canvas_w = canvas_w
        self.canvas_h = canvas_h
        self._status  = status_var

        self.canvas = tk.Canvas(parent, width=canvas_w, height=canvas_h,
                                bg=self.COLOR_BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        # Estado interno
        self._area_w = 200.0
        self._area_h = 150.0
        self._points_mm: List[Tuple[float, float]] = []
        self._waypoints: List[Tuple[float, float]] = []
        self._p_start:   Optional[Tuple[float, float]] = None
        self._p_end:     Optional[Tuple[float, float]] = None
        self._anim_id:   Optional[str] = None
        self._frame_idx: int = 0
        self._pen_down:  bool = False
        self._phase:     int  = 0      # 0=idle, 1=move to start, 2=draw
        self._head_pos:  Tuple[float, float] = (0.0, 0.0)

        self._draw_idle()

    # ── API pública ───────────────────────────────────────────────────────────
    def load(self, area_w_mm: float, area_h_mm: float,
             points_mm: List[Tuple[float, float]],
             trajectory: Dict,
             regression: Dict):
        """Carga datos y redibuja el estado estático."""
        self._stop_animation()
        self._area_w = area_w_mm
        self._area_h = area_h_mm
        self._points_mm = points_mm
        self._waypoints = trajectory.get("waypoints", [])
        self._p_start   = trajectory.get("p_start")
        self._p_end     = trajectory.get("p_end")
        self._regression = regression
        self._head_pos  = (0.0, 0.0)
        self._pen_down  = False
        self._draw_static()
        self._set_status("Listo. Presione 'Simular CNC' para iniciar.")

    def start_animation(self, on_finish: Optional[Callable] = None):
        """Inicia la animación del cabezal."""
        self._stop_animation()
        if not self._waypoints or self._p_start is None:
            self._set_status("Sin datos de trayectoria. Calcule regresión primero.")
            return
        self._on_finish = on_finish
        self._draw_static()
        self._phase = 1
        self._frame_idx = 0

        # Puntos de la fase 1: origen → p_start
        ox, oy = 0.0, 0.0
        sx, sy = self._p_start
        n_travel = max(30, int(
            ((sx-ox)**2 + (sy-oy)**2)**0.5 / max(self._area_w, self._area_h) * 80
        ))
        import numpy as np
        self._travel = [
            (ox + (sx-ox)*t, oy + (sy-oy)*t)
            for t in np.linspace(0, 1, n_travel)
        ]
        self._set_status("Moviendo al punto de inicio de la recta…")
        self._anim_id = self.canvas.after(SIM_STEP_MS, self._step)

    def stop(self):
        self._stop_animation()
        self._set_status("Simulación detenida.")

    # ── Dibujo ────────────────────────────────────────────────────────────────
    def _mm_to_canvas(self, xmm: float, ymm: float) -> Tuple[int, int]:
        """Convierte coordenadas mm → píxeles del canvas."""
        draw_w = self.canvas_w - 2 * self.PAD
        draw_h = self.canvas_h - 2 * self.PAD
        cx = int(self.PAD + xmm / self._area_w * draw_w)
        # Y invertida: y=0 abajo en CNC, pero arriba en canvas
        cy = int(self.PAD + (1.0 - ymm / self._area_h) * draw_h)
        return cx, cy

    def _draw_idle(self):
        self.canvas.delete("all")
        self.canvas.create_text(
            self.canvas_w // 2, self.canvas_h // 2,
            text="Visualizador de Trayectoria\n\nCargue puntos y calcule la regresión\npara visualizar la recta resultante.",
            fill=self.COLOR_TEXT, justify="center",
            font=("Consolas", 12)
        )

    def _draw_static(self):
        """Dibuja cuadrícula, ejes, puntos y recta (sin animación)."""
        self.canvas.delete("all")
        # Fondo
        self.canvas.create_rectangle(0, 0, self.canvas_w, self.canvas_h,
                                     fill=self.COLOR_BG, outline="")

        # Cuadrícula 10 mm
        step_mm = 10.0
        xmm = step_mm
        while xmm < self._area_w:
            x1, y1 = self._mm_to_canvas(xmm, 0)
            x2, y2 = self._mm_to_canvas(xmm, self._area_h)
            self.canvas.create_line(x1, y1, x2, y2, fill=self.COLOR_GRID, width=1)
            xmm += step_mm
        ymm = step_mm
        while ymm < self._area_h:
            x1, y1 = self._mm_to_canvas(0, ymm)
            x2, y2 = self._mm_to_canvas(self._area_w, ymm)
            self.canvas.create_line(x1, y1, x2, y2, fill=self.COLOR_GRID, width=1)
            ymm += step_mm

        # Borde del área de trabajo
        x0, y0 = self._mm_to_canvas(0, 0)
        x1, y1 = self._mm_to_canvas(self._area_w, self._area_h)
        self.canvas.create_rectangle(x0, y1, x1, y0, outline=self.COLOR_AXIS,
                                     width=2, dash=(4, 4))

        # Etiquetas de ejes
        self.canvas.create_text(self.canvas_w // 2, self.canvas_h - 8,
                                 text=f"X (mm)  [0 – {self._area_w:.0f}]",
                                 fill=self.COLOR_AXIS, font=("Consolas", 8))
        self.canvas.create_text(10, self.canvas_h // 2,
                                 text=f"Y\n(mm)", fill=self.COLOR_AXIS,
                                 font=("Consolas", 8), angle=0)

        # Recta de regresión
        if self._p_start and self._p_end:
            cx0, cy0 = self._mm_to_canvas(*self._p_start)
            cx1, cy1 = self._mm_to_canvas(*self._p_end)
            self.canvas.create_line(cx0, cy0, cx1, cy1,
                                    fill=self.COLOR_LINE, width=2, dash=(6, 3),
                                    tags="regline")

        # Puntos detectados
        r = 5
        for i, (xm, ym) in enumerate(self._points_mm):
            cx, cy = self._mm_to_canvas(xm, ym)
            self.canvas.create_oval(cx-r, cy-r, cx+r, cy+r,
                                    fill=self.COLOR_POINT, outline="white", width=1,
                                    tags="pts")
            self.canvas.create_text(cx + 8, cy - 8, text=str(i+1),
                                    fill=self.COLOR_POINT, font=("Consolas", 7))

        # Punto inicial marcado
        if self._p_start:
            sx, sy = self._mm_to_canvas(*self._p_start)
            self.canvas.create_oval(sx-6, sy-6, sx+6, sy+6,
                                    outline="#58a6ff", width=2, fill="",
                                    tags="ps")

        # Cabezal en posición inicial
        self._draw_head(0.0, 0.0)

    def _draw_head(self, xmm: float, ymm: float):
        """Dibuja el cabezal CNC en la posición dada (mm)."""
        self.canvas.delete("head")
        cx, cy = self._mm_to_canvas(xmm, ymm)
        r = 8
        color = "#ff4444" if self._pen_down else self.COLOR_HEAD
        self.canvas.create_oval(cx-r, cy-r, cx+r, cy+r,
                                fill=color, outline="white", width=2, tags="head")
        self.canvas.create_line(cx, cy-r-4, cx, cy+r+4,
                                fill=color, width=1, tags="head")
        self.canvas.create_line(cx-r-4, cy, cx+r+4, cy,
                                fill=color, width=1, tags="head")

    # ── Animación ─────────────────────────────────────────────────────────────
    def _step(self):
        if self._phase == 1:
            # Fase 1: mover al punto de inicio
            if self._frame_idx < len(self._travel):
                pos = self._travel[self._frame_idx]
                self._head_pos = pos
                self._draw_head(*pos)
                self._frame_idx += 1
                self._anim_id = self.canvas.after(SIM_STEP_MS, self._step)
            else:
                # Inicio alcanzado → comenzar trazado
                self._pen_down  = True
                self._phase     = 2
                self._frame_idx = 0
                self._draw_head(*self._p_start)
                self._set_status("Trazando recta de regresión…")
                self._anim_id = self.canvas.after(SIM_STEP_MS, self._step)

        elif self._phase == 2:
            # Fase 2: dibujar la recta
            if self._frame_idx < len(self._waypoints):
                wp = self._waypoints[self._frame_idx]
                if self._frame_idx > 0:
                    prev = self._waypoints[self._frame_idx - 1]
                    px0, py0 = self._mm_to_canvas(*prev)
                    px1, py1 = self._mm_to_canvas(*wp)
                    self.canvas.create_line(px0, py0, px1, py1,
                                            fill=self.COLOR_PATH, width=3,
                                            tags="drawn")
                self._head_pos = wp
                self._draw_head(*wp)
                self._frame_idx += 1
                self._anim_id = self.canvas.after(SIM_STEP_MS, self._step)
            else:
                # Terminar
                self._pen_down = False
                self._draw_head(*self._p_end)
                self._phase = 0
                self._set_status(
                    "Trayectoria completada ✓\n"
                    f"Trayectoria: ({self._p_start[0]:.1f},{self._p_start[1]:.1f})"
                    f" → ({self._p_end[0]:.1f},{self._p_end[1]:.1f}) mm"
                )
                if self._on_finish:
                    self._on_finish()

    def _stop_animation(self):
        if self._anim_id:
            self.canvas.after_cancel(self._anim_id)
            self._anim_id = None
        self._phase = 0

    def _set_status(self, msg: str):
        if self._status:
            self._status.set(msg)
