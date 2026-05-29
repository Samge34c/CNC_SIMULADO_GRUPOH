"""
Interfaz gráfica principal del CNC Simulador de Regresión.
Universidad Santo Tomás – Métodos Numéricos | Grupo H – Sistemas 5A
"""

import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from PIL import Image, ImageTk

from app.config import (
    DEFAULT_WIDTH_MM, DEFAULT_HEIGHT_MM, APP_TITLE,
    CANVAS_W, CANVAS_H, ensure_output_dirs,
    COLOR_BG, COLOR_PANEL, COLOR_ACCENT, COLOR_HIGHLIGHT,
    COLOR_TEXT, COLOR_SUCCESS, COLOR_WARNING,
)
from vision.image_loader      import load_image, capture_from_camera, resize_for_display, bgr_to_pil
from vision.point_detector    import detect_red_points
from vision.calibration       import pixels_to_mm
from regression.linear_regression    import least_squares
from regression.theil_sen            import theil_sen
from regression.ransac_regression    import ransac
from regression.orthogonal_regression import orthogonal
from regression.error_analysis       import compute_errors, recommend_method
from cnc.trajectory    import compute_trajectory
from cnc.cnc_simulator import CNCSimulator
from utils.file_utils  import (get_image_output_path, get_plot_output_path,
                                get_report_output_path, save_report, get_timestamp)


# ── Estilos ───────────────────────────────────────────────────────────────────
FONT_TITLE = ("Consolas", 11, "bold")
FONT_LABEL = ("Consolas", 9)
FONT_BTN   = ("Consolas", 9, "bold")

BTN_CFG = dict(
    font=FONT_BTN,
    bg=COLOR_ACCENT, fg=COLOR_TEXT,
    activebackground=COLOR_HIGHLIGHT, activeforeground="white",
    relief="flat", padx=6, pady=3, cursor="hand2",
)
BTN_ACCENT = {**BTN_CFG, "bg": COLOR_HIGHLIGHT, "activebackground": COLOR_ACCENT}


class App(tk.Tk):
    """Ventana principal de la aplicación."""

    def __init__(self):
        super().__init__()
        ensure_output_dirs()
        self.title(APP_TITLE)
        self.configure(bg=COLOR_BG)
        self.resizable(True, True)

        # Estado interno
        self._img_bgr:           np.ndarray | None = None
        self._img_proc:          np.ndarray | None = None
        self._img_w:             int   = 1
        self._img_h:             int   = 1
        self._points_px:         list  = []
        self._points_mm:         list  = []
        self._regression:        dict  = {}
        self._trajectory:        dict  = {}
        self._comparison:        dict  = {}
        self._manual_mode:       bool  = False
        self._manual_points:     list  = []
        self._img_display_scale: float = 1.0

        # Variables Tkinter
        self.var_width_mm   = tk.DoubleVar(value=DEFAULT_WIDTH_MM)
        self.var_height_mm  = tk.DoubleVar(value=DEFAULT_HEIGHT_MM)
        self.var_min_area   = tk.IntVar(value=50)
        self.var_max_area   = tk.IntVar(value=5000)
        self.var_invert_y   = tk.BooleanVar(value=True)
        self.var_method     = tk.StringVar(value="Mínimos Cuadrados")
        self.var_status     = tk.StringVar(value="Bienvenido. Cargue una imagen para comenzar.")
        self.var_sim_status = tk.StringVar(value="Visualización de trayectoria. Calcule la regresión y presione 'Visualizar trayectoria'.")

        self._build_ui()

    # ─────────────────────────────────────────────────────────────────────────
    # Construcción de la UI
    # ─────────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        # Cabecera
        hdr = tk.Frame(self, bg=COLOR_HIGHLIGHT, height=36)
        hdr.pack(fill="x")
        tk.Label(hdr, text="  ⚙  CNC Simulador — Regresión Lineal  |  Grupo H",
                 font=("Consolas", 12, "bold"),
                 bg=COLOR_HIGHLIGHT, fg="white").pack(side="left", padx=10, pady=6)

        # 3 columnas
        main = tk.Frame(self, bg=COLOR_BG)
        main.pack(fill="both", expand=True, padx=6, pady=4)

        left = tk.Frame(main, bg=COLOR_PANEL, width=230)
        left.pack(side="left", fill="y", padx=(0, 4))
        left.pack_propagate(False)
        self._build_controls(left)

        center = tk.Frame(main, bg=COLOR_BG)
        center.pack(side="left", fill="both", expand=True)
        self._build_center(center)

        right = tk.Frame(main, bg=COLOR_PANEL, width=280)
        right.pack(side="left", fill="y", padx=(4, 0))
        right.pack_propagate(False)
        self._build_results(right)

        # Barra de estado
        sb = tk.Frame(self, bg=COLOR_ACCENT, height=26)
        sb.pack(fill="x", side="bottom")
        tk.Label(sb, textvariable=self.var_status,
                 bg=COLOR_ACCENT, fg=COLOR_TEXT,
                 font=("Consolas", 8), anchor="w").pack(
            side="left", padx=10, fill="x", expand=True)

    def _lbl(self, parent, text, **kw):
        return tk.Label(parent, text=text, bg=COLOR_PANEL, fg=COLOR_TEXT,
                        font=FONT_LABEL, **kw)

    def _section(self, parent, title):
        f = tk.Frame(parent, bg=COLOR_PANEL)
        f.pack(fill="x", padx=6, pady=(8, 2))
        tk.Label(f, text=f"▸ {title}", bg=COLOR_PANEL,
                 fg=COLOR_HIGHLIGHT, font=FONT_TITLE).pack(anchor="w")
        tk.Frame(parent, bg=COLOR_ACCENT, height=1).pack(fill="x", padx=6, pady=1)
        return f

    def _btn(self, parent, text, cmd, accent=False, **kw):
        cfg = BTN_ACCENT if accent else BTN_CFG
        b = tk.Button(parent, text=text, command=cmd, **cfg, **kw)
        b.pack(fill="x", padx=8, pady=2)
        return b

    # ── Panel izquierdo ───────────────────────────────────────────────────────
    def _build_controls(self, parent):
        tk.Label(parent, text="CONTROLES", bg=COLOR_PANEL,
                 fg=COLOR_HIGHLIGHT, font=FONT_TITLE).pack(pady=(8, 2))

        # — Imagen —
        self._section(parent, "Imagen")
        self._btn(parent, "📂 Cargar imagen",          self.load_image)
        self._btn(parent, "📷 Capturar desde cámara", self.capture_camera)

        # — Área de trabajo —
        self._section(parent, "Área de trabajo (mm)")
        row = tk.Frame(parent, bg=COLOR_PANEL)
        row.pack(fill="x", padx=8, pady=2)
        self._lbl(row, "Ancho:").grid(row=0, column=0, sticky="w")
        tk.Entry(row, textvariable=self.var_width_mm, width=7,
                 bg=COLOR_ACCENT, fg=COLOR_TEXT, insertbackground=COLOR_TEXT,
                 font=FONT_LABEL).grid(row=0, column=1, padx=4)
        self._lbl(row, "Alto:").grid(row=1, column=0, sticky="w")
        tk.Entry(row, textvariable=self.var_height_mm, width=7,
                 bg=COLOR_ACCENT, fg=COLOR_TEXT, insertbackground=COLOR_TEXT,
                 font=FONT_LABEL).grid(row=1, column=1, padx=4)

        tk.Checkbutton(parent, text="Invertir eje Y",
                       variable=self.var_invert_y,
                       bg=COLOR_PANEL, fg=COLOR_TEXT, selectcolor=COLOR_ACCENT,
                       activebackground=COLOR_PANEL,
                       font=FONT_LABEL).pack(anchor="w", padx=8)

        # — Filtros —
        self._section(parent, "Filtro área puntos (px²)")
        row2 = tk.Frame(parent, bg=COLOR_PANEL)
        row2.pack(fill="x", padx=8)
        self._lbl(row2, "Min:").grid(row=0, column=0, sticky="w")
        tk.Entry(row2, textvariable=self.var_min_area, width=6,
                 bg=COLOR_ACCENT, fg=COLOR_TEXT, insertbackground=COLOR_TEXT,
                 font=FONT_LABEL).grid(row=0, column=1, padx=4)
        self._lbl(row2, "Max:").grid(row=1, column=0, sticky="w")
        tk.Entry(row2, textvariable=self.var_max_area, width=6,
                 bg=COLOR_ACCENT, fg=COLOR_TEXT, insertbackground=COLOR_TEXT,
                 font=FONT_LABEL).grid(row=1, column=1, padx=4)

        # — Detección —
        self._section(parent, "Detección de puntos")
        self._btn(parent, "🔍 Detectar puntos rojos", self.detect_points, accent=True)
        self._btn(parent, "✏️  Modo manual (clic)",    self.toggle_manual)
        self._btn(parent, "🗑️  Limpiar puntos",         self.clear_points)

        # — Regresión —
        self._section(parent, "Método de regresión")
        for m in ["Mínimos Cuadrados", "Theil-Sen", "RANSAC", "Orthogonal"]:
            tk.Radiobutton(parent, text=m, value=m,
                           variable=self.var_method,
                           bg=COLOR_PANEL, fg=COLOR_TEXT,
                           selectcolor=COLOR_ACCENT,
                           activebackground=COLOR_PANEL,
                           font=FONT_LABEL).pack(anchor="w", padx=12)

        self._btn(parent, "📐 Calcular regresión",  self.calc_regression, accent=True)
        self._btn(parent, "⚖️  Comparar todos",      self.compare_all)
        self._btn(parent, "📊 Generar gráfica",      self.generate_plot)

        # — Visualización —
        self._section(parent, "Visualización")
        self._btn(parent, "📍 Visualizar trayectoria",   self.simulate_cnc, accent=True)
        self._btn(parent, "📄 Guardar reporte",          self.save_report)

        tk.Frame(parent, bg=COLOR_PANEL).pack(expand=True)
        self._btn(parent, "✖  Salir", self.quit)

    # ── Panel central ─────────────────────────────────────────────────────────
    def _build_center(self, parent):
        nb = ttk.Notebook(parent)
        style = ttk.Style()
        style.theme_use("default")
        style.configure("TNotebook",     background=COLOR_BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=COLOR_ACCENT,
                        foreground=COLOR_TEXT, font=FONT_LABEL, padding=[8, 4])
        style.map("TNotebook.Tab",
                  background=[("selected", COLOR_HIGHLIGHT)],
                  foreground=[("selected", "white")])
        nb.pack(fill="both", expand=True)

        # Tab Imagen
        tab_img = tk.Frame(nb, bg=COLOR_BG)
        nb.add(tab_img, text="  Imagen  ")
        self._img_canvas = tk.Canvas(tab_img, bg="#0d1117", highlightthickness=0)
        self._img_canvas.pack(fill="both", expand=True)
        self._img_canvas.bind("<Button-1>", self._on_canvas_click)
        self._img_canvas.bind("<Button-3>", self._on_canvas_rclick)
        self._lbl(tab_img,
                  "Clic izquierdo: añadir punto manual  |  Clic derecho: quitar último  (requiere modo manual)",
                  anchor="w").pack(fill="x", padx=6, pady=2)

        # Tab Trayectoria
        tab_sim = tk.Frame(nb, bg=COLOR_BG)
        nb.add(tab_sim, text="  Trayectoria  ")
        self._simulator = CNCSimulator(tab_sim, canvas_w=CANVAS_W,
                                       canvas_h=CANVAS_H,
                                       status_var=self.var_sim_status)
        tk.Label(tab_sim, textvariable=self.var_sim_status,
                 bg=COLOR_BG, fg=COLOR_SUCCESS,
                 font=("Consolas", 9), wraplength=580,
                 justify="left").pack(fill="x", padx=8, pady=4)

        # Tab Gráfica
        tab_plot = tk.Frame(nb, bg=COLOR_BG)
        nb.add(tab_plot, text="  Gráfica  ")
        self._plot_frame = tab_plot
        self._plot_canvas_widget = None

        # Tab Comparación
        tab_cmp = tk.Frame(nb, bg=COLOR_BG)
        nb.add(tab_cmp, text="  Comparación  ")
        self._cmp_text = tk.Text(tab_cmp, bg="#0d1117", fg=COLOR_TEXT,
                                 font=("Consolas", 8), state="disabled",
                                 relief="flat", wrap="none")
        sb = tk.Scrollbar(tab_cmp, command=self._cmp_text.yview)
        self._cmp_text.config(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self._cmp_text.pack(fill="both", expand=True)

        self._nb = nb

    # ── Panel derecho ─────────────────────────────────────────────────────────
    def _build_results(self, parent):
        tk.Label(parent, text="RESULTADOS", bg=COLOR_PANEL,
                 fg=COLOR_HIGHLIGHT, font=FONT_TITLE).pack(pady=(8, 2))

        self._results_text = tk.Text(
            parent, bg="#0d1117", fg=COLOR_TEXT,
            font=("Consolas", 8), state="disabled",
            relief="flat", wrap="word", height=40,
        )
        sb = tk.Scrollbar(parent, command=self._results_text.yview)
        self._results_text.config(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self._results_text.pack(fill="both", expand=True, padx=4, pady=4)

        self._append_result("Sistema iniciado.\n"
                            "Grupo H – Sistemas 5A\n"
                            "Modo simulación: SÍ\n"
                            "CNC física: NO detectada\n")

    # ─────────────────────────────────────────────────────────────────────────
    # Acciones de imagen
    # ─────────────────────────────────────────────────────────────────────────
    def load_image(self):
        path = filedialog.askopenfilename(
            title="Seleccionar imagen",
            filetypes=[("Imágenes", "*.png *.jpg *.jpeg *.bmp *.tiff"),
                       ("Todos",    "*.*")]
        )
        if not path:
            return
        try:
            img, msg = load_image(path)
            self._set_image(img)
            self.var_status.set(msg)
            self._append_result(f"Imagen: {os.path.basename(path)}\n"
                                f"  {img.shape[1]}×{img.shape[0]} px\n")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def capture_camera(self):
        self.var_status.set("Abriendo cámara…")
        self.update()
        img, msg = capture_from_camera()
        self.var_status.set(msg)
        if img is not None:
            self._set_image(img)
            self._append_result(f"Captura cámara: {img.shape[1]}×{img.shape[0]} px\n")
        else:
            self._append_result(f"Cámara: {msg}\n")

    def _set_image(self, img_bgr: np.ndarray):
        self._img_bgr   = img_bgr
        self._img_h, self._img_w = img_bgr.shape[:2]
        self._points_px  = []
        self._manual_points = []
        self._points_mm  = []
        self._img_proc   = None
        self._refresh_canvas(img_bgr)

    def _refresh_canvas(self, img_bgr: np.ndarray):
        disp, scale = resize_for_display(
            img_bgr,
            self._img_canvas.winfo_width()  or CANVAS_W,
            self._img_canvas.winfo_height() or CANVAS_H,
        )
        self._img_display_scale = scale
        pil_img = bgr_to_pil(disp)
        self._tk_img = ImageTk.PhotoImage(pil_img)
        self._img_canvas.config(width=disp.shape[1], height=disp.shape[0])
        self._img_canvas.delete("all")
        self._img_canvas.create_image(0, 0, anchor="nw", image=self._tk_img)

    # ─────────────────────────────────────────────────────────────────────────
    # Detección de puntos
    # ─────────────────────────────────────────────────────────────────────────
    def detect_points(self):
        if self._img_bgr is None:
            messagebox.showwarning("Aviso", "Cargue una imagen primero.")
            return
        try:
            pts, img_proc = detect_red_points(
                self._img_bgr,
                min_area=self.var_min_area.get(),
                max_area=self.var_max_area.get(),
            )
        except Exception as e:
            messagebox.showerror("Error en detección", str(e))
            return

        if len(pts) < 2:
            messagebox.showwarning(
                "Pocos puntos",
                f"Solo se detectaron {len(pts)} punto(s). "
                "Ajuste el filtro de área o use el modo manual.")
            if len(pts) == 0:
                self._append_result("Detección: 0 puntos. Active modo manual.\n")
                return

        self._points_px = pts
        self._img_proc  = img_proc
        self._convert_to_mm()
        self._refresh_canvas(img_proc)
        self.var_status.set(f"Detectados {len(pts)} punto(s) rojos.")
        self._append_result(self._format_points_text())
        cv2.imwrite(get_image_output_path(), img_proc)

    def _convert_to_mm(self):
        pts = self._points_px + self._manual_points
        if not pts:
            return
        self._points_mm = pixels_to_mm(
            pts,
            self._img_w, self._img_h,
            self.var_width_mm.get(),
            self.var_height_mm.get(),
            invert_y=self.var_invert_y.get(),
        )

    def _format_points_text(self) -> str:
        lines = [f"Puntos detectados: {len(self._points_px)}\n"]
        for i, (px, py) in enumerate(self._points_px):
            mm = self._points_mm[i] if i < len(self._points_mm) else ("?", "?")
            lines.append(f"  P{i+1}: ({px},{py})px → ({mm[0]:.1f},{mm[1]:.1f})mm\n")
        return "".join(lines)

    # ── Modo manual ───────────────────────────────────────────────────────────
    def toggle_manual(self):
        self._manual_mode = not self._manual_mode
        estado = "ACTIVO" if self._manual_mode else "desactivado"
        self.var_status.set(f"Modo manual: {estado}")
        if self._manual_mode:
            self._append_result("Modo manual activado. Haga clic sobre la imagen.\n")

    def _on_canvas_click(self, event):
        if not self._manual_mode or self._img_bgr is None:
            return
        s = self._img_display_scale
        xo = max(0, min(int(event.x / s), self._img_w - 1))
        yo = max(0, min(int(event.y / s), self._img_h - 1))
        self._manual_points.append((xo, yo))
        self._redraw_manual_points()
        self._convert_to_mm()
        n = len(self._points_px) + len(self._manual_points)
        self.var_status.set(f"Punto manual añadido. Total: {n}")

    def _on_canvas_rclick(self, event):
        if not self._manual_mode or not self._manual_points:
            return
        self._manual_points.pop()
        self._redraw_manual_points()
        self._convert_to_mm()
        self.var_status.set("Último punto manual eliminado.")

    def _redraw_manual_points(self):
        base = self._img_proc if self._img_proc is not None else self._img_bgr
        if base is None:
            return
        img_copy = base.copy()
        for i, (px, py) in enumerate(self._manual_points):
            cv2.circle(img_copy, (px, py), 14, (255, 100, 0), 2)
            cv2.circle(img_copy, (px, py),  3, (255, 100, 0), -1)
            cv2.putText(img_copy, f"M{i+1}", (px+16, py-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 0), 2)
        self._refresh_canvas(img_copy)

    def clear_points(self):
        self._points_px    = []
        self._manual_points = []
        self._points_mm    = []
        self._img_proc     = None
        if self._img_bgr is not None:
            self._refresh_canvas(self._img_bgr)
        self.var_status.set("Puntos eliminados.")
        self._append_result("Puntos eliminados.\n")

    # ─────────────────────────────────────────────────────────────────────────
    # Regresión
    # ─────────────────────────────────────────────────────────────────────────
    def _get_points(self):
        if not self._points_mm:
            self._convert_to_mm()
        return self._points_mm

    def calc_regression(self):
        pts = self._get_points()
        if len(pts) < 2:
            messagebox.showwarning("Aviso",
                "Necesita al menos 2 puntos. Detecte o añada puntos primero.")
            return
        try:
            r = self._run_method(self.var_method.get(), pts)
            r = compute_errors(r)
            self._regression = r
            self._trajectory = compute_trajectory(
                r, self.var_width_mm.get(), self.var_height_mm.get())
            self._show_result(r)
            self.var_status.set(
                f"Regresión '{r['method']}': {r['equation']}")
        except Exception as e:
            messagebox.showerror("Error en regresión", str(e))

    def _run_method(self, name: str, pts: list) -> dict:
        if name == "Theil-Sen":
            return theil_sen(pts)
        elif name == "RANSAC":
            return ransac(pts)
        elif name == "Orthogonal":
            return orthogonal(pts)
        return least_squares(pts)

    def compare_all(self):
        pts = self._get_points()
        if len(pts) < 2:
            messagebox.showwarning("Aviso", "Necesita al menos 2 puntos.")
            return
        try:
            fns = {
                "Mínimos Cuadrados": least_squares,
                "Theil-Sen":        theil_sen,
                "RANSAC":           ransac,
                "Orthogonal":       orthogonal,
            }
            self._comparison = {}
            for name, fn in fns.items():
                r = compute_errors(fn(pts))
                self._comparison[name] = r

            recom = recommend_method(self._comparison)
            self._show_comparison(self._comparison, recom)

            # Usar OLS como activo por defecto
            self._regression = self._comparison["Mínimos Cuadrados"]
            self._trajectory = compute_trajectory(
                self._regression,
                self.var_width_mm.get(), self.var_height_mm.get())
            self.var_status.set(f"Comparación lista. Recomendado: {recom}")
        except Exception as e:
            messagebox.showerror("Error comparando", str(e))

    def _show_result(self, r: dict):
        is_v = r.get("is_vertical", False)
        lines = [
            f"Método: {r['method']}",
            f"Ecuación: {r['equation']}",
        ]
        if not is_v:
            lines += [
                f"Pendiente m  = {r['m']:.6f}",
                f"Intercepto b = {r['b']:.6f}",
            ]
        lines += [
            "",
            "─── Errores ───",
            f"MAE    = {r['mae']:.4f} mm",
            f"MRE    = {r['mre']:.2f} %",
            f"RMSE   = {r['rmse']:.4f} mm",
            f"R²     = {r['r2']:.6f}",
            f"E_ort  = {r['ortho_error']:.4f} mm",
        ]
        if r.get("n_outliers") is not None:
            lines += [f"Inliers  = {r.get('n_inliers','?')}",
                      f"Outliers = {r.get('n_outliers','?')}"]
        if self._trajectory.get("is_valid"):
            t = self._trajectory
            lines += ["", "─── Trayectoria ───",
                      f"Inicio: {t['p_start']}",
                      f"Final : {t['p_end']}"]
        self._set_results("\n".join(lines) + "\n")

    def _show_comparison(self, comp: dict, recom: str):
        header = (f"{'Método':<22} {'Ecuación':<30} "
                  f"{'RMSE':>8} {'MAE':>8} {'R²':>8} {'E_ort':>8}\n")
        sep  = "─" * 88 + "\n"
        rows = [header, sep]
        for r in comp.values():
            eq = r["equation"][:28]
            rows.append(
                f"{r['method'][:22]:<22} {eq:<30} "
                f"{r['rmse']:>8.4f} {r['mae']:>8.4f} "
                f"{r['r2']:>8.4f} {r['ortho_error']:>8.4f}\n"
            )
        rows += [sep, f"Recomendado: {recom}\n"]
        content = "".join(rows)

        self._cmp_text.config(state="normal")
        self._cmp_text.delete("1.0", "end")
        self._cmp_text.insert("end", content)
        self._cmp_text.config(state="disabled")
        self._nb.select(3)
        self._set_results(content)

    # ─────────────────────────────────────────────────────────────────────────
    # Gráfica
    # ─────────────────────────────────────────────────────────────────────────
    def generate_plot(self):
        if not self._regression:
            messagebox.showwarning("Aviso", "Calcule la regresión primero.")
            return
        try:
            fig = self._build_figure(self._regression, self._comparison)
            if self._plot_canvas_widget:
                self._plot_canvas_widget.get_tk_widget().destroy()
            canvas_mpl = FigureCanvasTkAgg(fig, master=self._plot_frame)
            canvas_mpl.draw()
            canvas_mpl.get_tk_widget().pack(fill="both", expand=True)
            self._plot_canvas_widget = canvas_mpl
            self._nb.select(2)
            out = get_plot_output_path()
            fig.savefig(out, dpi=120, bbox_inches="tight")
            self.var_status.set(f"Gráfica guardada: {out}")
            plt.close(fig)
        except Exception as e:
            messagebox.showerror("Error gráfica", str(e))

    def _build_figure(self, reg: dict, comp: dict) -> plt.Figure:
        plt.style.use("dark_background")
        fig, ax = plt.subplots(figsize=(7, 5))
        dark = "#0d1117"
        fig.patch.set_facecolor(dark)
        ax.set_facecolor(dark)

        xs = reg["xs"]
        ys = reg["ys"]
        inliers  = reg.get("inliers",  list(range(len(xs))))
        outliers = reg.get("outliers", [])

        ax.scatter([xs[i] for i in inliers],  [ys[i] for i in inliers],
                   color="#f0883e", s=80, zorder=5, label="Puntos inliers")
        if outliers:
            ax.scatter([xs[i] for i in outliers], [ys[i] for i in outliers],
                       color="#ff4444", s=80, marker="x", zorder=5,
                       label="Outliers (RANSAC)")

        # El dict de comp usa las keys de gui ("Mínimos Cuadrados", etc.)
        # pero r['method'] tiene el nombre interno ("Mínimos Cuadrados (OLS)", etc.)
        # Se cubren ambos para no depender del orden de iteración.
        colors = {
            "Mínimos Cuadrados":       "#58a6ff",
            "Mínimos Cuadrados (OLS)": "#58a6ff",
            "Theil-Sen":               "#3fb950",
            "RANSAC":                  "#e94560",
            "Orthogonal":              "#d2a8ff",
            "Orthogonal (SVD)":        "#d2a8ff",
        }
        x_plot = np.linspace(xs.min(), xs.max(), 200)

        if comp:
            # Iterar sobre (key_gui, result) para usar la key correcta en el color
            for key_gui, r in comp.items():
                color = colors.get(key_gui, colors.get(r["method"], "white"))
                if r.get("is_vertical"):
                    ax.axvline(r["x_const"],
                               color=color,
                               linestyle="--", linewidth=1.2,
                               label=key_gui)
                else:
                    ax.plot(x_plot, r["m"] * x_plot + r["b"],
                            color=color,
                            linewidth=1.5, linestyle="--",
                            label=key_gui)
        else:
            if reg.get("is_vertical"):
                ax.axvline(reg["x_const"], color="#58a6ff", linewidth=2,
                           label=reg["equation"])
            else:
                ax.plot(x_plot, reg["m"] * x_plot + reg["b"],
                        color="#58a6ff", linewidth=2, label=reg["equation"])

        w = self.var_width_mm.get()
        h = self.var_height_mm.get()
        ax.add_patch(plt.Rectangle((0, 0), w, h, fill=False,
                                   edgecolor="#30363d", linestyle=":", linewidth=1))

        ax.set_xlabel("X (mm)", color="#c9d1d9")
        ax.set_ylabel("Y (mm)", color="#c9d1d9")
        ax.set_title("Regresión lineal en coordenadas reales CNC",
                     color="#c9d1d9", fontsize=10)
        ax.legend(fontsize=7, facecolor="#161b22", labelcolor="#c9d1d9", framealpha=0.8)
        ax.tick_params(colors="#c9d1d9")
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")

        ax.text(0.02, 0.97,
                f"Activo: {reg['equation']}\n"
                f"RMSE={reg.get('rmse',0):.3f}  R²={reg.get('r2',0):.4f}",
                transform=ax.transAxes, fontsize=7, color="#c9d1d9",
                verticalalignment="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#161b22",
                          alpha=0.8, edgecolor="#30363d"))
        fig.tight_layout()
        return fig

    # ─────────────────────────────────────────────────────────────────────────
    # Simulación CNC
    # ─────────────────────────────────────────────────────────────────────────
    def simulate_cnc(self):
        if not self._regression:
            messagebox.showwarning("Aviso", "Calcule la regresión primero.")
            return
        if not self._trajectory.get("is_valid"):
            messagebox.showwarning("Aviso",
                "La trayectoria no es válida. Verifique la recta y el área de trabajo.")
            return
        self._simulator.load(
            area_w_mm  = self.var_width_mm.get(),
            area_h_mm  = self.var_height_mm.get(),
            points_mm  = self._points_mm,
            trajectory = self._trajectory,
            regression = self._regression,
        )
        self._nb.select(1)
        self._simulator.start_animation(
            on_finish=lambda: self.var_status.set("✅ Trayectoria visualizada.")
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Reporte
    # ─────────────────────────────────────────────────────────────────────────
    def save_report(self):
        if not self._regression:
            messagebox.showwarning("Aviso", "No hay resultados para guardar.")
            return
        r   = self._regression
        t   = self._trajectory
        pts = self._points_mm
        lines = [
            "=" * 60,
            "  REPORTE CNC SIMULADOR — Regresión Lineal",
            "  Universidad Santo Tomás | Grupo H – Sistemas 5A",
            "=" * 60,
            f"Fecha y hora : {get_timestamp()}",
            f"Área trabajo : {self.var_width_mm.get()} mm × {self.var_height_mm.get()} mm",
            "",
            f"── Puntos detectados ({len(pts)}) ──",
        ]
        for i, (xm, ym) in enumerate(pts):
            lines.append(f"  P{i+1}: ({xm:.3f}, {ym:.3f}) mm")
        lines += [
            "",
            f"── Regresión ({r['method']}) ──",
            f"  Ecuación  : {r['equation']}",
        ]
        if not r.get("is_vertical"):
            lines += [f"  Pendiente : {r['m']:.6f}",
                      f"  Intercepto: {r['b']:.6f}"]
        lines += [
            "",
            "── Errores ──",
            f"  MAE    : {r.get('mae',0):.4f} mm",
            f"  MRE    : {r.get('mre',0):.2f} %",
            f"  RMSE   : {r.get('rmse',0):.4f} mm",
            f"  R²     : {r.get('r2',0):.6f}",
            f"  E_ort  : {r.get('ortho_error',0):.4f} mm",
        ]
        if t.get("is_valid"):
            lines += ["", "── Trayectoria ──",
                      f"  Inicio : {t['p_start']}",
                      f"  Final  : {t['p_end']}"]
        if self._comparison:
            lines += ["", "── Comparación de métodos ──"]
            for cr in self._comparison.values():
                lines.append(
                    f"  {cr['method']:<22}: RMSE={cr.get('rmse',0):.4f}  "
                    f"R²={cr.get('r2',0):.4f}  MAE={cr.get('mae',0):.4f}")
            lines.append(f"  Recomendado: {recommend_method(self._comparison)}")
        lines += ["", "=" * 60, "Fin del reporte.", "=" * 60]

        path = save_report("\n".join(lines))
        messagebox.showinfo("Reporte guardado", f"Reporte guardado en:\n{path}")
        self.var_status.set(f"Reporte guardado: {path}")

    # ─────────────────────────────────────────────────────────────────────────
    # Utilidades GUI
    # ─────────────────────────────────────────────────────────────────────────
    def _append_result(self, text: str):
        self._results_text.config(state="normal")
        self._results_text.insert("end", text + "\n")
        self._results_text.see("end")
        self._results_text.config(state="disabled")

    def _set_results(self, text: str):
        self._results_text.config(state="normal")
        self._results_text.delete("1.0", "end")
        self._results_text.insert("end", text)
        self._results_text.config(state="disabled")
