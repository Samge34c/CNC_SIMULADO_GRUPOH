# CNC Simulador — Regresión Lineal

**Universidad Santo Tomás – Métodos Numéricos | Grupo H – Sistemas 5A**

---

## Descripción

Aplicación de escritorio en Python para detectar puntos desde una imagen,
aplicar métodos de regresión lineal y visualizar la recta resultante.

El contexto académico es una máquina tipo CNC, pero esta versión opera
completamente como simulación en PC: no requiere CNC física, cámara ni
conexión de hardware.

---

## Estructura del proyecto

```
cnc_regresion_simulador/
├── main.py
├── requirements.txt
├── README.md
│
├── app/
│   ├── config.py          # Constantes y rutas
│   └── gui.py             # Interfaz gráfica Tkinter
│
├── vision/
│   ├── image_loader.py    # Carga de imágenes y captura de cámara
│   ├── point_detector.py  # Detección de puntos rojos (HSV)
│   └── calibration.py     # Conversión píxeles → milímetros
│
├── regression/
│   ├── linear_regression.py      # Mínimos cuadrados (OLS)
│   ├── theil_sen.py              # Theil-Sen
│   ├── ransac_regression.py      # RANSAC
│   ├── orthogonal_regression.py  # Regresión ortogonal (SVD)
│   └── error_analysis.py         # MAE, MRE, RMSE, R², error ortogonal
│
├── cnc/
│   ├── trajectory.py      # Cálculo de trayectoria en el área de trabajo
│   └── cnc_simulator.py   # Visualizador animado de la recta
│
├── utils/
│   └── file_utils.py      # Rutas y guardado de archivos
│
└── output/
    ├── images/            # Imagen procesada con puntos marcados
    ├── plots/             # Gráfica de regresión (PNG)
    └── reports/           # Reporte en texto plano
```

---

## Instalación

### Requisitos
- Python 3.11 o superior (Windows)
- pip

### Pasos

```bash
cd cnc_regresion_simulador
pip install -r requirements.txt
```

---

## Ejecución

```bash
python main.py
```

---

## Flujo de uso

### 1. Cargar imagen
- Presionar **"📂 Cargar imagen"** y seleccionar un archivo PNG, JPG o JPEG.
- La imagen debe mostrar puntos rojos marcados sobre una superficie clara.

### 2. Detectar puntos
- Presionar **"🔍 Detectar puntos rojos"**.
- El programa usa OpenCV (espacio HSV) para encontrar los puntos automáticamente.
- Si la detección falla, ajuste los filtros de **Área mínima / máxima**.

### 3. Modo manual (si la detección falla)
- Activar **"✏️ Modo manual"**.
- Hacer **clic izquierdo** sobre la imagen para agregar puntos.
- Hacer **clic derecho** para quitar el último punto añadido.
- Desactivar el modo cuando termine.

### 4. Calcular regresión
- Seleccionar el método en el panel (Mínimos Cuadrados, Theil-Sen, RANSAC u Orthogonal).
- Presionar **"📐 Calcular regresión"**.
- Los resultados aparecen en el panel derecho.

### 5. Comparar todos los métodos
- Presionar **"⚖️ Comparar todos"**.
- Se ejecutan los 4 métodos y se muestra una tabla comparativa.
- El sistema recomienda el más adecuado según los datos.

### 6. Generar gráfica
- Presionar **"📊 Generar gráfica"**.
- La gráfica se abre en la pestaña **Gráfica** y se guarda en `output/plots/`.

### 7. Visualizar trayectoria
- Presionar **"📍 Visualizar trayectoria"**.
- Se anima el recorrido de la recta de regresión dentro del área de trabajo.
- Esto representa cómo se movería el cabezal de una CNC al trazar la recta.

### 8. Guardar reporte
- Presionar **"📄 Guardar reporte"**.
- Se genera un archivo `.txt` en `output/reports/` con los resultados completos.

---

## Métodos de regresión

| Método | Cuándo usarlo |
|---|---|
| Mínimos Cuadrados (OLS) | Datos limpios, sin ruido ni atípicos |
| Theil-Sen | Ruido moderado, sin atípicos fuertes |
| RANSAC | Presencia de puntos atípicos (outliers) |
| Orthogonal (SVD) | Error distribuido en ambos ejes X e Y |

---

## Errores calculados

| Métrica | Fórmula | Significado |
|---|---|---|
| MAE | mean(\|yi − ŷi\|) | Error absoluto promedio |
| MRE | mean(\|yi − ŷi\| / \|yi\|) × 100 % | Error relativo promedio |
| RMSE | √mean((yi − ŷi)²) | Error cuadrático medio |
| R² | 1 − SS_res / SS_tot | Bondad del ajuste (1 = perfecto) |
| E_ort | dist. perpendicular punto-recta | Error ortogonal promedio |

---

## Manejo de casos especiales

- **Menos de 2 puntos:** el programa avisa y no calcula.
- **Recta vertical (todos los X iguales):** todos los métodos la detectan y muestran `x = c` en lugar de romperse.
- **Cámara no disponible:** muestra mensaje y continúa; puede cargar imagen desde archivo.
- **Gráfica sin regresión previa:** el programa avisa y no intenta graficar.

---

## Cómo explicar el proyecto en sustentación

1. **Visión artificial:** OpenCV convierte la imagen a espacio HSV para detectar los contornos rojos. Los centroides de los contornos son los puntos de entrada.
2. **Calibración:** conversión lineal píxel → mm usando el tamaño real conocido del área.
3. **Regresión:** se implementan 4 métodos manualmente con NumPy. RANSAC descarta outliers, Theil-Sen usa medianas, Orthogonal minimiza distancia perpendicular.
4. **Análisis de error:** se calculan MAE, MRE, RMSE, R² y error ortogonal para comparar los métodos.
5. **Trayectoria:** la recta se intersecta con los bordes del área de trabajo para obtener los extremos reales del trazado.
6. **Contexto CNC:** la recta resultante puede traducirse en instrucciones de movimiento para una plotter XY real; en esta versión se visualiza como animación.

---

## Errores comunes

| Error | Solución |
|---|---|
| `ModuleNotFoundError: cv2` | `pip install opencv-python` |
| `ModuleNotFoundError: PIL` | `pip install Pillow` |
| No detecta puntos | Ajustar filtro de área o usar modo manual |
| Pocos puntos detectados | Mejorar contraste de la imagen o usar modo manual |
| La recta no intersecta el área | Ampliar los valores de Ancho/Alto en mm |
