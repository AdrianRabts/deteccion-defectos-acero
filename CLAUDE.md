# Sistema Web de Detección y Clasificación de Defectos en Superficie de Acero

## Contexto del proyecto

Este es el proyecto final del Componente Práctico 2 de la asignatura Inteligencia Artificial (UNEMI, Ingeniería en Software). Se entrenaron **cuatro arquitecturas CNN mediante transfer learning** (MobileNetV2, ResNet50, EfficientNetB0 y DenseNet121) para clasificar **seis tipos de defectos superficiales en acero laminado en caliente**, usando el NEU Surface Defect Database (1800 imágenes, 300 por clase). Los cuatro modelos ya están entrenados y guardados; superan el 98% de accuracy en el conjunto de prueba.

**Tu tarea:** construir una aplicación web completa (backend + frontend) para demostrar la funcionalidad del proyecto EN VIVO frente al docente. El usuario sube una imagen de superficie de acero, elige la arquitectura, y el sistema clasifica el defecto mostrando probabilidades y una comparación entre los cuatro modelos.

**Prioridades en orden:** (1) funcionalidad robusta y sin errores, (2) diseño visual excelente y profesional, (3) simplicidad de ejecución (un solo comando para levantar todo).

## Archivos presentes en esta carpeta

- `CLAUDE.md` — este archivo.
- `resultados_defectos_acero.zip` — contiene los 4 modelos entrenados (`MobileNetV2.keras`, `ResNet50.keras`, `EfficientNetB0.keras`, `DenseNet121.keras`) y `comparacion_metricas.csv` con las métricas finales.
- `ejemplos/` (opcional) — si existe, contiene imágenes de muestra del dataset. Si está presente, el frontend debe mostrarlas como galería clicable para probar con un clic.

**Primer paso:** descomprime `resultados_defectos_acero.zip` en una carpeta `models/` dentro del proyecto.

## Stack tecnológico

- **Backend:** Python 3 + FastAPI + Uvicorn + TensorFlow/Keras + Pillow + NumPy.
- **Frontend:** una sola página estática (`static/index.html` con CSS y JS embebidos o en archivos separados dentro de `static/`), servida directamente por FastAPI en el mismo puerto. **No usar React ni build tools** — la demo debe levantar con un solo comando, sin npm, sin CORS, sin pasos de compilación.
- El diseño visual debe lograrse con CSS moderno puro (variables CSS, grid, flexbox, transiciones, gradientes). Se permite cargar Google Fonts vía CDN.

## Estructura de proyecto a generar

```
.
├── CLAUDE.md
├── models/                    (extraído del .zip)
│   ├── MobileNetV2.keras
│   ├── ResNet50.keras
│   ├── EfficientNetB0.keras
│   ├── DenseNet121.keras
│   └── comparacion_metricas.csv
├── ejemplos/                  (opcional, imágenes .jpg/.bmp de muestra)
├── static/
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── main.py                    (aplicación FastAPI completa)
├── requirements.txt
└── README.md                  (instrucciones breves de ejecución)
```

## ESPECIFICACIÓN TÉCNICA CRÍTICA (no adivinar, usar exactamente esto)

### Carga de los modelos

Los modelos fueron guardados con Keras 3 (TensorFlow 2.20) e incluyen capas de preprocesamiento tipo lambda. Cargar así, con fallback por compatibilidad de versiones:

```python
from tensorflow import keras

def cargar_modelo(ruta):
    try:
        return keras.models.load_model(ruta, compile=False, safe_mode=False)
    except TypeError:
        return keras.models.load_model(ruta, compile=False)
```

Cargar los 4 modelos **una sola vez al arrancar el servidor** (evento startup/lifespan de FastAPI), no por request. Si un modelo falla al cargar, registrar el error y continuar con los demás (la app debe funcionar con los que sí carguen).

### Formato de entrada que esperan los modelos

- Tensor `float32` de forma `(1, 224, 224, 3)`.
- Valores de píxel en rango **[0, 255]** — **NO normalizar a [0,1] y NO aplicar preprocess_input manualmente**: el preprocesamiento específico de cada arquitectura ya está integrado DENTRO de cada modelo guardado.
- Las capas de data augmentation también están dentro del modelo pero se desactivan solas en inferencia (`model.predict`), no hay que hacer nada.

Preparación correcta de la imagen recibida:

```python
import numpy as np, tensorflow as tf
from PIL import Image

def preparar_imagen(imagen_pil: Image.Image):
    img = np.array(imagen_pil.convert("RGB"))
    img = tf.image.resize(img, [224, 224])
    img = tf.cast(img, tf.float32)
    return img[tf.newaxis, ...]
```

### Orden EXACTO de las clases (el índice del softmax corresponde a este orden)

```python
CLASSES = ['Crazing', 'Inclusion', 'Patches', 'Pitted_Surface', 'Rolled-in_Scale', 'Scratches']
```

### Datos para la interfaz (usar tal cual)

Traducciones y descripción corta de cada clase (para mostrar en la UI):

| Clase | Nombre en español | Descripción corta |
|---|---|---|
| Crazing | Craquelado | Red de grietas finas superficiales |
| Inclusion | Inclusión | Partículas extrañas incrustadas en la superficie |
| Patches | Parches | Manchas irregulares de tonalidad distinta |
| Pitted_Surface | Superficie picada | Pequeños hoyos o picaduras dispersas |
| Rolled-in_Scale | Escamas de laminado | Óxido incrustado durante el laminado |
| Scratches | Rayones | Líneas alargadas por fricción mecánica |

Métricas reales de cada modelo sobre el conjunto de prueba (mostrarlas en la UI, por ejemplo en el selector de arquitectura o en tarjetas):

| Modelo | Accuracy | F1-score | Parámetros base |
|---|---|---|---|
| ResNet50 | 0.9963 | 0.9963 | 23.5 M |
| DenseNet121 | 0.9963 | 0.9963 | 7.0 M |
| MobileNetV2 | 0.9926 | 0.9926 | 2.26 M |
| EfficientNetB0 | 0.9852 | 0.9852 | 4.0 M |

## Especificación del backend (FastAPI)

Endpoints:

1. `GET /` → sirve `static/index.html` (montar `static/` con StaticFiles).
2. `GET /api/models` → JSON con la lista de modelos disponibles (los que cargaron bien), sus métricas y cuál es el recomendado (ResNet50). Formato:
```json
{
  "modelos": [
    {"nombre": "ResNet50", "accuracy": 0.9963, "f1": 0.9963, "parametros": "23.5 M", "recomendado": true}
  ]
}
```
3. `POST /api/predict` → recibe `multipart/form-data` con campos `file` (imagen) y `modelo` (nombre de la arquitectura seleccionada). Responde:
```json
{
  "modelo_seleccionado": "ResNet50",
  "prediccion": {"clase": "Scratches", "nombre_es": "Rayones", "confianza": 0.987},
  "probabilidades": [
    {"clase": "Crazing", "nombre_es": "Craquelado", "prob": 0.001}
  ],
  "comparacion": [
    {"modelo": "ResNet50", "clase": "Scratches", "nombre_es": "Rayones", "confianza": 0.987}
  ],
  "tiempo_ms": 145
}
```
   - `probabilidades` incluye las 6 clases ordenadas de mayor a menor probabilidad, del modelo seleccionado.
   - `comparacion` incluye la predicción top-1 de LOS CUATRO modelos (esto es central: demuestra la comparación de arquitecturas del proyecto).
   - `tiempo_ms` es el tiempo de inferencia del modelo seleccionado.
4. `GET /api/ejemplos` → si existe la carpeta `ejemplos/`, lista las imágenes disponibles (servirlas también como estáticos). Si no existe, devolver lista vacía.

Manejo de errores: validar que el archivo sea una imagen (content-type y apertura con Pillow), responder errores con JSON claro y status apropiado. Nunca dejar caer el servidor por una imagen corrupta.

## Especificación del frontend (diseño de alto nivel)

**Concepto visual:** tema oscuro industrial premium, inspirado en acero y manufactura. Fondo gris azulado muy oscuro (ej. #0d1117 a #161b22), acentos en ámbar/naranja acero fundido (#f59e0b / #fb923c) para acciones y highlights, y cian sutil para datos. Tipografía de Google Fonts: "Space Grotesk" para títulos y "Inter" para texto. Bordes redondeados suaves, sombras sutiles, efecto glass (blur) en tarjetas. Micro-transiciones en hover y aparición de resultados. Todo el texto de la interfaz en español.

**Secciones de la página (una sola página, scroll natural):**

1. **Header/Hero:** título "Detección de Defectos en Superficie de Acero", subtítulo "Comparación de cuatro arquitecturas CNN mediante Transfer Learning", badges pequeños (UNEMI · Inteligencia Artificial · NEU Dataset · TensorFlow). Limpio e impactante.
2. **Panel de clasificación (el corazón, layout de dos columnas en desktop):**
   - Izquierda: zona de **drag & drop** para subir imagen (con clic para explorar), preview de la imagen cargada, selector de arquitectura como **chips/segmented control** (los 4 modelos, cada chip muestra nombre + accuracy; ResNet50 marcado "Recomendado" y seleccionado por defecto), botón primario grande "Clasificar defecto".
   - Derecha (resultados, aparecen con animación al responder):
     - Tarjeta principal: clase predicha en grande (nombre en español + nombre técnico), % de confianza destacado, descripción corta del defecto, y el tiempo de inferencia en ms.
     - **Barras de probabilidad animadas** para las 6 clases (ordenadas descendente), con el % al lado.
     - **Tabla/tarjetas de comparación de los 4 modelos**: modelo, predicción, confianza. Resaltar visualmente si los 4 coinciden (badge "Consenso total") o marcar el que difiere.
3. **Galería de ejemplos** (solo si `/api/ejemplos` devuelve imágenes): miniaturas clicables; al hacer clic se carga esa imagen en el panel y se puede clasificar de inmediato. Etiqueta: "Imágenes de muestra del dataset NEU".
4. **Sección "Sobre el proyecto"** (breve, informativa): las 6 clases de defecto en tarjetas pequeñas con su descripción, y una fila con las métricas de los 4 modelos. Cierra con una línea: "Proyecto académico — Componente Práctico 2, Inteligencia Artificial, UNEMI".

**Estados de la UI:** estado vacío elegante antes de subir imagen; spinner/indicador "Analizando imagen..." durante la petición; manejo visible de errores (toast o banner). Diseño responsive (usable en laptop del aula y en móvil).

## Criterios de aceptación

1. `pip install -r requirements.txt` y luego `uvicorn main:app --reload` levanta TODO (API + página) en `http://localhost:8000`.
2. Subir cualquier imagen JPG/PNG/BMP y clasificarla funciona sin errores; los resultados aparecen en menos de ~3 segundos en CPU.
3. Cambiar de arquitectura y volver a clasificar refleja el modelo elegido.
4. La tabla de comparación siempre muestra los 4 modelos.
5. Si la carpeta `ejemplos/` tiene imágenes, la galería aparece y funciona con un clic.
6. La página se ve profesional y pulida: nada de estilos por defecto del navegador, nada de layouts rotos.
7. El README.md explica en 5 líneas cómo instalar y correr.

## requirements.txt sugerido

```
fastapi
uvicorn[standard]
tensorflow
pillow
numpy
python-multipart
```

## Problemas conocidos y soluciones

- Si `load_model` lanza error de deserialización de lambdas: asegurarse de usar `safe_mode=False` (Keras 3).
- Si TensorFlow tarda en el primer predict: hacer un "warm-up" en el startup (predecir sobre un tensor de ceros con cada modelo) para que la primera clasificación real frente al docente sea instantánea.
- La carga de los 4 modelos toma 30–60 s al arrancar: es normal; loguear el progreso en consola.
- No exceder ~1 GB de RAM: los 4 modelos juntos caben sin problema.
