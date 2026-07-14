# -*- coding: utf-8 -*-
"""
Sistema Web de Detección y Clasificación de Defectos en Superficie de Acero
Backend FastAPI — Componente Práctico 2, Inteligencia Artificial, UNEMI.

Sirve la interfaz estática y expone la API de clasificación con los cuatro
modelos CNN entrenados (MobileNetV2, ResNet50, EfficientNetB0, DenseNet121).
"""

import base64
import io
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("defectos-acero")

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
STATIC_DIR = BASE_DIR / "static"
EJEMPLOS_DIR = BASE_DIR / "ejemplos"

CLASSES = ['Crazing', 'Inclusion', 'Patches', 'Pitted_Surface', 'Rolled-in_Scale', 'Scratches']

CLASS_INFO = {
    'Crazing':         {"nombre_es": "Craquelado",          "descripcion": "Red de grietas finas superficiales"},
    'Inclusion':       {"nombre_es": "Inclusión",           "descripcion": "Partículas extrañas incrustadas en la superficie"},
    'Patches':         {"nombre_es": "Parches",             "descripcion": "Manchas irregulares de tonalidad distinta"},
    'Pitted_Surface':  {"nombre_es": "Superficie picada",   "descripcion": "Pequeños hoyos o picaduras dispersas"},
    'Rolled-in_Scale': {"nombre_es": "Escamas de laminado", "descripcion": "Óxido incrustado durante el laminado"},
    'Scratches':       {"nombre_es": "Rayones",             "descripcion": "Líneas alargadas por fricción mecánica"},
}

MODEL_METRICS = {
    "ResNet50":       {"accuracy": 0.9963, "f1": 0.9963, "parametros": "23.5 M", "recomendado": True},
    "DenseNet121":    {"accuracy": 0.9963, "f1": 0.9963, "parametros": "7.0 M",  "recomendado": False},
    "MobileNetV2":    {"accuracy": 0.9926, "f1": 0.9926, "parametros": "2.26 M", "recomendado": False},
    "EfficientNetB0": {"accuracy": 0.9852, "f1": 0.9852, "parametros": "4.0 M",  "recomendado": False},
}

MODEL_ORDER = ["ResNet50", "DenseNet121", "MobileNetV2", "EfficientNetB0"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}

# Modelos cargados en memoria: {nombre: keras.Model}
MODELS: dict = {}


def cargar_modelo(ruta):
    from tensorflow import keras
    try:
        return keras.models.load_model(ruta, compile=False, safe_mode=False)
    except TypeError:
        return keras.models.load_model(ruta, compile=False)


def preparar_imagen(imagen_pil: Image.Image):
    import tensorflow as tf
    img = np.array(imagen_pil.convert("RGB"))
    img = tf.image.resize(img, [224, 224])
    img = tf.cast(img, tf.float32)
    return img[tf.newaxis, ...]


def _find_base_layer(model):
    """Ubica la CNN base (ResNet50/MobileNetV2/etc.), ignorando data_augmentation."""
    import tensorflow as tf
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and layer.name != "data_augmentation":
            return layer
    raise ValueError("No se encontró la capa base del modelo.")


def gradcam_heatmap(img_array, model):
    """Calcula el mapa de calor Grad-CAM (valores en [0, 1]) para la clase top-1."""
    import tensorflow as tf
    from tensorflow.keras import Model

    base = _find_base_layer(model)
    idx_base = model.layers.index(base)

    # Capas de preprocesamiento propias del modelo, previas a la CNN base
    # (en la práctica suele no haberlas: el preprocesamiento ya está dentro
    # de la propia base o el modelo se entrenó sobre píxeles crudos).
    preprocess_layers = [
        l for l in model.layers
        if l.name != "data_augmentation"
        and not isinstance(l, (tf.keras.Model, tf.keras.layers.InputLayer))
        and model.layers.index(l) < idx_base
    ]

    feat_input = tf.keras.Input(shape=(224, 224, 3))
    x = feat_input
    for layer in preprocess_layers:
        x = layer(x)
    conv_features = base(x, training=False)
    feature_model = Model(feat_input, conv_features)

    gap = next(l for l in model.layers if isinstance(l, tf.keras.layers.GlobalAveragePooling2D))
    dropout = next(l for l in model.layers if isinstance(l, tf.keras.layers.Dropout))
    dense = next(l for l in model.layers if isinstance(l, tf.keras.layers.Dense))

    clf_input = tf.keras.Input(shape=conv_features.shape[1:])
    y = gap(clf_input)
    y = dropout(y)
    y = dense(y)
    classifier_model = Model(clf_input, y)

    with tf.GradientTape() as tape:
        conv_out = feature_model(img_array)
        tape.watch(conv_out)
        preds = classifier_model(conv_out)
        top_class = tf.argmax(preds[0])
        loss = preds[:, top_class]

    grads = tape.gradient(loss, conv_out)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_out_val = conv_out[0]
    heatmap = conv_out_val @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0)
    # divide_no_nan en lugar de "+ 1e-8": algunos modelos (p.ej. DenseNet121)
    # producen gradientes de magnitud muy pequeña y un epsilon fijo aplastaría
    # el heatmap entero a valores cercanos a cero.
    heatmap = tf.math.divide_no_nan(heatmap, tf.math.reduce_max(heatmap))
    return heatmap.numpy()


def aplicar_heatmap_a_imagen(original_pil: Image.Image, heatmap: np.ndarray) -> str:
    """Superpone el heatmap sobre la imagen original y lo devuelve como PNG base64."""
    img = np.array(original_pil.convert("RGB"))
    img = cv2.resize(img, (224, 224))

    heatmap_resized = cv2.resize(heatmap, (224, 224))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    superimposed = cv2.addWeighted(img, 0.6, heatmap_colored, 0.4, 0)

    pil_result = Image.fromarray(superimposed)
    buffer = io.BytesIO()
    pil_result.save(buffer, format="PNG")
    b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    import tensorflow as tf

    logger.info("Cargando modelos (esto puede tardar 30–60 s)...")
    for nombre in MODEL_ORDER:
        ruta = MODELS_DIR / f"{nombre}.keras"
        if not ruta.exists():
            logger.error("No se encontró el archivo %s — se omite.", ruta)
            continue
        try:
            t0 = time.perf_counter()
            MODELS[nombre] = cargar_modelo(str(ruta))
            logger.info("✔ %s cargado en %.1f s", nombre, time.perf_counter() - t0)
        except Exception:
            logger.exception("✘ Falló la carga de %s — la app continúa sin él.", nombre)

    if not MODELS:
        logger.error("¡Ningún modelo pudo cargarse! La API responderá con errores 503.")
    else:
        # Warm-up: el primer predict de TF es lento; lo hacemos ahora para que
        # la primera clasificación real sea instantánea.
        dummy = tf.zeros((1, 224, 224, 3), dtype=tf.float32)
        for nombre, modelo in MODELS.items():
            t0 = time.perf_counter()
            modelo.predict(dummy, verbose=0)
            logger.info("Warm-up %s: %.0f ms", nombre, (time.perf_counter() - t0) * 1000)
        logger.info("Servidor listo con %d modelo(s): %s", len(MODELS), ", ".join(MODELS))

    yield
    MODELS.clear()


app = FastAPI(title="Detección de Defectos en Superficie de Acero", lifespan=lifespan)


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/models")
async def listar_modelos():
    modelos = [
        {"nombre": nombre, **MODEL_METRICS[nombre]}
        for nombre in MODEL_ORDER
        if nombre in MODELS
    ]
    return {"modelos": modelos}


@app.get("/api/ejemplos")
async def listar_ejemplos():
    if not EJEMPLOS_DIR.is_dir():
        return {"ejemplos": []}
    archivos = sorted(
        f.name for f in EJEMPLOS_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    )
    return {"ejemplos": [f"/ejemplos/{nombre}" for nombre in archivos]}


def nivel_confianza(confianza: float) -> str:
    """Clasifica la confianza en alta (>=90%), moderada (60–89%) o baja (<60%)."""
    if confianza >= 0.90:
        return "alta"
    if confianza >= 0.60:
        return "moderada"
    return "baja"


def _predecir(modelo, tensor):
    """Ejecuta la inferencia y devuelve (probabilidades, tiempo_ms)."""
    t0 = time.perf_counter()
    probs = modelo.predict(tensor, verbose=0)[0]
    tiempo_ms = int(round((time.perf_counter() - t0) * 1000))
    return probs, tiempo_ms


@app.post("/api/predict")
async def predecir(
    file: UploadFile = File(...),
    modelo: str = Form(...),
    incluir_gradcam: bool = Form(True),
):
    if not MODELS:
        raise HTTPException(status_code=503, detail="Ningún modelo está disponible en el servidor.")
    if modelo not in MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Modelo '{modelo}' no disponible. Modelos válidos: {', '.join(MODELS)}.",
        )

    contenido = await file.read()
    if not contenido:
        raise HTTPException(status_code=400, detail="El archivo recibido está vacío.")
    try:
        imagen = Image.open(io.BytesIO(contenido))
        imagen.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="El archivo no es una imagen válida. Sube un JPG, PNG o BMP.",
        )

    try:
        tensor = preparar_imagen(imagen)

        probs_sel, tiempo_ms = _predecir(MODELS[modelo], tensor)
        idx_top = int(np.argmax(probs_sel))
        clase_top = CLASSES[idx_top]

        probabilidades = sorted(
            (
                {
                    "clase": clase,
                    "nombre_es": CLASS_INFO[clase]["nombre_es"],
                    "prob": round(float(p), 4),
                }
                for clase, p in zip(CLASSES, probs_sel)
            ),
            key=lambda x: x["prob"],
            reverse=True,
        )

        comparacion = []
        for nombre in MODEL_ORDER:
            if nombre not in MODELS:
                continue
            if nombre == modelo:
                probs, _ = probs_sel, tiempo_ms
            else:
                probs, _ = _predecir(MODELS[nombre], tensor)
            idx = int(np.argmax(probs))
            comparacion.append({
                "modelo": nombre,
                "clase": CLASSES[idx],
                "nombre_es": CLASS_INFO[CLASSES[idx]]["nombre_es"],
                "confianza": round(float(probs[idx]), 4),
                "nivel_confianza": nivel_confianza(float(probs[idx])),
            })

        gradcam = None
        if incluir_gradcam:
            try:
                heatmap = gradcam_heatmap(tensor, MODELS[modelo])
                gradcam = {
                    "imagen_b64": aplicar_heatmap_a_imagen(imagen, heatmap),
                    "modelo_usado": modelo,
                    "clase_activada": clase_top,
                }
            except Exception:
                logger.exception("No se pudo calcular Grad-CAM para %s — se omite.", modelo)
                gradcam = None

        return {
            "modelo_seleccionado": modelo,
            "prediccion": {
                "clase": clase_top,
                "nombre_es": CLASS_INFO[clase_top]["nombre_es"],
                "descripcion": CLASS_INFO[clase_top]["descripcion"],
                "confianza": round(float(probs_sel[idx_top]), 4),
            },
            "nivel_confianza": nivel_confianza(float(probs_sel[idx_top])),
            "probabilidades": probabilidades,
            "comparacion": comparacion,
            "gradcam": gradcam,
            "tiempo_ms": tiempo_ms,
        }
    except HTTPException:
        raise
    except Exception:
        logger.exception("Error inesperado durante la inferencia")
        return JSONResponse(
            status_code=500,
            content={"detail": "Error interno al clasificar la imagen. Intenta con otra imagen."},
        )


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
if EJEMPLOS_DIR.is_dir():
    app.mount("/ejemplos", StaticFiles(directory=EJEMPLOS_DIR), name="ejemplos")
