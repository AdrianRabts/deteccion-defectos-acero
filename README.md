# Detección de Defectos en Superficie de Acero

Aplicación web que clasifica 6 tipos de defectos en acero laminado usando 4 CNN entrenadas por transfer learning (NEU Surface Defect Database).

## Ejecución

```
pip install -r requirements.txt
uvicorn main:app --reload
```

Abrir **http://localhost:8000** (la carga inicial de los 4 modelos tarda 30–60 s; el progreso se ve en consola).

> Requiere Python 3.10–3.13 (TensorFlow aún no soporta 3.14). En Windows con varios Python: `py -3.13 -m venv .venv`, activar el entorno y correr los comandos de arriba.

## Acceso desde celular (ngrok)

1. Descargar ngrok desde https://ngrok.com/download
2. Con el servidor corriendo en el puerto 8000, abrir otra terminal:
   ngrok http 8000
3. Copiar la URL pública generada (ej: https://abc123.ngrok.io)
4. Abrir esa URL en el celular — el botón "Usar cámara" abrirá
   la cámara trasera directamente para clasificar en tiempo real.
