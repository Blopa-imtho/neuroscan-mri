# 🧠 NeuroScan MRI — Clasificador de tumores cerebrales

Aplicación web (Streamlit) que despliega **mi propia CNN** para clasificar resonancias magnéticas cerebrales en
**con tumor** (`yes`) o **sin tumor** (`no`). Sigue la estructura del **NB08 — Aplicación y despliegue del modelo**
del curso Machine Learning 2026: el modelo se ejecuta en formato **ONNX** con **ONNX Runtime**.

En test (38 imágenes que el modelo nunca vio): **Accuracy 76,32 % · F1-macro 0,7415**.

**🌐 App publicada:** https://neuroscan-mri-pablo.streamlit.app
**📦 Repositorio:** https://github.com/Blopa-imtho/neuroscan-mri

> ⚕️ Proyecto académico. No es un dispositivo médico.

## Origen del modelo

| Paso | Archivo | Qué hace |
|---|---|---|
| 1. Evaluación y experimentos | `Evaluacion_CNN.ipynb` | Arquitectura de la CNN (basada en el NB05), métrica F1-macro, `class_weight`, análisis del dataset |
| 2. Entrenamiento final | `entrenar_mejorado.py` | Entrena desde cero, sin fuga de datos, con EarlyStopping → `modelos/cnn_mejorado.keras` |
| 3. Exportación (NB07) | `NB07_Exportacion_ONNX.ipynb` | Convierte el `.keras` a `modelo_cnn.onnx` y comprueba que da lo mismo (38/38, diferencia 1e-7) |
| 4. Aplicación (NB08) | `app.py` | Carga `modelo_cnn.onnx` con ONNX Runtime y clasifica las imágenes que sube el usuario |

Dataset: 253 resonancias de Kaggle (155 con tumor, 98 sin tumor). Test: 38 imágenes (split estratificado,
semilla 42). Train 150 y validación 41, después de quitar las copias exactas (md5) de imágenes de test.

## Contrato de inferencia

Definido en `model_contract.json` y comprobado por la app al iniciar:

| | Valor |
|---|---|
| Entrada | `input` · forma `(1, 64, 64, 3)` · `float32` · RGB |
| Preprocesamiento | `convert("RGB")` → `resize((64, 64), BILINEAR)` → `float32` con valores **0–255** |
| Normalización | `Rescaling(1/255)` está **dentro del modelo** → la app **no** divide entre 255 |
| Salida | `probabilidades` · softmax `[P(no), P(yes)]` |
| Clases (`class_names.json`) | `["no", "yes"]` → índice 0 = sin tumor, índice 1 = con tumor |
| Salidas extra | `activaciones` (16×16×128) y `caracteristicas` (128), solo para el mapa Grad-CAM |

## Archivos

```text
├── app.py                       ← la aplicación (Streamlit + ONNX Runtime)
├── modelo_cnn.onnx              ← mi modelo en formato ONNX (generado en el NB07)
├── class_names.json             ← orden de las clases
├── model_contract.json          ← contrato de inferencia, arquitectura y métricas de test
├── gradcam_pesos.npz            ← pesos de las 2 capas Dense para calcular Grad-CAM con NumPy
├── requirements.txt             ← dependencias de la app (las del NB08)
├── README.md
├── .streamlit/config.toml       ← tema y tamaño máximo de subida
├── ejemplos/{no,yes}/           ← 38 imágenes del set de TEST (pestaña "Ejemplos")
├── registro_pruebas.md          ← registro de pruebas (generado por verificar_app.py)
├── NB07_Exportacion_ONNX.ipynb  ← exportación .keras → .onnx y validación
├── Evaluacion_CNN.ipynb         ← notebook de evaluación y experimentos
├── entrenar_mejorado.py         ← entrenamiento del modelo final
├── requirements_entrenamiento.txt ← dependencias para reentrenar/exportar (Keras + PyTorch + ONNX)
└── modelos/cnn_mejorado.keras   ← modelo de origen del ONNX (+ sus métricas e historial)
```

## Ejecutar localmente

```bash
pip install -r requirements.txt
streamlit run app.py
```

Se abre el navegador en **http://localhost:8501**.

## Despliegue

1. Subir el proyecto a un repositorio de **GitHub** (el `.gitignore` deja fuera el entorno virtual y los archivos locales).
2. Entrar a **Streamlit Community Cloud** con la cuenta de GitHub → **Create app**.
3. Elegir el repositorio, la rama `main` y **`app.py`** como archivo principal → **Deploy**.
4. Abrir la URL pública y repetir las pruebas de la sección 4 de `registro_pruebas.md`.

## Cómo usar la app

| Pestaña | Para qué |
|---|---|
| 📤 **Analizar mis imágenes** | Subir una o varias imágenes (JPG/PNG) o activar **📷 Tomar una foto con la cámara** (la cámara se abre dentro de la página; ideal en el celular). |
| 🧪 **Ejemplos del set de prueba** | Probar con imágenes del set de TEST que tienen etiqueta real. *Evaluar el set de prueba completo* recalcula Accuracy y F1-macro (76,32 % y 0,7415). |
| 📘 **Cómo funciona** | Flujo de la app, comparación del preprocesamiento y arquitectura (leída del contrato). |

Para cada imagen muestra: la imagen, lo que ve la red (64×64), el mapa **Grad-CAM**, la clase predicha, el % de
confianza y la probabilidad de cada clase. Si un archivo está vacío, dañado o no es una imagen, muestra un mensaje
y sigue con las demás.

## Verificar que la app es fiel al entrenamiento

```powershell
.venv\Scripts\python.exe verificar_app.py
```

Compara, con las 38 imágenes de TEST, el modelo `.keras` del entrenamiento contra la app con ONNX: los píxeles de
entrada son idénticos, la clase coincide en 38/38, la diferencia de probabilidades es menor que 0,001 y se obtienen
las mismas Accuracy y F1-macro. También revisa que los archivos de `pruebas/error_*` se rechacen con un mensaje claro,
y escribe `registro_pruebas.md`.

## En este PC (Windows)

- **Ícono "NeuroScan MRI" del escritorio:** ejecuta `lanzador.pyw` (sin consola), que inicia `servidor.py` oculto y
  abre la app en su propia ventana. El servidor se apaga solo tras 15 minutos sin uso. Registro: `logs/servidor.log`.
- **Si el ícono falla:** `iniciar_app.bat` hace lo mismo con la consola visible, para ver los errores.
- **Manual:** `.venv\Scripts\python.exe -m streamlit run app.py`
- **Desde el celular (misma WiFi):** la barra lateral muestra la dirección `http://192.168.x.x:8501`.
- **Plan B:** `respaldo/app_keras.py` es la versión anterior (Keras + PyTorch con el `.keras`):
  `.venv\Scripts\python.exe -m streamlit run respaldo\app_keras.py` (tarda ~1 min en abrir).

## Reentrenar o volver a exportar (opcional)

La app no lo necesita. Para repetir el entrenamiento o la exportación se usan Keras 3 con **PyTorch como motor**
(la CPU de este PC no tiene AVX y TensorFlow no funciona en ella):

```powershell
.venv\Scripts\python.exe -m pip install -r requirements_entrenamiento.txt
.venv\Scripts\python.exe entrenar_mejorado.py                     # ~20 min → modelos/cnn_mejorado.keras
.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace NB07_Exportacion_ONNX.ipynb
```

## Solución de problemas

| Problema | Solución |
|---|---|
| `ModuleNotFoundError: No module named 'onnxruntime'` | Instala las dependencias: `pip install -r requirements.txt` |
| `Port 8501 is already in use` | Agrega `--server.port 8502` al comando |
| La terminal se queda esperando en `Email:` | Presiona Enter |
| iPhone: la foto no se puede subir | Si está en HEIC, cambia a JPG en *Ajustes → Cámara → Formatos → Más compatible* |

## Detalles técnicos

| | Valor |
|---|---|
| Motor de la app | ONNX Runtime (CPU) · ~22 ms por imagen |
| Modelo | `modelo_cnn.onnx` (436 KB), exportado de `cnn_mejorado.keras` con `torch.onnx.export` (opset 17) |
| Arquitectura | 3 × [Conv2D + MaxPooling] (32 → 64 → 128 filtros) → GlobalAveragePooling → Dense(128) → Dropout → Dense(2, softmax) |
| Parámetros | 110.018 |
| Entrenamiento | 93 épocas (mejores pesos: época 73), EarlyStopping, `class_weight`, data augmentation |
| Test (38 imágenes) | Accuracy 76,32 % · F1-macro 0,7415 · recall tumor 87,0 % · recall sano 60,0 % |
| Grad-CAM | Calculado con NumPy (regla de la cadena sobre las capas Dense); igual al de PyTorch (diferencia < 1e-6) |
