"""
entrenar_mejorado.py — Entrena una versión MEJORADA de mi CNN.
==================================================================

La ARQUITECTURA es la misma de mi CNN del NB05 (3 bloques Conv2D 32-64-128, GlobalAveragePooling,
Dense 128, Dropout 0.3, salida softmax de 2 clases) y el mismo tamaño de imagen (64x64).
Solo cambian los DATOS y el ENTRENAMIENTO, atacando los problemas que detecté en Evaluacion_CNN.ipynb:

  Problema detectado en el notebook                   ->  Cambio en este entrenamiento
  ---------------------------------------------------------------------------------------------
  Underfitting: val_loss seguía bajando en la época 10 ->  hasta 150 épocas con EarlyStopping
                                                            (se queda con los MEJORES pesos según val_loss)
                                                          + ReduceLROnPlateau (baja el learning rate si se estanca)
  Fuga de datos: 12 grupos de duplicados entre splits  ->  se quitan de train/val las imágenes idénticas (md5)
                                                            a alguna de test, y los duplicados dentro de train
  Atajo de brillo (no = 52, yes = 70 de brillo medio)  ->  data augmentation con RandomBrightness y RandomContrast
  Desbalance 61 % / 39 %                               ->  se mantiene class_weight balanceado (ya funcionó)

Para comparar de forma justa se usa EXACTAMENTE el mismo conjunto de TEST (38 imágenes) del notebook.
El test NO se usa para elegir nada: solo se mide una vez al final.

Uso:   .venv\\Scripts\\python.exe entrenar_mejorado.py
Salida: modelos/cnn_mejorado.keras, modelos/history_mejorado.csv, modelos/metricas_mejorado.json
"""
import os

os.environ["KERAS_BACKEND"] = "torch"   # igual que en el notebook (la CPU no tiene AVX para TensorFlow)

import hashlib
import json
import random
import sys
import time
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import torch
from keras import layers
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

# ---------------------------------------------------------------------------
# Configuración (igual al notebook, salvo las épocas)
# ---------------------------------------------------------------------------
DATASET_DIR = Path(r"C:\Users\pedro\Desktop\DS")
CARPETA = Path(__file__).parent
MODELOS_DIR = CARPETA / "modelos"

IMG_SIZE = (64, 64)
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCAS_MAX = int(sys.argv[1]) if len(sys.argv) > 1 else 150   # EarlyStopping decide cuándo parar
SEED = 42
CLASS_NAMES = ["no", "yes"]
EXT_VALIDAS = {".jpg", ".jpeg", ".png"}


def fijar_semillas(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    keras.utils.set_random_seed(seed)


def cargar_imagen(ruta):
    """MISMO preprocesamiento del notebook y de la app."""
    img = Image.open(ruta).convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def md5(ruta):
    return hashlib.md5(Path(ruta).read_bytes()).hexdigest()


def metricas(y_real, y_pred):
    return {
        "F1-macro": round(float(f1_score(y_real, y_pred, average="macro")), 4),
        "Accuracy": round(float(accuracy_score(y_real, y_pred)), 4),
        "Recall tumor": round(float(recall_score(y_real, y_pred, pos_label=1)), 4),
        "Recall sano": round(float(recall_score(y_real, y_pred, pos_label=0)), 4),
    }


fijar_semillas()

# ---------------------------------------------------------------------------
# 1. Cargar imágenes (igual que el notebook: mismas rutas, mismo orden)
# ---------------------------------------------------------------------------
rutas, etiquetas = [], []
for idx, clase in enumerate(CLASS_NAMES):
    for f in sorted((DATASET_DIR / clase).iterdir()):
        if f.suffix.lower() in EXT_VALIDAS:
            rutas.append(f)
            etiquetas.append(idx)
X = np.stack([cargar_imagen(r) for r in rutas]).astype("float32")
y = np.array(etiquetas)
hashes = [md5(r) for r in rutas]

# ---------------------------------------------------------------------------
# 2. MISMO split del notebook (mismo TEST de 38 imágenes)
# ---------------------------------------------------------------------------
idx = np.arange(len(y))
idx_resto, idx_test = train_test_split(idx, test_size=0.15, stratify=y, random_state=SEED)
idx_train, idx_val = train_test_split(idx_resto, test_size=0.20, stratify=y[idx_resto], random_state=SEED)

# ---------------------------------------------------------------------------
# 3. Quitar la fuga de datos (duplicados exactos que cruzan splits)
# ---------------------------------------------------------------------------
hash_test = {hashes[i] for i in idx_test}
idx_val_limpio = [i for i in idx_val if hashes[i] not in hash_test]
hash_val = {hashes[i] for i in idx_val_limpio}
idx_train_limpio, vistos = [], set()
for i in idx_train:
    h = hashes[i]
    if h in hash_test or h in hash_val or h in vistos:
        continue          # duplicado de test/val, o repetido dentro de train
    vistos.add(h)
    idx_train_limpio.append(i)

X_train, y_train = X[idx_train_limpio], y[idx_train_limpio]
X_val, y_val = X[idx_val_limpio], y[idx_val_limpio]
X_test, y_test = X[idx_test], y[idx_test]
print(f"Train: {len(idx_train)} -> {len(idx_train_limpio)} (sin duplicados) | "
      f"Val: {len(idx_val)} -> {len(idx_val_limpio)} | Test: {len(idx_test)} (igual al notebook)")

# ---------------------------------------------------------------------------
# 4. Modelo: MISMA arquitectura del NB05 + augmentation de brillo y contraste
# ---------------------------------------------------------------------------
fijar_semillas()
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.10),
    layers.RandomZoom(0.10),
    layers.RandomBrightness(0.20),     # NUEVO: ±20 % de brillo -> no depender del brillo global
    layers.RandomContrast(0.20),       # NUEVO: ±20 % de contraste
], name="data_augmentation")

modelo = keras.Sequential([
    layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
    data_augmentation,
    layers.Rescaling(1. / 255),
    layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.30),
    layers.Dense(len(CLASS_NAMES), activation="softmax"),
], name="cnn_mejorado")
modelo.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
               loss="sparse_categorical_crossentropy", metrics=["accuracy"])

# ---------------------------------------------------------------------------
# 5. Entrenamiento con EarlyStopping (mejores pesos según validación)
# ---------------------------------------------------------------------------
pesos = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
CLASS_WEIGHT = {i: float(p) for i, p in enumerate(pesos)}
print("class_weight:", {CLASS_NAMES[k]: round(v, 3) for k, v in CLASS_WEIGHT.items()})

callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True, verbose=1),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=8, min_lr=1e-5, verbose=1),
]
fijar_semillas()
inicio = time.time()
historia = modelo.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=EPOCAS_MAX,
                      batch_size=BATCH_SIZE, shuffle=True, class_weight=CLASS_WEIGHT,
                      callbacks=callbacks, verbose=2)
minutos = (time.time() - inicio) / 60
hist = pd.DataFrame(historia.history)
hist.index += 1
mejor_epoca = int(hist["val_loss"].idxmin())
print(f"\nEntrenamiento: {len(hist)} épocas en {minutos:.1f} min | mejor época (val_loss): {mejor_epoca}")

# ---------------------------------------------------------------------------
# 6. Evaluación: validación (para elegir) y TEST (una sola vez), comparada con mis modelos anteriores
# ---------------------------------------------------------------------------
def evaluar(m, X_, y_):
    return metricas(y_, m.predict(X_, batch_size=BATCH_SIZE, verbose=0).argmax(axis=1))


resultado = {"Validación (sin fuga)": evaluar(modelo, X_val, y_val), "TEST": evaluar(modelo, X_test, y_test)}
comparacion = {"cnn_mejorado (nuevo)": resultado["TEST"]}
for nombre in ["cnn_class_weight.keras", "cnn_original.keras"]:
    comparacion[nombre] = evaluar(keras.models.load_model(MODELOS_DIR / nombre), X_test, y_test)

print("\n=== Modelo mejorado ===")
print(pd.DataFrame(resultado).T.to_string())
print("\n=== Comparación en el MISMO TEST (38 imágenes) ===")
print(pd.DataFrame(comparacion).T.to_string())
pred_test = modelo.predict(X_test, verbose=0).argmax(axis=1)
print("\nMatriz de confusión TEST (filas = real no/yes, columnas = predicción no/yes):")
print(confusion_matrix(y_test, pred_test))

# ---------------------------------------------------------------------------
# 7. Guardar modelo, historia y métricas
# ---------------------------------------------------------------------------
modelo.save(MODELOS_DIR / "cnn_mejorado.keras")
hist.to_csv(MODELOS_DIR / "history_mejorado.csv")
(MODELOS_DIR / "metricas_mejorado.json").write_text(json.dumps({
    "validacion": resultado["Validación (sin fuga)"],
    "test": resultado["TEST"],
    "comparacion_test": comparacion,
    "matriz_confusion_test": confusion_matrix(y_test, pred_test).tolist(),
    "epocas_entrenadas": len(hist), "mejor_epoca": mejor_epoca, "minutos": round(minutos, 1),
    "datos": {"train": len(idx_train_limpio), "val": len(idx_val_limpio), "test": len(idx_test)},
    "class_weight": {CLASS_NAMES[k]: round(v, 3) for k, v in CLASS_WEIGHT.items()},
}, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\nGuardado: {MODELOS_DIR / 'cnn_mejorado.keras'}")
