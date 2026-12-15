"""
app.py — NeuroScan MRI: detección de tumores cerebrales con MI PROPIA CNN
=========================================================================

Despliega MI CNN (entrenada con entrenar_mejorado.py y exportada a ONNX en NB07_Exportacion_ONNX.ipynb)
siguiendo el NB08 del curso: el modelo se ejecuta con ONNX Runtime, sin Keras ni PyTorch.

Archivos que usa (todos junto a este app.py, generados en el NB07):
    modelo_cnn.onnx       el modelo (mismos pesos y mismas predicciones que modelos/cnn_mejorado.keras)
    class_names.json      orden de las clases: ["no", "yes"]
    model_contract.json   contrato de inferencia: entrada, preprocesamiento, arquitectura y métricas
    gradcam_pesos.npz     pesos de las 2 capas Dense, para calcular el mapa Grad-CAM con NumPy

Flujo:  cargar_modelo()  ->  leer_imagen()  ->  preprocesar_imagen()  ->  predecir()  ->  mostrar_resultados()

Ejecutar localmente:
    streamlit run app.py
    (Windows, con el entorno del proyecto:  .venv\\Scripts\\python.exe -m streamlit run app.py)
"""

import hashlib
import io
import json
import socket
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

# ---------------------------------------------------------------------------
# 1. CONSTANTES — copiadas del entrenamiento (NO cambiar)
# ---------------------------------------------------------------------------
CARPETA = Path(__file__).resolve().parent
MODELO = CARPETA / "modelo_cnn.onnx"                  # mi modelo, exportado a ONNX en el NB07
ARCHIVO_CLASES = CARPETA / "class_names.json"         # orden de las clases
ARCHIVO_CONTRATO = CARPETA / "model_contract.json"    # contrato de inferencia + métricas de TEST
ARCHIVO_GRADCAM = CARPETA / "gradcam_pesos.npz"       # pesos de las capas Dense (para Grad-CAM)
CARPETA_EJEMPLOS = CARPETA / "ejemplos"               # imágenes del set de TEST

IMG_SIZE = (64, 64)            # tamaño con el que se entrenó la red
CLASS_NAMES = ["no", "yes"]    # MISMO orden del entrenamiento: índice 0 = "no", índice 1 = "yes"
SALIDAS_ONNX = ["probabilidades", "activaciones", "caracteristicas"]   # nombres definidos en el NB07

# Solo para mostrar en pantalla (el modelo trabaja con los índices 0 y 1)
ETIQUETAS = {"no": "Sin tumor", "yes": "Con tumor"}
COLORES = {"no": "green", "yes": "red"}

# Formatos reales aceptados (se revisa el CONTENIDO del archivo, no solo la extensión).
# "MPO" es el JPEG que generan algunos celulares (Samsung, iPhone): también es una foto válida.
FORMATOS_PERMITIDOS = {"JPEG", "PNG", "MPO"}
EXTENSIONES = ["jpg", "jpeg", "png"]

# Si la clase ganadora tiene menos de este % se muestra un aviso de "confianza baja".
UMBRAL_CONFIANZA = 0.70


class ImagenInvalidaError(Exception):
    """Error 'esperado' con un mensaje claro para el usuario (archivo vacío, corrupto, formato no válido...)."""


# ===========================================================================
# 2. CARGA DEL MODELO Y DE SU CONTRATO
# ===========================================================================
@st.cache_data(show_spinner=False)
def cargar_metadatos() -> tuple[list, dict]:
    """
    Lee class_names.json y model_contract.json (generados en el NB07) y comprueba que coincidan con lo que
    esta app entrega al modelo. Si alguien cambiara el modelo por otro incompatible, la app lo detecta aquí.
    """
    clases = json.loads(ARCHIVO_CLASES.read_text(encoding="utf-8"))
    contrato = json.loads(ARCHIVO_CONTRATO.read_text(encoding="utf-8"))

    if clases != CLASS_NAMES or contrato["clases"] != CLASS_NAMES:
        raise ValueError(f"El orden de las clases es {clases}, pero la app espera {CLASS_NAMES}")
    if contrato["input_shape"] != [1, IMG_SIZE[0], IMG_SIZE[1], 3]:
        raise ValueError(f"El contrato pide la entrada {contrato['input_shape']}, "
                         f"pero la app prepara [1, {IMG_SIZE[0]}, {IMG_SIZE[1]}, 3]")
    if contrato["rango_entrada"] != [0, 255]:
        raise ValueError("El contrato pide otra escala de píxeles; la app entrega valores de 0 a 255")
    return clases, contrato


def leer_metricas() -> dict | None:
    """Datos del entrenamiento guardados en el contrato (métricas de TEST, épocas...). None si no existen."""
    try:
        return cargar_metadatos()[1]["entrenamiento"]
    except (OSError, ValueError, KeyError):
        return None


@st.cache_resource(show_spinner="Cargando el modelo entrenado...")
def cargar_modelo(ruta_modelo: str):
    """
    Carga MI modelo ya entrenado desde el archivo .onnx con ONNX Runtime (no entrena nada).

    @st.cache_resource hace que el modelo se cargue UNA sola vez: Streamlit vuelve a
    ejecutar todo el script en cada interacción, y sin caché recargaría el modelo cada vez.
    """
    ruta = Path(ruta_modelo)
    if not ruta.exists():
        raise FileNotFoundError(f"No existe el archivo {ruta.name}")

    sesion = ort.InferenceSession(str(ruta), providers=["CPUExecutionProvider"])

    # Verificación de "contrato": el modelo debe esperar exactamente lo que la app le va a entregar.
    entrada = sesion.get_inputs()[0]
    if list(entrada.shape[1:]) != [IMG_SIZE[0], IMG_SIZE[1], 3]:
        raise ValueError(f"El modelo espera {entrada.shape[1:]}, pero la app prepara {[*IMG_SIZE, 3]}")
    salida = sesion.get_outputs()[0]
    if salida.shape[-1] != len(CLASS_NAMES):
        raise ValueError(f"El modelo tiene {salida.shape[-1]} salidas, pero hay {len(CLASS_NAMES)} clases")
    return sesion


@st.cache_resource(show_spinner=False)
def cargar_pesos_gradcam(ruta: str) -> dict:
    """Pesos de Dense(128) (W1, b1) y de Dense(2) (W2), guardados en el NB07 para calcular Grad-CAM."""
    with np.load(ruta) as datos:
        return {nombre: datos[nombre] for nombre in ("W1", "b1", "W2")}


@st.cache_data(show_spinner=False)
def calcular_huella(ruta_modelo: str) -> str:
    """Huella MD5 del archivo del modelo: identifica de forma única el archivo que se está usando."""
    return hashlib.md5(Path(ruta_modelo).read_bytes()).hexdigest()[:12]


# ===========================================================================
# 3. LECTURA Y VALIDACIÓN DE LA IMAGEN (manejo de errores)
# ===========================================================================
def leer_imagen(datos: bytes):
    """
    Abre los bytes subidos como imagen y valida que sea un JPG/PNG sano.
    Lanza ImagenInvalidaError con un mensaje claro si algo está mal (la app no se cae).
    """
    if not datos:
        raise ImagenInvalidaError("El archivo está vacío (0 bytes).")

    try:
        imagen = Image.open(io.BytesIO(datos))
        formato = imagen.format
        imagen.load()   # fuerza a decodificar TODOS los píxeles: aquí falla si está corrupta o truncada
    except Image.DecompressionBombError:
        raise ImagenInvalidaError("La imagen es demasiado grande para procesarla de forma segura.") from None
    except UnidentifiedImageError:
        raise ImagenInvalidaError("El archivo no es una imagen válida (su contenido no es JPG ni PNG).") from None
    except (OSError, SyntaxError) as error:
        raise ImagenInvalidaError(f"La imagen está dañada o incompleta ({error}).") from None

    if formato not in FORMATOS_PERMITIDOS:
        raise ImagenInvalidaError(f"El contenido real del archivo es {formato}, no JPG/PNG.")

    # Fotos de celular: el teléfono guarda la foto "acostada" + una etiqueta EXIF que dice cómo girarla.
    # exif_transpose aplica ese giro. En las imágenes del dataset no hay etiqueta, así que no cambia nada.
    orientacion = imagen.getexif().get(0x0112, 1)   # 0x0112 = etiqueta EXIF "Orientation" (1 = normal)
    imagen = ImageOps.exif_transpose(imagen)

    detalles = {
        "formato": formato,
        "modo": imagen.mode,             # L = gris, RGB = color, RGBA = color con transparencia...
        "ancho": imagen.width,
        "alto": imagen.height,
        "peso_kb": len(datos) / 1024,
        "rotada": orientacion != 1,
    }
    return imagen, detalles


# ===========================================================================
# 4. PREPROCESAMIENTO — idéntico a cargar_imagen() del entrenamiento (y al contrato)
# ===========================================================================
def preprocesar_imagen(imagen: Image.Image):
    """
    Convierte cualquier imagen (foto de celular, PNG, escala de grises...) al formato que
    espera el modelo, con LOS MISMOS pasos usados en el entrenamiento:

        entrenamiento:  Image.open(ruta).convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
                        np.asarray(img, dtype=np.uint8) ... .astype("float32")

    OJO: NO se divide entre 255. La normalización la hace la capa Rescaling(1./255)
    que está DENTRO del modelo (también dentro del .onnx). Si se dividiera aquí, se normalizaría dos veces.
    """
    imagen_rgb = imagen.convert("RGB")                               # 1) 3 canales (gris -> RGB, quita alfa)
    imagen_64 = imagen_rgb.resize(IMG_SIZE, Image.BILINEAR)          # 2) 64x64 con interpolación bilineal
    arreglo = np.asarray(imagen_64, dtype=np.uint8).astype("float32")  # 3) (64, 64, 3) float32 en [0, 255]
    lote = np.expand_dims(arreglo, axis=0)                           # 4) (1, 64, 64, 3): lote de 1 imagen
    return lote, imagen_64


# ===========================================================================
# 5. INFERENCIA CON ONNX RUNTIME
# ===========================================================================
def predecir(sesion, lote: np.ndarray) -> dict:
    """
    Pasa el lote por la red y devuelve la clase predicha, la confianza y la probabilidad de cada clase.
    El .onnx solo contiene el modelo en modo inferencia: sin data augmentation y con el Dropout apagado.
    """
    inicio = time.perf_counter()
    probabilidades = sesion.run(["probabilidades"], {"input": lote})[0][0]   # softmax: [P(no), P(yes)]
    tiempo_ms = (time.perf_counter() - inicio) * 1000

    indice = int(np.argmax(probabilidades))               # la clase con mayor probabilidad
    return {
        "indice": indice,
        "clase": CLASS_NAMES[indice],
        "confianza": float(probabilidades[indice]),
        "probabilidades": {clase: float(p) for clase, p in zip(CLASS_NAMES, probabilidades)},
        "tiempo_ms": tiempo_ms,
    }


# ===========================================================================
# 6. EXPLICABILIDAD: mapa Grad-CAM (opcional) — con NumPy, sin PyTorch
# ===========================================================================
def calcular_mapa_gradcam(sesion, lote: np.ndarray) -> np.ndarray:
    """
    Grad-CAM: muestra QUÉ ZONAS de la imagen influyeron más en la decisión. Devuelve un mapa 16x16 en [0, 1].

    1. El .onnx entrega, además de la predicción, la salida de la última convolución (16x16x128)
       y el vector de 128 características (GlobalAveragePooling).
    2. Gradiente del puntaje de la clase ganadora respecto a cada uno de los 128 filtros. ONNX Runtime no
       calcula gradientes, pero después de la última convolución solo hay MaxPool -> Promedio -> Dense(ReLU)
       -> Dense, así que sale con la regla de la cadena:  g = W1 · [(z > 0) * W2[:, clase]]
    3. Se suman los 128 mapas ponderados por su importancia -> mapa de calor 16x16.
    (En el NB07 se comprobó que da lo mismo que el Grad-CAM calculado con PyTorch.)
    """
    probs, activaciones, caracteristicas = sesion.run(SALIDAS_ONNX, {"input": lote})
    p = cargar_pesos_gradcam(str(ARCHIVO_GRADCAM))

    clase = int(np.argmax(probs[0]))
    z = caracteristicas[0] @ p["W1"] + p["b1"]                  # lo que entra a la ReLU de Dense(128)
    gradiente = p["W1"] @ ((z > 0) * p["W2"][:, clase])         # d(puntaje de la clase) / d(cada filtro)
    pesos = gradiente / (activaciones.shape[1] * activaciones.shape[2])   # promedio sobre los 16x16 píxeles
    mapa = np.maximum(activaciones[0] @ pesos, 0)               # suma ponderada de los 128 mapas + ReLU
    return mapa / mapa.max() if mapa.max() > 0 else mapa        # normalizar a [0, 1]


def generar_gradcam(sesion, lote: np.ndarray, imagen_64: Image.Image, tamano: int = 256) -> Image.Image:
    """Colorea el mapa Grad-CAM (azul = poca influencia, rojo = mucha) y lo superpone a la imagen 64x64."""
    mapa = calcular_mapa_gradcam(sesion, lote)
    mapa_grande = Image.fromarray(np.uint8(mapa * 255)).resize((tamano, tamano), Image.BILINEAR)
    m = np.asarray(mapa_grande, dtype=np.float32) / 255
    color = np.stack([np.clip(1.5 - np.abs(4 * m - k), 0, 1) for k in (3, 2, 1)], axis=-1)  # paleta "jet"
    calor = Image.fromarray(np.uint8(color * 255))
    base = imagen_64.resize((tamano, tamano), Image.BILINEAR)
    return Image.blend(base, calor, alpha=0.45)


# ===========================================================================
# 7. PIPELINE COMPLETO PARA UNA IMAGEN
# ===========================================================================
@st.cache_data(show_spinner=False, max_entries=200)
def analizar_imagen(datos: bytes, ruta_modelo: str, con_gradcam: bool) -> dict:
    """
    Ejecuta leer -> preprocesar -> predecir (-> Grad-CAM) para una imagen.
    @st.cache_data guarda el resultado: si Streamlit se vuelve a ejecutar (por ejemplo, al mover
    un control), las imágenes ya analizadas no se recalculan.
    """
    sesion = cargar_modelo(ruta_modelo)
    imagen, detalles = leer_imagen(datos)
    lote, imagen_64 = preprocesar_imagen(imagen)
    resultado = predecir(sesion, lote)

    gradcam = None
    if con_gradcam:
        try:
            gradcam = generar_gradcam(sesion, lote, imagen_64)
        except Exception:
            gradcam = None   # el mapa es un extra: si fallara, la predicción se muestra igual

    vista = imagen.convert("RGB")
    vista.thumbnail((900, 900))   # copia liviana solo para mostrar (la predicción ya se hizo)

    resultado.update(
        imagen_original=vista,
        imagen_64=imagen_64,
        gradcam=gradcam,
        detalles=detalles,
        forma=lote.shape,
        rango=(float(lote.min()), float(lote.max())),
    )
    return resultado


# ===========================================================================
# 8. PRESENTACIÓN DE RESULTADOS
# ===========================================================================
def mostrar_resultados(nombre: str, resultado: dict, etiqueta_real: str | None = None):
    """Tarjeta con: imagen ingresada, lo que ve el modelo, Grad-CAM, clase predicha, confianza y probabilidades."""
    clase = resultado["clase"]
    confianza = resultado["confianza"]
    d = resultado["detalles"]

    with st.container(border=True):
        st.markdown(f"##### 🖼️ {nombre}")
        anchos = [1, 1, 1, 1.4] if resultado["gradcam"] is not None else [1, 1, 1.4]
        columnas = st.columns(anchos, gap="medium")

        columnas[0].image(resultado["imagen_original"], width="stretch",
                          caption=f"Imagen ingresada · {d['ancho']}×{d['alto']} px")
        # NEAREST al agrandar para que se vean los píxeles reales que recibe la red
        columnas[1].image(resultado["imagen_64"].resize((256, 256), Image.NEAREST), width="stretch",
                          caption="Lo que ve el modelo · 64×64 RGB")
        if resultado["gradcam"] is not None:
            columnas[2].image(resultado["gradcam"], width="stretch",
                              caption="Grad-CAM · rojo = zonas más influyentes")

        with columnas[-1]:
            st.markdown(f"### :{COLORES[clase]}[{ETIQUETAS[clase]}]")
            st.metric("Confianza", f"{confianza:.1%}", border=True)
            for c in CLASS_NAMES:
                p = resultado["probabilidades"][c]
                st.progress(p, text=f"{ETIQUETAS[c]} ({c}): **{p:.1%}**")

            if confianza < UMBRAL_CONFIANZA:
                st.warning("Confianza baja: el modelo duda entre ambas clases.", icon="⚠️")
            if etiqueta_real is not None:
                if etiqueta_real == clase:
                    st.success(f"Etiqueta real: **{ETIQUETAS[etiqueta_real]}** → acierto", icon="✅")
                else:
                    st.error(f"Etiqueta real: **{ETIQUETAS[etiqueta_real]}** → el modelo se equivocó", icon="❌")
            st.caption(f"⏱️ Inferencia: {resultado['tiempo_ms']:.0f} ms")

        with st.expander("🔎 Detalle del preprocesamiento (igual al entrenamiento)"):
            pasos = pd.DataFrame([
                ("Archivo recibido", f"{d['formato']} · {d['peso_kb']:.0f} KB"),
                ("Imagen original", f"{d['ancho']}×{d['alto']} px · modo {d['modo']}"),
                ("Rotación EXIF (fotos de celular)", "corregida" if d["rotada"] else "no tenía"),
                ("1. convert('RGB')", f"{d['modo']} → RGB (3 canales)"),
                ("2. resize(64×64, BILINEAR)", f"{d['ancho']}×{d['alto']} → 64×64"),
                ("3. np.asarray → float32", f"valores entre {resultado['rango'][0]:.0f} y {resultado['rango'][1]:.0f} "
                                            "(sin dividir: Rescaling(1/255) está dentro del modelo)"),
                ("4. expand_dims → lote", f"forma {resultado['forma']}"),
                ("Salida softmax", " · ".join(f"P({c}) = {p:.4f}" for c, p in resultado["probabilidades"].items())),
            ], columns=["Paso", "Detalle"])
            st.table(pasos, hide_index=True)


def mostrar_error(nombre: str, mensaje: str):
    """Tarjeta de error: la imagen se omite, pero la app sigue funcionando con las demás."""
    with st.container(border=True):
        st.error(f"**{nombre}** — {mensaje}", icon="🚫")


def calcular_f1_macro(reales: list, predichas: list) -> float:
    """F1 de cada clase = 2·VP / (2·VP + FP + FN); el F1-macro es el promedio simple (misma métrica del notebook)."""
    f1s = []
    for c in CLASS_NAMES:
        vp = sum(r == c and p == c for r, p in zip(reales, predichas))
        fp = sum(r != c and p == c for r, p in zip(reales, predichas))
        fn = sum(r == c and p != c for r, p in zip(reales, predichas))
        f1s.append(2 * vp / (2 * vp + fp + fn) if (vp + fp + fn) else 0.0)
    return float(np.mean(f1s))


def mostrar_resumen(filas: list, pares: list, clave: str):
    """Resumen de todas las imágenes: contadores, métricas (si hay etiqueta real), tabla y descarga CSV."""
    st.subheader("📊 Resumen del análisis")
    ok = [f for f in filas if f["Estado"] == "OK"]
    c = st.columns(4)
    c[0].metric("Imágenes", len(filas), border=True)
    c[1].metric("Con tumor", sum(f["Predicción"] == ETIQUETAS["yes"] for f in ok), border=True)
    c[2].metric("Sin tumor", sum(f["Predicción"] == ETIQUETAS["no"] for f in ok), border=True)
    c[3].metric("No procesadas", len(filas) - len(ok), border=True)

    # Si las imágenes tienen etiqueta real (ejemplos del set de prueba), se calculan métricas
    if pares:
        reales = [r for r, _ in pares]
        predichas = [p for _, p in pares]
        aciertos = sum(r == p for r, p in pares)
        m1, m2, m3 = st.columns([1, 1, 2])
        m1.metric("Accuracy", f"{aciertos / len(pares):.2%}", help=f"{aciertos} aciertos de {len(pares)}", border=True)
        m2.metric("F1-macro", f"{calcular_f1_macro(reales, predichas):.4f}", border=True,
                  help="Métrica principal elegida en el notebook (no la engaña el desbalance de clases)")
        matriz = pd.crosstab(pd.Series(reales), pd.Series(predichas)).reindex(
            index=CLASS_NAMES, columns=CLASS_NAMES, fill_value=0)
        matriz.index = [f"Real: {ETIQUETAS[c]}" for c in CLASS_NAMES]
        matriz.columns = [f"Predicho: {ETIQUETAS[c]}" for c in CLASS_NAMES]
        m3.markdown("**Matriz de confusión**")
        m3.table(matriz)

    tabla = pd.DataFrame(filas)
    st.dataframe(tabla, hide_index=True, width="stretch", placeholder="—", column_config={
        "Confianza (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
    })
    st.download_button("⬇️ Descargar resultados (CSV)", tabla.to_csv(index=False).encode("utf-8-sig"),
                       file_name="resultados_neuroscan.csv", mime="text/csv", key=f"csv_{clave}")


def procesar_imagenes(imagenes: list, ruta_modelo: str, con_gradcam: bool, clave: str):
    """
    Recorre la lista [(nombre, bytes, etiqueta_real)] y muestra un resultado por imagen.
    Cada imagen va en su propio try/except: un archivo dañado NO detiene el análisis de las demás.
    """
    zona_resumen = st.container()     # se rellena al final, pero aparece arriba de las tarjetas
    filas, pares = [], []
    barra = st.progress(0.0)

    for i, (nombre, datos, etiqueta_real) in enumerate(imagenes, start=1):
        barra.progress(i / len(imagenes), text=f"Analizando {i}/{len(imagenes)}: {nombre}")
        fila = {"Archivo": nombre, "Predicción": "—", "Confianza (%)": None,
                "P(sin tumor)": None, "P(con tumor)": None, "Estado": "OK"}
        if etiqueta_real is not None:
            fila["Etiqueta real"] = ETIQUETAS[etiqueta_real]

        try:
            resultado = analizar_imagen(datos, ruta_modelo, con_gradcam)
        except ImagenInvalidaError as error:          # errores esperados: mensaje claro
            mostrar_error(nombre, str(error))
            fila["Estado"] = f"Error: {error}"
        except Exception as error:                    # red de seguridad: cualquier otro problema
            mostrar_error(nombre, f"Error inesperado al procesar la imagen ({type(error).__name__}: {error}).")
            fila["Estado"] = "Error inesperado"
        else:
            mostrar_resultados(nombre, resultado, etiqueta_real)
            fila.update({
                "Predicción": ETIQUETAS[resultado["clase"]],
                "Confianza (%)": round(resultado["confianza"] * 100, 1),
                "P(sin tumor)": round(resultado["probabilidades"]["no"], 4),
                "P(con tumor)": round(resultado["probabilidades"]["yes"], 4),
            })
            if etiqueta_real is not None:
                fila["¿Acierto?"] = "✅" if etiqueta_real == resultado["clase"] else "❌"
                pares.append((etiqueta_real, resultado["clase"]))
        filas.append(fila)

    barra.empty()
    if len(filas) > 1:
        with zona_resumen:
            mostrar_resumen(filas, pares, clave)


# ===========================================================================
# 9. SECCIONES DE LA INTERFAZ
# ===========================================================================
def mostrar_barra_lateral() -> bool:
    """Opciones de la barra lateral. Devuelve si se muestra el mapa Grad-CAM."""
    with st.sidebar:
        st.header("⚙️ Configuración")
        con_gradcam = st.toggle("Mapa de atención (Grad-CAM)", value=True,
                                help="Muestra qué zonas de la imagen influyeron más en la predicción")
        # En la nube (Streamlit Community Cloud) la app ya tiene una dirección pública: el dato de la red local
        # solo tiene sentido cuando la app corre en este PC.
        if not st.context.headers.get("Host", "").endswith(".streamlit.app"):
            ip = obtener_ip_local()
            if ip:
                st.caption("📱 Abrir desde el celular (misma WiFi):")
                st.code(f"http://{ip}:{st.get_option('server.port')}", language=None)
    return con_gradcam


def obtener_ip_local() -> str | None:
    """IP de este PC en la red local, para abrir la app desde el celular conectado a la misma WiFi."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))    # no envía datos: solo hace que Windows elija la red activa
            return s.getsockname()[0]
    except OSError:
        return None


def mostrar_ficha_tecnica(contrato: dict, ruta_modelo: Path):
    """Ficha del modelo cargado: datos del contrato generado en el NB07 a partir de MI archivo .keras."""
    capas = contrato["arquitectura"]
    with st.sidebar:
        st.divider()
        st.subheader("🧠 Ficha del modelo")
        n_conv = sum(capa["tipo"].startswith("Conv2D") for capa in capas)
        parametros = f"{contrato['parametros']:,}".replace(",", ".")   # 110018 -> "110.018"
        st.markdown(
            f"- **Parámetros:** {parametros}\n"
            f"- **Entrada:** {IMG_SIZE[0]}×{IMG_SIZE[1]}×3 (RGB, píxeles 0–255)\n"
            f"- **Archivo:** `{ruta_modelo.name}` (exportado de `cnn_mejorado.keras`)\n"
            f"- **Huella MD5:** `{calcular_huella(str(ruta_modelo))}`\n"
            f"- **Capas convolucionales:** {n_conv} (32 → 64 → 128 filtros)\n"
            f"- **Salida:** {capas[-1]['forma_salida'][-1]} neuronas · `{capas[-1]['tipo']}`\n"
            f"- **Clases:** `0 = no` (sin tumor) · `1 = yes` (con tumor)\n"
            f"- **Motor:** ONNX Runtime {ort.__version__}"
        )
        info = contrato.get("entrenamiento")
        if info:
            st.markdown(f"- **Entrenado con:** `{info['script']}` · {info['epocas_entrenadas']} épocas "
                        f"(mejores pesos: época {info['mejor_epoca']})")
            st.caption(f"Desempeño en TEST ({info['datos']['test']} imágenes que el modelo nunca vio)")
            m = st.columns(2)
            for i, (nombre, valor) in enumerate(info["test"].items()):
                m[i % 2].metric(nombre, f"{valor:.2f}" if nombre == "F1-macro" else f"{valor:.0%}")
        validacion = contrato.get("validacion_onnx")
        if validacion:
            st.caption(f"✔️ ONNX validado contra el .keras: misma clase en {validacion['misma_clase']} imágenes "
                       f"de TEST (diferencia máx. {validacion['diferencia_maxima']:.0e}).")
        st.divider()
        st.caption("⚕️ Proyecto académico. No es un dispositivo médico ni reemplaza el diagnóstico de un profesional.")


def listar_ejemplos() -> list:
    """Imágenes del set de TEST copiadas por preparar_ejemplos.py: [(clase_real, ruta), ...]."""
    ejemplos = []
    for clase in CLASS_NAMES:
        carpeta = CARPETA_EJEMPLOS / clase
        if carpeta.is_dir():
            ejemplos += [(clase, f) for f in sorted(carpeta.iterdir()) if f.suffix.lower().lstrip(".") in EXTENSIONES]
    return ejemplos


def mostrar_como_funciona(contrato: dict):
    """Pestaña explicativa: flujo de la app, preprocesamiento y arquitectura (del contrato del NB07)."""
    st.subheader("Flujo de la aplicación")
    pasos = [
        ("1️⃣ Carga del modelo", "`onnxruntime.InferenceSession()` abre `modelo_cnn.onnx`: mi CNN con **los pesos "
                               "aprendidos**, exportada en el NB07. `@st.cache_resource` la carga una sola vez."),
        ("2️⃣ Preprocesamiento", "RGB → 64×64 bilinear → float32 [0, 255] → lote (1, 64, 64, 3). "
                               "**Los mismos pasos que en el entrenamiento** (ver `model_contract.json`)."),
        ("3️⃣ Inferencia", "`sesion.run()` → softmax con 2 probabilidades que suman 1. "
                         "`argmax` elige la clase; su probabilidad es la confianza."),
        ("4️⃣ Resultados", "Imagen ingresada, lo que ve la red, clase predicha, % de confianza, "
                         "probabilidad de cada clase y mapa Grad-CAM."),
    ]
    for columna, (titulo, texto) in zip(st.columns(4), pasos):
        with columna.container(border=True, height="stretch"):
            st.markdown(f"**{titulo}**")
            st.markdown(texto)

    st.subheader("Preprocesamiento: entrenamiento vs. app")
    st.table(pd.DataFrame([
        ("Canales de color", "convert('RGB') → 3 canales", "igual"),
        ("Tamaño", "resize((64, 64), BILINEAR)", "igual"),
        ("Tipo y rango", "float32, píxeles 0–255", "igual"),
        ("Normalización", "Rescaling(1/255) dentro del modelo", "igual (va dentro del .onnx; no se divide fuera)"),
        ("Data augmentation", "Flip, rotación ±10 %, zoom ±10 %, brillo ±20 %, contraste ±20 % (solo entrenando)",
         "no se exporta al .onnx (solo sirve al entrenar)"),
        ("Orden de clases", "['no', 'yes'] → 0 = sin tumor, 1 = con tumor", "igual (class_names.json)"),
        ("Formato del modelo", "cnn_mejorado.keras (Keras + PyTorch)",
         "modelo_cnn.onnx (ONNX Runtime) · mismas predicciones"),
        ("Rotación EXIF", "— (el dataset no tiene etiquetas EXIF)", "se corrige (solo afecta a fotos de celular)"),
    ], columns=["Aspecto", "Entrenamiento (entrenar_mejorado.py)", "Esta app"]), hide_index=True)

    st.subheader("Arquitectura (del contrato generado en el NB07)")
    capas = [(c["capa"], c["tipo"], "(" + ", ".join(str(d) for d in c["forma_salida"]) + ")",
              f"{c['parametros']:,}".replace(",", ".")) for c in contrato["arquitectura"]]
    st.table(pd.DataFrame(capas, columns=["Capa", "Tipo", "Forma de salida", "Parámetros"]), hide_index=True)
    st.caption(f"Total: {contrato['parametros']:,} parámetros entrenables".replace(",", "."))


# ===========================================================================
# 10. PROGRAMA PRINCIPAL
# ===========================================================================
def main():
    st.set_page_config(page_title="NeuroScan MRI", page_icon="🧠", layout="wide")
    st.title("🧠 NeuroScan MRI")
    st.markdown("**Detección de tumores cerebrales en resonancias magnéticas** con una CNN propia, entrenada "
                "desde cero. Clasificación binaria: *con tumor* / *sin tumor*.")

    con_gradcam = mostrar_barra_lateral()
    ruta_modelo = MODELO

    # Si el modelo o su contrato no se pueden cargar, se informa y se detiene la app de forma controlada
    try:
        _, contrato = cargar_metadatos()
        cargar_modelo(str(ruta_modelo))
    except Exception as error:
        st.error(f"No se pudo cargar el modelo `{ruta_modelo.name}` o su contrato: {error}", icon="🚫")
        st.stop()
    mostrar_ficha_tecnica(contrato, ruta_modelo)

    tab_subir, tab_ejemplos, tab_info = st.tabs(
        ["📤 Analizar mis imágenes", "🧪 Ejemplos del set de prueba", "📘 Cómo funciona"])

    # --- Pestaña 1: imágenes del usuario (por ejemplo, fotos tomadas con el celular) ---
    with tab_subir:
        # Sin filtro "type": en Android, Chrome a veces descarta en silencio fotos de la galería por su nombre o
        # tipo. El formato real se valida igual en leer_imagen() (revisa el CONTENIDO: solo JPG/PNG).
        archivos = st.file_uploader(
            "Sube una o varias imágenes de resonancia magnética (JPG o PNG)", accept_multiple_files=True,
            help="Sirven fotos tomadas con el celular: se corrige la rotación y se ajustan tamaño y canales "
                 "automáticamente. Si el archivo no es JPG/PNG, la app lo avisa y sigue con los demás.")

        # Cámara dentro de la página: la foto no se pierde al cambiar de app (problema común en Android)
        usar_camara = st.toggle("📷 Tomar una foto con la cámara",
                                help="Abre la cámara dentro de la página. En el celular puedes cambiar a la "
                                     "cámara trasera con el botón de la vista previa.")
        foto = st.camera_input("Encuadra la resonancia para que llene la foto", key="camara") if usar_camara else None

        imagenes = [(a.name, a.getvalue(), None) for a in archivos or []]
        if foto is not None:
            imagenes.append(("foto_camara.jpg", foto.getvalue(), None))
        if imagenes:
            procesar_imagenes(imagenes, str(ruta_modelo), con_gradcam, clave="subidas")
        else:
            st.info("Usa el botón **Upload** para subir imágenes (puedes subir varias a la vez) o activa "
                    "**📷 Tomar una foto con la cámara**.", icon="👆")

    # --- Pestaña 2: imágenes del set de TEST (el modelo nunca las vio al entrenar) ---
    with tab_ejemplos:
        ejemplos = listar_ejemplos()
        if not ejemplos:
            st.warning("No se encontró la carpeta `ejemplos/`. Ejecuta `preparar_ejemplos.py` para crearla.")
        else:
            st.markdown(f"Imágenes del **conjunto de TEST** ({len(ejemplos)} imágenes, mismo split del notebook: "
                        "estratificado con semilla 42). El modelo **nunca las vio** durante el entrenamiento "
                        "(tampoco copias duplicadas de ellas) y conocemos su **etiqueta real**, así que podemos "
                        "comprobar aciertos y errores.")
            todas = st.toggle(f"Evaluar el set de prueba completo ({len(ejemplos)} imágenes)")
            if todas:
                seleccion = ejemplos
            else:
                por_defecto = [e for e in ejemplos if e[0] == "no"][:2] + [e for e in ejemplos if e[0] == "yes"][:2]
                seleccion = st.multiselect("Elige imágenes de ejemplo", ejemplos, default=por_defecto,
                                           format_func=lambda e: f"{ETIQUETAS[e[0]]} · {e[1].name}")
            if seleccion:
                imagenes = [(f.name, f.read_bytes(), clase) for clase, f in seleccion]
                procesar_imagenes(imagenes, str(ruta_modelo), con_gradcam, clave="ejemplos")

    # --- Pestaña 3: explicación técnica ---
    with tab_info:
        mostrar_como_funciona(contrato)


if __name__ == "__main__":
    main()
