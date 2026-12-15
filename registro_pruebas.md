# Registro de pruebas — NeuroScan MRI

Generado por `verificar_app.py` el 2026-12-15 18:01. Modelo de la app: `modelo_cnn.onnx` (ONNX Runtime), comparado con `cnn_mejorado.keras` (Keras).

## 1. Fidelidad al entrenamiento (38 imágenes de TEST)

| Criterio | Resultado |
|---|---|
| Píxeles de entrada idénticos (entrenamiento vs app) | sí |
| Diferencia máxima de probabilidad Keras vs ONNX | 1.19e-07 (tolerancia 0.001) |
| Misma clase predicha | 38/38 |
| Accuracy app / entrenamiento | 0.7632 / 0.7632 |
| F1-macro app / entrenamiento | 0.7415 / 0.7415 |
| **Resultado** | **COINCIDE ✅** |

## 2. Predicciones por imagen (app con ONNX)

| Imagen | Clase real | Clase predicha | Confianza | ¿Acierto? |
|---|---|---|---|---|
| 11 no.jpg | no | no | 97.2% | ✅ |
| 23 no.jpg | no | yes | 72.9% | ❌ |
| 29 no.jpg | no | no | 53.9% | ✅ |
| 3 no.jpg | no | no | 61.2% | ✅ |
| 31 no.jpg | no | yes | 80.3% | ❌ |
| N15.jpg | no | yes | 53.8% | ❌ |
| N16.jpg | no | yes | 69.6% | ❌ |
| N3.jpg | no | yes | 60.5% | ❌ |
| no 7.jpeg | no | no | 69.0% | ✅ |
| no 9.png | no | no | 97.0% | ✅ |
| no 97.jpg | no | no | 66.5% | ✅ |
| No11.jpg | no | no | 69.0% | ✅ |
| No12.jpg | no | yes | 60.1% | ❌ |
| No14.jpg | no | no | 66.7% | ✅ |
| No17.jpg | no | no | 75.4% | ✅ |
| Y1.jpg | yes | yes | 64.0% | ✅ |
| Y102.jpg | yes | yes | 57.4% | ✅ |
| Y109.JPG | yes | yes | 81.4% | ✅ |
| Y148.JPG | yes | yes | 77.5% | ✅ |
| Y15.jpg | yes | yes | 80.8% | ✅ |
| Y157.JPG | yes | yes | 68.8% | ✅ |
| Y159.JPG | yes | yes | 76.2% | ✅ |
| Y160.JPG | yes | yes | 52.3% | ✅ |
| Y164.JPG | yes | yes | 71.8% | ✅ |
| Y170.JPG | yes | yes | 80.7% | ✅ |
| Y194.jpg | yes | no | 58.4% | ❌ |
| Y244.JPG | yes | yes | 73.3% | ✅ |
| Y252.jpg | yes | yes | 63.3% | ✅ |
| Y35.jpg | yes | no | 84.0% | ❌ |
| Y37.jpg | yes | yes | 77.3% | ✅ |
| Y39.jpg | yes | yes | 73.0% | ✅ |
| Y4.jpg | yes | yes | 57.0% | ✅ |
| Y60.jpg | yes | yes | 74.3% | ✅ |
| Y70.jpg | yes | yes | 72.9% | ✅ |
| Y75.JPG | yes | yes | 82.0% | ✅ |
| Y76.jpg | yes | yes | 76.7% | ✅ |
| Y95.jpg | yes | no | 84.7% | ❌ |
| Y97.JPG | yes | yes | 65.4% | ✅ |

## 3. Manejo de errores y fotos de celular (carpeta `pruebas/`)

| Archivo | Esperado | Resultado | ¿OK? |
|---|---|---|---|
| error_archivo_vacio.jpg | rechazo con mensaje | ERROR controlado: El archivo está vacío (0 bytes). | ✅ |
| error_gif_disfrazado.jpg | rechazo con mensaje | ERROR controlado: El contenido real del archivo es GIF, no JPG/PNG. | ✅ |
| error_imagen_gigante.png | rechazo con mensaje | ERROR controlado: La imagen es demasiado grande para procesarla de forma segura. | ✅ |
| error_jpeg_cortado.jpg | rechazo con mensaje | ERROR controlado: La imagen está dañada o incompleta (image file is truncated (1 bytes not processed)). | ✅ |
| error_no_es_imagen.jpg | rechazo con mensaje | ERROR controlado: El archivo no es una imagen válida (su contenido no es JPG ni PNG). | ✅ |
| ok_foto_celular_con_tumor.jpg | se procesa | OK    3024x4032 RGB  rotada=True  -> yes (82.7%) | ✅ |
| ok_foto_celular_sin_tumor.jpg | se procesa | OK    3024x4032 RGB  rotada=True  -> no (53.8%) | ✅ |
| ok_mri_con_transparencia.png | se procesa | OK    180x218 RGBA rotada=False -> yes (64.0%) | ✅ |
| ok_mri_escala_grises.png | se procesa | OK    300x168 L    rotada=False -> no (97.2%) | ✅ |

## 4. Pruebas en la URL pública

App desplegada en Streamlit Community Cloud: https://neuroscan-mri-pablo.streamlit.app

| Fecha | Prueba | Resultado esperado | Resultado obtenido | ¿OK? |
|---|---|---|---|---|
| 2026-12-15 | La URL abre la app | Se ve el título NeuroScan MRI | Abre en ~8 s con el título, las 3 pestañas y la ficha del modelo (huella MD5 `478cd98e0917`, la misma del archivo local). Sin errores | ✅ |
| 2026-12-15 | Subir una imagen **con tumor** (`Y97.JPG`) | Clase, confianza y probabilidades | **Con tumor 65,4 %** (sin tumor 34,6 %) + Grad-CAM. Igual que en local | ✅ |
| 2026-12-15 | Subir una imagen **sin tumor** (`no 9.png`) | Clase, confianza y probabilidades | **Sin tumor 97,0 %** (con tumor 3,0 %) + Grad-CAM. Igual que en local | ✅ |
| 2026-12-15 | Subir un archivo que no es imagen (`error_no_es_imagen.jpg`) | Mensaje de error, la app no se cae | "El archivo no es una imagen válida (su contenido no es JPG ni PNG)". La app sigue funcionando | ✅ |
| 2026-12-15 | Pestaña *Ejemplos* → set completo | Accuracy 76,32 % · F1-macro 0,7415 | 38 imágenes · **Accuracy 76,32 % · F1-macro 0,7415** · 9 mal clasificadas (6 + 3, como la matriz de confusión) · 11 s | ✅ |
| 2026-12-15 | Pantalla de celular (iPhone 13) + foto de celular de 12 MP (`ok_foto_celular_con_tumor.jpg`) | Se ve bien y clasifica | Diseño en una columna, sin desplazamiento horizontal · **Con tumor 82,7 %**, igual que en local | ✅ |

Pruebas hechas con Google Chrome automatizado (Playwright) sobre la URL pública. Capturas: `capturas/nube_01_inicio.png`
a `capturas/nube_07_celular_resultado.png`.
