# Paquete privado de recursos — Proyecto PIA

IMPORTANTE: estos recursos no deben subirse al repositorio público.

## 1. Modelos YOLO

- best.pt: mejor modelo obtenido.
- last.pt: último estado del entrenamiento.
- Otros .pt: modelos experimentales cuando sean necesarios.

Claude debe solicitar el modelo específico que necesite y explicar qué evaluación realizará.

## 2. Dataset

- data.yaml: configuración de clases y rutas.
- Imágenes de entrenamiento.
- Imágenes de validación.
- Imágenes de prueba.
- Etiquetas correspondientes.
- Dataset comprimido cuando sea necesario reproducir el entrenamiento.

## 3. Resultados del entrenamiento

- results.csv: evolución de métricas.
- args.yaml: parámetros del entrenamiento.
- Matriz de confusión.
- Curvas de entrenamiento.
- Imágenes de predicciones.
- Logs de entrenamiento.

## 4. Información del entorno

- Versión de Python.
- Versión de PyTorch.
- Versión de Ultralytics.
- Modelo de GPU.
- Memoria disponible.
- Comando de entrenamiento utilizado.

## 5. Cómo compartir

Los recursos privados se compartirán mediante:
- Google Drive privado.
- OneDrive privado.
- Transferencia directa de archivos.

No utilizar el repositorio público para almacenar estos recursos.

## 6. Reglas para Claude

- Pedir solamente los archivos necesarios.
- No solicitar contraseñas, tokens ni claves API.
- No sobrescribir modelos originales.
- No modificar datasets originales.
- No iniciar entrenamientos largos sin autorización.
- Documentar qué archivos recibió y cómo los utilizó.

## 7. Evaluación de modelos

Cuando se solicite evaluar un modelo, revisar:
- Precision.
- Recall.
- mAP50.
- mAP50-95.
- Falsos positivos.
- Falsos negativos.
- Matriz de confusión.
- Calidad visual de las detecciones.

El objetivo final es detectar correctamente las rejas y las botellas asociadas a cada una.
