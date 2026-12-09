# PIA Vision — Transferencia técnica

**Estado:** Desarrollo activo  
**Fecha:** 9 de diciembre de 2026

## 1. Objetivo

Aplicación de visión artificial para detectar rejas y botellas mediante cámara, asociar las botellas a cada reja y generar un conteo de objetos presentes.

Formato esperado:

```json
{
  "rejas": [
    {"id": 1, "botellas": 7},
    {"id": 2, "botellas": 5}
  ],
  "total_rejas": 2,
  "total_botellas": 12
}
```

El conteo es actual, no histórico.

## 2. Tecnologías

- Python 3.12.9
- PySide6 6.12.1
- OpenCV 5.1.0
- Ultralytics 8.4.226
- PyTorch CPU 2.15.0
- ByteTrack
- PyInstaller

La aplicación utiliza un entorno CPU independiente del entorno CUDA de entrenamiento. El entrenamiento se realiza en una NVIDIA RTX 4050 Laptop mediante uv.

## 3. Estructura de la aplicación

- `app/main.py`: interfaz, cámara, inferencia y exportación JSON.
- `app/roi_editor.py`: editor del área de interés.
- `app/trackers/reja_tracker.py`: seguimiento temporal de rejas.
- `app/trackers/bottle_tracker.py`: seguimiento temporal de botellas.
- `app/trackers/association.py`: asociación y estabilización.
- `app/trackers/bytetrack_pia.yaml`: configuración ByteTrack.
- `tests/test_association.py`: pruebas automatizadas.
- `config/`: configuración local.
- `output/`: resultados JSON.
- `models/`: modelos locales.
- `captures/`: capturas.
- `docs/`: documentación.

## 4. Funciones implementadas

1. Inicio automático de cámara mediante OpenCV.
2. Selección de modelos `.pt` desde el explorador de Windows.
3. Persistencia local de la ruta del modelo.
4. Editor de ROI poligonal.
5. Guardado y carga de ROI.
6. Filtrado espacial mediante el punto inferior central de cada caja.
7. Seguimiento independiente de rejas y botellas.
8. Asociación espacial entre botellas y rejas.
9. Estabilización temporal de asociaciones.
10. Estados visuales: verde (asignada), amarillo (ambigua), rojo (fuera).
11. Identificadores visuales consecutivos R1, R2, etc.
12. Exportación del conteo actual a `output/current_count.json`.

## 5. Parámetros actuales

- Memoria de rejas: 2.0 segundos.
- Memoria de botellas: 0.7 segundos.
- Estabilización: 0.5 segundos.
- Superposición mínima: 0.20.
- Margen mínimo: 0.08.
- Resolución inicial de cámara: 640 × 480.

Son parámetros provisionales, todavía pendientes de calibración en escena real.

## 6. Ejecutar la aplicación

Desde la carpeta `PIA_Vision`:

```powershell
.\.venv\Scripts\python.exe .\app\main.py
```

## 7. Ejecutar las pruebas

```powershell
.\.venv\Scripts\python.exe -m py_compile .\app\main.py .\app\trackers\association.py

.\.venv\Scripts\python.exe -m unittest discover -s .\tests -v
```

Último resultado conocido: 9 pruebas aprobadas.

## 8. Limitaciones conocidas

- La asociación usa cajas delimitadoras, no geometría tridimensional.
- Las botellas pueden estar inclinadas, apiladas y parcialmente ocultas.
- ByteTrack puede cambiar identificadores entre fotogramas.
- La superposición de cajas puede provocar asociaciones ambiguas.
- Los parámetros de asociación aún no están calibrados.
- La integración visual y el conteo requieren validación con cámara real.

No afirmar que el sistema funciona correctamente en condiciones reales hasta realizar esas pruebas.

## 9. Próximas etapas

### A. Validación real
- Probar cámara y selección de modelo.
- Comprobar ROI.
- Verificar cajas, colores y conteos.
- Comparar JSON con objetos presentes.

### B. Mejorar asociación
- Evaluar botellas inclinadas y apiladas.
- Reducir duplicados.
- Mejorar la relación espacial entre botellas y rejas.
- Evitar fluctuaciones del conteo.

### C. Modelo definitivo
- Evaluar entrenamiento YOLO26 BBX.
- Revisar métricas por clase.
- Probar `best.pt` en la aplicación.

### D. Distribución
- Revisar dependencias.
- Generar ejecutable con PyInstaller.
- Probar en Windows 11 sin entorno de desarrollo.
- Preparar ZIP para usuarios no técnicos.

### E. ESP32-S3-CAM
La ESP32 será fuente de vídeo. La inferencia se ejecutará en la computadora.

## 10. Reglas para desarrolladores

- No interrumpir entrenamientos activos.
- No mezclar dependencias CPU y CUDA sin justificación.
- No incluir datasets, modelos, capturas ni entornos virtuales en Git.
- Ejecutar pruebas después de modificar asociación.
- Revisar `git diff` antes de cada commit.
- Documentar cambios arquitectónicos.
- Distinguir entre funciones implementadas y funciones validadas físicamente.

## 11. Historial Git

- `8b1702a`: documentación inicial de transferencia.
- `a329c41`: estados visuales de asociación.
- `5af1529`: seguimiento, asociación y exportación JSON.
- `a40f62c`: editor ROI y filtro espacial.
- `405cff4`: documentación técnica inicial.
- `5317c2a`: configuración inicial.

Rama actual: `main`.

## 12. Instrucciones para continuar

Antes de modificar el código:

1. Leer este documento y el README.
2. Inspeccionar la implementación actual.
3. Ejecutar las pruebas existentes.
4. Identificar las limitaciones.
5. Proponer cambios pequeños.
6. Validar cada cambio antes de continuar.

**Prioridad:** conseguir un conteo confiable de botellas por reja en una escena real, sin duplicados.
