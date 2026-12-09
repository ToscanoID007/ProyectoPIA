# Justificacion tecnologica

| Tecnologia | Uso | Justificacion |
|---|---|---|
| Python | Lenguaje principal | Ecosistema de vision artificial y aprendizaje profundo |
| Ultralytics YOLO26 | Deteccion | Framework de deteccion de objetos y exportacion de resultados |
| PyTorch | Inferencia y entrenamiento | Motor de aprendizaje profundo con soporte CUDA |
| OpenCV | Captura y procesamiento | Acceso a camaras y manipulacion de fotogramas |\n| ByteTrack | Seguimiento de objetos | Mantiene identificadores entre fotogramas y permite distinguir objetos individuales |
| PySide6 | Interfaz | Aplicacion de escritorio multiplataforma |
| QThread | Concurrencia | Evita bloquear la interfaz durante captura e inferencia |
| PyInstaller | Distribucion | Empaquetado de la aplicacion para Windows |
| UV | Dependencias | Gestion reproducible de paquetes y entornos Python |

## Entornos separados

El entorno principal utiliza PyTorch 2.14.1+cu130 y Torchvision 0.29.1+cu130.
El entorno de PIA Vision utiliza PyTorch 2.15.0+cpu y Torchvision 0.29.2+cpu.

La separacion responde a dos necesidades diferentes:
aprovechar aceleracion CUDA durante el entrenamiento y facilitar la ejecucion
de la aplicacion en computadoras sin GPU NVIDIA.

## Seguimiento de objetos

Se integra ByteTrack mediante el sistema de seguimiento de Ultralytics.
Se utiliza una configuracion personalizada en `PIA_Vision/app/trackers/bytetrack_pia.yaml`.

La configuracion inicial utiliza:
- `track_high_thresh: 0.25`
- `track_low_thresh: 0.05`
- `new_track_thresh: 0.25`
- `track_buffer: 90`
- `match_thresh: 0.90`
- `fuse_score: true`

La configuracion prioriza recuperar identidades cuando una deteccion desaparece
temporalmente. Los valores son iniciales y se calibraran con el nuevo modelo BBX.

## Salida de resultados

| Tecnologia | Uso | Justificacion |
|---|---|---|
| JSON | Exportacion del conteo actual | Formato ligero, interoperable y facil de consumir por otros sistemas |

La aplicacion genera `output/current_count.json` con el numero actual
de rejas, las botellas asignadas a cada reja y los totales generales.
El archivo se actualiza cada 0.5 segundos durante el procesamiento.
