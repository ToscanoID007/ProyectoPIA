# Arquitectura actual

## Aplicacion de escritorio

El punto de entrada es `PIA_Vision/app/main.py`.

### Flujo actual
1. Se inicia la interfaz PySide6.
2. Se crea un trabajador de camara basado en QThread.
3. OpenCV intenta abrir la camara mediante DirectShow y utiliza Media Foundation como alternativa.
4. El usuario selecciona un modelo YOLO en formato PT.
5. Ultralytics ejecuta la inferencia sobre los fotogramas.
6. La interfaz recibe y muestra los fotogramas procesados.

### Componentes
- PySide6: interfaz grafica.
- QThread y Signal: ejecucion asincrona y comunicacion con la interfaz.
- OpenCV: captura y conversion de imagenes.
- Ultralytics: carga e inferencia YOLO.
- PyTorch: ejecucion del modelo.

## Entrenamiento y ejecucion

El entorno principal de desarrollo y entrenamiento utiliza PyTorch con CUDA.
La aplicacion distribuible mantiene un entorno separado con PyTorch CPU.

Esta separacion permite aprovechar la GPU durante el entrenamiento sin
hacer obligatoria una GPU NVIDIA en el equipo donde se ejecute la aplicacion.
