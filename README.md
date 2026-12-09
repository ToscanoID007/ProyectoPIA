# Proyecto PIA Vision

Sistema de vision artificial para detectar rejas y botellas sobre una plataforma.

## Objetivo
Desarrollar una aplicacion de escritorio que capture video, detecte objetos,
delimite una region de interes y permita contabilizar objetos dentro de ella.

## Tecnologias
- Python 3.12
- Ultralytics YOLO26
- PyTorch y Torchvision
- OpenCV
- PySide6
- PyInstaller
- UV para gestion del entorno de desarrollo

## Estructura
- `train_bbx.py`: entrenamiento del detector BBX.
- `PIA_Vision/`: aplicacion de escritorio.
- `notebooks/`: analisis y experimentacion.
- `docs/`: documentacion tecnica y decisiones.

## Aplicacion
La aplicacion utiliza PySide6 para la interfaz, OpenCV para captura de video,
Ultralytics para inferencia y PyTorch como motor de ejecucion.

El entorno de ejecucion de PIA Vision utiliza PyTorch CPU para facilitar
su distribucion en equipos Windows sin GPU NVIDIA.

## Estado de desarrollo
- [x] Captura de camara.
- [x] Carga de modelos `.pt`.
- [x] Inferencia en tiempo real.
- [x] Ajuste de confianza.
- [ ] Delimitacion poligonal editable.
- [ ] Guardado y recuperacion del area.
- [ ] Seguimiento persistente de objetos.
- [ ] Conteo de objetos unicos.
- [ ] Asociacion de botellas con rejas.
- [ ] Exportacion de resultados JSON.

## Entrenamiento
El detector utiliza las clases `botella` y `reja`.
El entrenamiento y la aplicacion mantienen entornos independientes.

## Documentacion
Consultar la carpeta `docs/` para conocer las decisiones de arquitectura,
justificaciones tecnologicas y avances.
