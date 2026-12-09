# Proyecto PIA - Vision Artificial

Sistema de vision artificial para detectar rejas y botellas, asociar botellas con cada reja y generar un conteo actual en JSON.

## Estructura

- `PIA_Vision/`: aplicacion de escritorio Windows.
- `training/`: entrenamiento YOLO26, configuraciones y notebooks.
- `docs/`: arquitectura y decisiones tecnicas.

## Requisitos

- Windows 10/11
- Python 3.12
- UV
- Git

## Aplicacion

Consultar `PIA_Vision/docs/HANDOFF_TECNICO.md`.

## Entrenamiento

El entrenamiento utiliza YOLO26 BBX con las clases `botella` y `reja`.

1. Instalar dependencias desde `training/`.
2. Colocar el dataset localmente, sin subirlo al repositorio.
3. Configurar la ruta del dataset.
4. Ejecutar `train_bbx.py`.

Los datasets, pesos y resultados de entrenamiento no forman parte del repositorio.

## Importante

La aplicacion y el entrenamiento utilizan entornos independientes.
