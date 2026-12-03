# Proyecto PIA - YOLO26

Proyecto de deteccion de equipo de proteccion personal
utilizando redes neuronales YOLO26.

## Requisitos

- Python 3.12
- UV
- PyTorch
- Ultralytics
- GPU NVIDIA recomendada

## Dataset

DATASET/
  train/
  valid/
  test/
  data.yaml

El dataset se mantiene fuera del control de versiones.

## Entrenamiento

```powershell
uv run python train_pia.py
```

## Verificar entorno

```powershell
uv run python scripts/check_environment.py
```

## Notebooks

Los notebooks se utilizaran para analizar:

- Precision
- Recall
- mAP50
- mAP50-95
- Matrices de confusion
- Curvas de entrenamiento
- Comparacion entre experimentos

## Gestion de dependencias

Agregar paquete:

```powershell
uv add nombre_paquete
```

Actualizar entorno:

```powershell
uv sync
```

## Git

Consultar cambios:

```powershell
git status
```
