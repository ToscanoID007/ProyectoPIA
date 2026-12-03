import sys
import torch
import ultralytics
import cv2
import yaml
import pandas as pd

print("=" * 50)
print("PROYECTO PIA - DIAGNOSTICO")
print("=" * 50)

print(f"Python: {sys.version}")
print(f"PyTorch: {torch.__version__}")
print(f"Ultralytics: {ultralytics.__version__}")
print(f"OpenCV: {cv2.__version__}")
print(f"Pandas: {pd.__version__}")

print("\nCUDA disponible:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA PyTorch:", torch.version.cuda)
else:
    print("ADVERTENCIA: PyTorch no detecta una GPU CUDA.")

print("\nDiagnostico terminado.")
