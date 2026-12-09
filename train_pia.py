
from pathlib import Path
import torch
import torch.nn.functional as F

from ultralytics import YOLO


# ============================================================
# 1. CONFIGURACIÃ“N DEL PROYECTO
# ============================================================

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "DATASET"
DATA_YAML = DATASET / "data.yaml"

MODEL_NAME = "yolo26n.pt"

EPOCHS = 150
IMAGE_SIZE = 640
BATCH_SIZE = 8

SEED = 260923
DROPOUT_RATE = 0.05
DROPOUT_BLOCKS = 4

# Control de hooks
HOOK_HANDLES = []


# ============================================================
# 2. VERIFICAR ENTORNO
# ============================================================

if not DATA_YAML.exists():
    raise FileNotFoundError(
        f"No se encontrÃ³ el archivo: {DATA_YAML}"
    )

if not torch.cuda.is_available():
    raise RuntimeError(
        "No se detectÃ³ CUDA. Revisa la instalaciÃ³n de PyTorch."
    )

print("=" * 55)
print("PROYECTO PIA - YOLO26")
print("=" * 55)

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("Dataset:", DATASET)
print("ConfiguraciÃ³n:", DATA_YAML)


# ============================================================
# 3. DROPOUT NEURONAL
# ============================================================

def dropout_hook(module, inputs, output):
    """
    Apaga aleatoriamente canales de activaciÃ³n
    durante el entrenamiento.

    En evaluaciÃ³n permanece desactivado.
    """

    if isinstance(output, torch.Tensor):
        return F.dropout2d(
            output,
            p=DROPOUT_RATE,
            training=module.training
        )

    return output


def remove_dropout(trainer):
    """Retira todos los hooks registrados."""

    global HOOK_HANDLES

    for handle in HOOK_HANDLES:
        handle.remove()

    HOOK_HANDLES.clear()


def apply_dropout(trainer):
    """
    Instala Dropout2d en los primeros bloques C3k2
    del backbone de YOLO26.
    """

    global HOOK_HANDLES

    remove_dropout(trainer)

    network = trainer.model

    # Compatibilidad con modelos distribuidos
    if hasattr(network, "module"):
        network = network.module

    layers = network.model

    c3k2_blocks = [
        layer for layer in layers
        if layer.__class__.__name__ == "C3k2"
    ]

    if not c3k2_blocks:
        raise RuntimeError(
            "No se encontraron bloques C3k2. "
            "Revisa la arquitectura del modelo."
        )

    selected_blocks = c3k2_blocks[:DROPOUT_BLOCKS]

    for block in selected_blocks:
        handle = block.register_forward_hook(dropout_hook)
        HOOK_HANDLES.append(handle)

    print(
        f"Dropout activo: {len(selected_blocks)} bloques "
        f"| Probabilidad: {DROPOUT_RATE}"
    )


# ============================================================
# 4. CARGAR MODELO
# ============================================================

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

model = YOLO(MODEL_NAME)

print("\nModelo cargado:", MODEL_NAME)

# Registrar callbacks
model.add_callback("on_train_start", apply_dropout)
model.add_callback("on_train_epoch_start", apply_dropout)

# Retirar hooks despuÃ©s de guardar checkpoints
model.add_callback("on_model_save", remove_dropout)
model.add_callback("on_train_end", remove_dropout)


# ============================================================
# 5. CONFIGURACIÃ“N DEL ENTRENAMIENTO
# ============================================================

training_config = {

    # Dataset
    "data": str(DATA_YAML),

    # Entrenamiento
    "epochs": EPOCHS,
    "imgsz": IMAGE_SIZE,
    "batch": BATCH_SIZE,
    "device": 0,
    "workers": 4,

    # Optimizador
    "optimizer": "AdamW",
    "lr0": 0.001,
    "lrf": 0.01,
    "weight_decay": 0.0005,
    "warmup_epochs": 3,

    # RegularizaciÃ³n y estabilidad
    "patience": 35,
    "cos_lr": True,
    "amp": True,
    "deterministic": True,
    "seed": SEED,

    # Ajuste de imÃ¡genes
    "hsv_h": 0.015,
    "hsv_s": 0.35,
    "hsv_v": 0.25,

    # Transformaciones geomÃ©tricas
    "degrees": 3.0,
    "translate": 0.05,
    "scale": 0.25,
    "shear": 0.0,
    "perspective": 0.0,

    # Espejo horizontal
    "fliplr": 0.5,
    "flipud": 0.0,

    # Aumentaciones adicionales
    "mosaic": 0.25,
    "mixup": 0.0,
    "copy_paste": 0.0,
    "close_mosaic": 10,

    # Guardado y seguimiento
    "save": True,
    "save_period": 10,
    "plots": True,
    "val": True,
    "verbose": True,

    # Directorios
    "project": str(ROOT / "runs"),
    "name": "PIA_YOLO26n_Dropout05",
    "exist_ok": False,

    # No utilizar test durante entrenamiento
    "split": "val",
}


# ============================================================
# 6. INICIAR ENTRENAMIENTO
# ============================================================

print("\nIniciando entrenamiento...")
print("=" * 55)

try:

    results = model.train(**training_config)

    print("\nENTRENAMIENTO FINALIZADO")

    print("Resultados:", results.save_dir)
    print("Mejores pesos:", results.save_dir / "weights" / "best.pt")
    print("Ãšltimos pesos:", results.save_dir / "weights" / "last.pt")

except Exception:

    remove_dropout(None)
    raise

finally:

    remove_dropout(None)

print("\nProceso terminado.")

