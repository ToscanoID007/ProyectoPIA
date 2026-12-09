from pathlib import Path
import torch
import torch.nn.functional as F
from ultralytics import YOLO


# ============================================================

def main():
    # 1. CONFIGURACION DEL PROYECTO
    # ============================================================

    ROOT = Path(__file__).resolve().parent.parent
    DATASET = ROOT / "DATASET"
    DATA_YAML = DATASET / "data.yaml"

    MODEL_NAME = "yolo26n-seg.pt"

    # Seleccionar experimento: "baseline" o "dropout"
    EXPERIMENT = "baseline"

    EPOCHS = 150
    IMAGE_SIZE = 640
    BATCH_SIZE = 8

    SEED = 260923
    DROPOUT_RATE = 0.05
    DROPOUT_BLOCKS = 4

    HOOK_HANDLES = []


    # ============================================================
    # 2. VERIFICAR ENTORNO
    # ============================================================

    if not DATA_YAML.exists():
        raise FileNotFoundError(f"No se encontro: {DATA_YAML}")

    if EXPERIMENT not in ("baseline", "dropout"):
        raise ValueError("EXPERIMENT debe ser baseline o dropout")

    if not torch.cuda.is_available():
        raise RuntimeError("No se detecto CUDA")

    print("=" * 55)
    print("PROYECTO PIA - YOLO26 SEGMENTATION")
    print("=" * 55)

    print("Experimento:", EXPERIMENT)
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("Dataset:", DATASET)


    # ============================================================
    # 3. FUNCIONES DE DROPOUT
    # ============================================================

    def dropout_hook(module, inputs, output):
        """
        Dropout2d sobre los mapas de caracteristicas.
        Solo se activa durante entrenamiento.
        """
        if isinstance(output, torch.Tensor):
            return F.dropout2d(
                output,
                p=DROPOUT_RATE,
                training=module.training
            )

        return output


    def remove_dropout(trainer=None):
        """Retira los hooks registrados."""
        nonlocal HOOK_HANDLES

        for handle in HOOK_HANDLES:
            handle.remove()

        HOOK_HANDLES.clear()


    def apply_dropout(trainer):
        """Instala Dropout2d en los primeros cuatro bloques C3k2."""
        nonlocal HOOK_HANDLES

        # Evitar registrar hooks duplicados
        if HOOK_HANDLES:
            return

        network = trainer.model

        if hasattr(network, "module"):
            network = network.module

        layers = network.model

        c3k2_blocks = [
            (i, layer)
            for i, layer in enumerate(layers)
            if layer.__class__.__name__ == "C3k2"
        ]

        if len(c3k2_blocks) < DROPOUT_BLOCKS:
            raise RuntimeError("No se encontraron suficientes bloques C3k2")

        selected_blocks = c3k2_blocks[:DROPOUT_BLOCKS]

        for index, block in selected_blocks:
            handle = block.register_forward_hook(dropout_hook)
            HOOK_HANDLES.append(handle)

        indices = [index for index, _ in selected_blocks]

        print(
            f"Dropout2d activo | p={DROPOUT_RATE} "
            f"| Bloques C3k2: {indices}"
        )


    # ============================================================
    # 4. SEMILLAS Y CARGA DEL MODELO
    # ============================================================

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    model = YOLO(MODEL_NAME)

    if model.task != "segment":
        raise RuntimeError(
            f"Se esperaba segmentacion, pero se obtuvo: {model.task}"
        )

    print("\nModelo:", MODEL_NAME)
    print("Tarea:", model.task)

    if EXPERIMENT == "dropout":
        model.add_callback("on_train_start", apply_dropout)
        model.add_callback("on_train_end", remove_dropout)
        print("Regularizacion personalizada: activada")
    else:
        print("Regularizacion personalizada: desactivada")


    # ============================================================
    # 5. CONFIGURACION DEL ENTRENAMIENTO
    # ============================================================

    training_config = {
        "data": str(DATA_YAML),

        "epochs": EPOCHS,
        "imgsz": IMAGE_SIZE,
        "batch": BATCH_SIZE,
        "device": 0,
        "workers": 4,

        "optimizer": "AdamW",
        "lr0": 0.001,
        "lrf": 0.01,
        "weight_decay": 0.0005,
        "warmup_epochs": 3,

        "patience": 35,
        "cos_lr": True,
        "amp": True,
        "deterministic": True,
        "seed": SEED,

        "hsv_h": 0.015,
        "hsv_s": 0.35,
        "hsv_v": 0.25,

        "degrees": 3.0,
        "translate": 0.05,
        "scale": 0.25,
        "shear": 0.0,
        "perspective": 0.0,

        "fliplr": 0.5,
        "flipud": 0.0,

        "mosaic": 0.25,
        "mixup": 0.0,
        "copy_paste": 0.0,
        "close_mosaic": 10,

        "save": True,
        "save_period": 10,
        "plots": True,
        "val": True,
        "verbose": True,

        "project": str(ROOT / "runs"),
        "name": f"PIA_YOLO26n_seg_{EXPERIMENT}",
        "exist_ok": False,

        "split": "val",
    }


    # ============================================================
    # 6. INICIAR ENTRENAMIENTO
    # ============================================================

    print("\nConfiguracion lista.")
    print("Experimento:", EXPERIMENT)
    print("Epocas maximas:", EPOCHS)
    print("Resolucion:", IMAGE_SIZE)
    print("Batch:", BATCH_SIZE)

    try:
        print("\nIniciando entrenamiento...")
        print("=" * 55)

        results = model.train(**training_config)

        print("\nENTRENAMIENTO FINALIZADO")
        print("Resultados:", results.save_dir)
        print("Mejores pesos:", results.save_dir / "weights" / "best.pt")
        print("Ultimos pesos:", results.save_dir / "weights" / "last.pt")

    finally:
        remove_dropout()

    print("\nProceso terminado.")


if __name__ == "__main__":
    main()
