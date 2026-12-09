from pathlib import Path
import yaml
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "ProyectoPIAv2.v1-v2_proyectopiabbx.yolo26"
CONFIG_DIR = ROOT / "configs_bbx"
CONFIG_DIR.mkdir(exist_ok=True)

SOURCE_YAML = DATASET / "data.yaml"
CONFIG_YAML = CONFIG_DIR / "data_bbx.yaml"

if not SOURCE_YAML.exists():
    raise FileNotFoundError(SOURCE_YAML)

source = yaml.safe_load(SOURCE_YAML.read_text(encoding="utf-8"))
names = source.get("names", ["botella", "reja"])

if isinstance(names, dict):
    names = [names[k] for k in sorted(names)]

if names != ["botella", "reja"]:
    raise ValueError(f"Clases inesperadas: {names}")

for split in ("train", "valid", "test"):
    if not (DATASET / split / "images").is_dir():
        raise FileNotFoundError(f"Falta {split}/images")

config = {
    "path": DATASET.as_posix(),
    "train": "train/images",
    "val": "valid/images",
    "test": "test/images",
    "nc": 2,
    "names": {0: "botella", 1: "reja"},
}

CONFIG_YAML.write_text(
    yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
    encoding="utf-8"
)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA no está disponible. Se cancela el entrenamiento.")

print("GPU:", torch.cuda.get_device_name(0))
print("Dataset:", DATASET)
print("Configuración:", CONFIG_YAML)

model = YOLO("yolo26n.pt")

model.train(
    task="detect",
    data=str(CONFIG_YAML),
    epochs=100,
    imgsz=640,
    batch=8,
    device=0,
    workers=0,
    optimizer="AdamW",
    lr0=0.001,
    lrf=0.01,
    weight_decay=0.0005,
    warmup_epochs=3,
    patience=20,
    cos_lr=True,
    amp=True,
    deterministic=True,
    seed=260923,
    cache=False,
    pretrained=True,
    val=True,
    plots=True,
    save=True,
    save_period=10,
    project=str(ROOT / "runs_bbx"),
    name="yolo26n_bbx_640_baseline",
    exist_ok=False,
    hsv_h=0,
    hsv_s=0,
    hsv_v=0,
    degrees=0,
    translate=0,
    scale=0,
    shear=0,
    perspective=0,
    flipud=0,
    fliplr=0,
    mosaic=0,
    mixup=0,
    copy_paste=0,
    close_mosaic=0,
)

print("Entrenamiento finalizado.")


