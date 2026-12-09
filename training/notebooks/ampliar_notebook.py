from pathlib import Path

p = Path("crear_notebook.py")
source = p.read_text(encoding="utf-8")

marker = 'nb["cells"] = cells'

if "PREDICCIONES VISUALES SOBRE TEST" in source:
    print("Las nuevas secciones ya están agregadas.")
    raise SystemExit(0)

addition = r'''
md("""## 12. Predicciones visuales sobre el conjunto TEST

Se inspeccionan ejemplos reales con los mejores checkpoints de ambos experimentos.

Se muestran:
- Bounding boxes.
- Máscaras de segmentación.
- Clase detectada.
- Confianza de cada predicción.

Esta sección es de evaluación final. No utilizar sus resultados para ajustar el entrenamiento.
""")

code("""from ultralytics import YOLO
from pathlib import Path
import matplotlib.pyplot as plt
import random
import torch

TEST_IMAGES = ROOT / "DATASET" / "test" / "images"

BASELINE_PT = BASELINE / "weights" / "best.pt"
DROPOUT_PT = DROPOUT / "weights" / "best.pt"

print("Imágenes test:", TEST_IMAGES.exists())
print("Baseline:", BASELINE_PT.exists())
print("Dropout:", DROPOUT_PT.exists())

image_files = []
if TEST_IMAGES.exists():
    image_files = sorted([
        p for p in TEST_IMAGES.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
    ])

print("Total de imágenes:", len(image_files))
""")

md("""### 12.1 Selección de imágenes

Seleccionamos ejemplos reproducibles del conjunto test. Se pueden modificar la cantidad y la semilla.
""")

code("""N_IMAGES = min(8, len(image_files))
random.seed(260923)
selected_images = random.sample(image_files, N_IMAGES) if N_IMAGES else []

for p in selected_images:
    print(p.name)
""")

md("""### 12.2 Comparación visual Baseline vs Dropout

Cada fila corresponde a una imagen. Las columnas muestran las predicciones de ambos modelos.
""")

code("""available_models = {}

if BASELINE_PT.exists():
    available_models["Baseline"] = YOLO(str(BASELINE_PT))

if DROPOUT_PT.exists():
    available_models["Dropout"] = YOLO(str(DROPOUT_PT))

if not available_models:
    print("No se encontraron checkpoints.")
else:
    for image_path in selected_images:
        fig, axes = plt.subplots(
            1, len(available_models),
            figsize=(8 * len(available_models), 7)
        )
        if len(available_models) == 1:
            axes = [axes]

        for ax, (model_name, model) in zip(axes, available_models.items()):
            result = model.predict(
                source=str(image_path),
                conf=0.25,
                imgsz=640,
                verbose=False
            )[0]

            plotted = result.plot(
                conf=True,
                boxes=True,
                masks=True,
                labels=True
            )

            ax.imshow(plt.cvtColor(plotted, plt.COLOR_BGR2RGB))
            ax.set_title(model_name)
            ax.axis("off")

        fig.suptitle(image_path.name)
        plt.tight_layout()
        plt.show()
""")

md("""## 13. Comparación gráfica de desempeño

Se comparan las métricas globales de cajas y segmentación obtenidas en validación.

La comparación de test no se utilizará para elegir el modelo.
""")

code("""comparison_metrics = {
    "Detección - Precision": "metrics/metrics/precision(B)",
    "Detección - Recall": "metrics/metrics/recall(B)",
    "Detección - mAP50": "metrics/metrics/mAP50(B)",
    "Detección - mAP50-95": "metrics/metrics/mAP50-95(B)",
    "Segmentación - Precision": "metrics/metrics/precision(M)",
    "Segmentación - Recall": "metrics/metrics/recall(M)",
    "Segmentación - mAP50": "metrics/metrics/mAP50(M)",
    "Segmentación - mAP50-95": "metrics/metrics/mAP50-95(M)"
}

model_dfs = {
    "Baseline": df_baseline,
    "Dropout": df_dropout
}

final_metrics = {}

for model_name, df in model_dfs.items():
    row = best_row(df)
    if row is not None:
        final_metrics[model_name] = row

for title, metric in comparison_metrics.items():
    names = []
    values = []

    for model_name, row in final_metrics.items():
        if metric in row.index:
            names.append(model_name)
            values.append(row[metric])

    if values:
        plt.figure(figsize=(6, 4))
        bars = plt.bar(names, values)
        plt.axhline(0.85, linestyle="--", label="Objetivo 0.85")
        plt.axhline(0.75, linestyle=":", label="Referencia 0.75")
        plt.ylim(0, 1)
        plt.ylabel("Resultado")
        plt.title(title)
        plt.legend()

        for bar, value in zip(bars, values):
            plt.text(
                bar.get_x() + bar.get_width()/2,
                value + 0.015,
                f"{value:.3f}",
                ha="center"
            )

        plt.show()
""")

md("""## 14. Análisis de confianza de las detecciones

Se analizan las confianzas de las predicciones del conjunto test.

Una confianza elevada no garantiza que la detección sea correcta. Por eso se deben interpretar estos histogramas junto con las imágenes.
""")

code("""confidence_data = {}

for model_name, model in available_models.items():
    all_conf = {"botella": [], "reja": []}

    for image_path in image_files:
        result = model.predict(
            source=str(image_path),
            conf=0.001,
            imgsz=640,
            verbose=False
        )[0]

        if result.boxes is None:
            continue

        for cls_id, conf in zip(
            result.boxes.cls.cpu().numpy(),
            result.boxes.conf.cpu().numpy()
        ):
            class_name = result.names[int(cls_id)]
            if class_name in all_conf:
                all_conf[class_name].append(float(conf))

    confidence_data[model_name] = all_conf

print("Análisis de confianza completado.")
""")

md("""### 14.1 Histogramas por clase y experimento
""")

code("""for class_name in ["botella", "reja"]:
    plt.figure(figsize=(9, 5))

    for model_name, data in confidence_data.items():
        values = data[class_name]
        if values:
            plt.hist(
                values,
                bins=np.linspace(0, 1, 21),
                alpha=0.5,
                label=model_name
            )

    plt.title(f"Confianza de detección: {class_name}")
    plt.xlabel("Confianza")
    plt.ylabel("Cantidad de detecciones")
    plt.xlim(0, 1)
    plt.grid(True)
    plt.legend()
    plt.show()
""")

md("""### 14.2 Resumen estadístico de confianza
""")

code("""confidence_summary = []

for model_name, data in confidence_data.items():
    for class_name, values in data.items():
        confidence_summary.append({
            "Experimento": model_name,
            "Clase": class_name,
            "Detecciones": len(values),
            "Confianza media": np.mean(values) if values else np.nan,
            "Confianza mediana": np.median(values) if values else np.nan,
            "Confianza mínima": np.min(values) if values else np.nan,
            "Confianza máxima": np.max(values) if values else np.nan
        })

display(pd.DataFrame(confidence_summary))
""")

md("""## 15. Consideraciones para la aplicación: reja con o sin botellas

El objetivo final no es solamente obtener buenas métricas individuales, sino construir una decisión funcional:

1. Detectar la reja.
2. Detectar las botellas.
3. Asociar las botellas a la región de la reja.
4. Determinar si hay al menos una botella asociada.

La asociación puede implementarse posteriormente mediante intersección entre bounding boxes o máscaras.

**Precaución:** una detección con confianza baja o una botella parcialmente oculta puede generar falsos negativos. Conviene estudiar especialmente estos casos.
""")
'''

if marker not in source:
    raise SystemExit("No se encontró el punto de inserción en crear_notebook.py")

source = source.replace(marker, addition + "\n" + marker, 1)
p.write_text(source, encoding="utf-8")
print("Se agregaron las secciones 12 a 15.")
