from pathlib import Path
import nbformat as nbf

ROOT = Path.cwd()
nb = nbf.v4.new_notebook()
cells = []

def md(s):
    cells.append(nbf.v4.new_markdown_cell(s))

def code(s):
    cells.append(nbf.v4.new_code_cell(s))


md("""# PIA — Análisis visual y comparativo YOLO26n-Seg

## Objetivo del proyecto

Desarrollar un sistema capaz de detectar correctamente:

- Rejas.
- Botellas.
- Presencia o ausencia de botellas en una reja.

La detección mediante bounding boxes es la prioridad funcional. La segmentación es complementaria y se acepta cierta imprecisión en los contornos debido a las anotaciones manuales.

Se comparan dos experimentos:
1. Baseline: YOLO26n-Seg.
2. Dropout: YOLO26n-Seg con Dropout2d personalizado.

El conjunto TEST se reserva para la evaluación final.
""")

md("""## 1. Configuración""")

code("""from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import cv2
import random
import torch

from ultralytics import YOLO
from IPython.display import display

ROOT = Path.cwd()
RUNS = ROOT / "runs"

BASELINE = RUNS / "PIA_YOLO26n_seg_baseline-3"
DROPOUT = RUNS / "PIA_YOLO26n_seg_dropout"

BASELINE_PT = BASELINE / "weights" / "best.pt"
DROPOUT_PT = DROPOUT / "weights" / "best.pt"

DATASET = ROOT / "DATASET"
TEST_IMAGES = DATASET / "test" / "images"

print("Proyecto:", ROOT)
print("Baseline:", BASELINE_PT.exists())
print("Dropout:", DROPOUT_PT.exists())
print("Test:", TEST_IMAGES.exists())
""")

md("""## 2. Métricas del baseline

Resultados registrados del mejor checkpoint de validación.
""")

code("""baseline_metrics = pd.DataFrame([
    ["botella", .892, .789, .886, .699, .913, .793, .866, .648],
    ["reja",    .873, .921, .916, .746, .869, .895, .909, .544],
    ["all",     .883, .855, .901, .723, .891, .844, .887, .596]
], columns=[
    "Clase", "Box_P", "Box_R", "Box_mAP50", "Box_mAP50_95",
    "Seg_P", "Seg_R", "Seg_mAP50", "Seg_mAP50_95"
])

display(baseline_metrics.style.format({
    c: "{:.3f}" for c in baseline_metrics.columns if c != "Clase"
}))
""")

md("""## 3. Objetivos de desempeño

La prioridad es detectar las dos clases correctamente.

| Métrica | Prioridad |
|---|---|
| Recall de botella | Muy alta |
| Recall de reja | Muy alta |
| Precision | Alta |
| mAP50 de cajas | Alta |
| Segmentación | Complementaria |

Referencias deseadas:
- 0.85 o superior: objetivo.
- 0.75 a 0.85: resultado intermedio.
- Menos de 0.75: requiere revisión.

Estas referencias son orientativas. La inspección visual también es indispensable.
""")

md("""## 4. Cargar los resultados de entrenamiento""")

code("""def load_results(folder, name):
    path = folder / "results.csv"

    if not path.exists():
        print(f"{name}: CSV todavía no disponible")
        return None

    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    print(f"{name}: {len(df)} épocas")
    return df

df_baseline = load_results(BASELINE, "Baseline")
df_dropout = load_results(DROPOUT, "Dropout")

models_df = {
    "Baseline": df_baseline,
    "Dropout": df_dropout
}
""")

md("""## 5. Evolución del entrenamiento

Se muestran las métricas de detección y segmentación por época.
""")

code("""def plot_metric(metric, title):
    plt.figure(figsize=(10, 5))
    found = False

    for name, df in models_df.items():
        if df is not None and metric in df.columns:
            plt.plot(df[metric], label=name)
            found = True

    if found:
        plt.title(title)
        plt.xlabel("Época")
        plt.ylabel("Valor")
        plt.ylim(bottom=0)
        plt.grid(alpha=.3)
        plt.legend()
        plt.show()
    else:
        plt.close()
        print("Métrica no disponible:", metric)

metrics = {
    "Precision cajas": "metrics/metrics/precision(B)",
    "Recall cajas": "metrics/metrics/recall(B)",
    "mAP50 cajas": "metrics/metrics/mAP50(B)",
    "mAP50-95 cajas": "metrics/metrics/mAP50-95(B)",
    "Precision máscaras": "metrics/metrics/precision(M)",
    "Recall máscaras": "metrics/metrics/recall(M)",
    "mAP50 máscaras": "metrics/metrics/mAP50(M)",
    "mAP50-95 máscaras": "metrics/metrics/mAP50-95(M)"
}

for title, column in metrics.items():
    plot_metric(column, title)
""")

md("""## 6. Evolución de las pérdidas""")

code("""loss_columns = [
    "train/box_loss", "val/box_loss",
    "train/seg_loss", "val/seg_loss",
    "train/cls_loss", "val/cls_loss",
    "train/dfl_loss", "val/dfl_loss"
]

for column in loss_columns:
    plot_metric(column, column)
""")

md("""## 7. Comparación de desempeño

Se comparan los mejores resultados registrados en validación.
""")

code("""def get_best_row(df):
    if df is None or df.empty:
        return None

    metric = "metrics/metrics/mAP50(B)"

    if metric in df.columns:
        return df.loc[df[metric].idxmax()]

    return df.iloc[-1]

best_rows = {
    name: get_best_row(df)
    for name, df in models_df.items()
}

comparison = pd.DataFrame({
    name: row for name, row in best_rows.items()
    if row is not None
}).T

if not comparison.empty:
    cols = list(metrics.values())
    cols = [c for c in cols if c in comparison.columns]
    display(comparison[cols].T)

    for title, column in metrics.items():
        if column not in comparison.columns:
            continue

        values = comparison[column].dropna()

        if len(values) == 0:
            continue

        plt.figure(figsize=(7, 4))
        bars = plt.bar(values.index, values.values)
        plt.axhline(.85, linestyle="--", label="Objetivo 0.85")
        plt.axhline(.75, linestyle=":", label="Referencia 0.75")
        plt.ylim(0, 1)
        plt.title(title)
        plt.ylabel("Resultado")
        plt.legend()

        for bar, value in zip(bars, values.values):
            plt.text(
                bar.get_x() + bar.get_width()/2,
                value + .015,
                f"{value:.3f}",
                ha="center"
            )

        plt.show()
else:
    print("No hay resultados disponibles todavía.")
""")

md("""## 8. Cargar los modelos entrenados

Si Dropout todavía está entrenando, podemos inspeccionar el baseline. Ejecuta esta sección nuevamente cuando termine el segundo experimento.
""")

code("""available_models = {}

if BASELINE_PT.exists():
    available_models["Baseline"] = YOLO(str(BASELINE_PT))
    print("Baseline cargado.")

if DROPOUT_PT.exists():
    available_models["Dropout"] = YOLO(str(DROPOUT_PT))
    print("Dropout cargado.")

if not available_models:
    print("No se encontraron checkpoints.")
""")

md("""## 9. Imágenes originales y segmentación

Esta es una de las secciones principales del notebook.

Cada imagen se presenta en tres paneles:
1. Imagen original.
2. Predicción del baseline.
3. Predicción del modelo Dropout.

Las máscaras deben cubrir visualmente las botellas y las rejas. También se muestran las cajas, las clases y la confianza.

La confianza mínima puede modificarse para mostrar más o menos detecciones.
""")

code("""image_files = []

if TEST_IMAGES.exists():
    image_files = sorted([
        p for p in TEST_IMAGES.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
    ])

print("Imágenes disponibles en test:", len(image_files))

N_IMAGES = min(8, len(image_files))
random.seed(260923)

selected_images = (
    random.sample(image_files, N_IMAGES)
    if N_IMAGES else []
)

CONFIDENCE = 0.25
IMAGE_SIZE = 640

print("Imágenes seleccionadas:", len(selected_images))
""")

md("""### 9.1 Visualización comparativa""")

code("""def get_detection_counts(result):
    counts = {"botella": 0, "reja": 0}

    if result.boxes is None:
        return counts

    for cls_id in result.boxes.cls.cpu().numpy():
        name = result.names[int(cls_id)]
        if name in counts:
            counts[name] += 1

    return counts


def show_predictions(image_path, models, conf=0.25):

    original = cv2.imread(str(image_path))

    if original is None:
        print("No se pudo leer:", image_path)
        return

    original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

    n = len(models)
    fig, axes = plt.subplots(
        1, n + 1,
        figsize=(7 * (n + 1), 7)
    )

    if n == 0:
        plt.close()
        return

    axes[0].imshow(original)
    axes[0].set_title("IMAGEN ORIGINAL", fontsize=14, weight="bold")
    axes[0].axis("off")

    for ax, (name, model) in zip(axes[1:], models.items()):

        result = model.predict(
            source=str(image_path),
            conf=conf,
            imgsz=IMAGE_SIZE,
            retina_masks=True,
            verbose=False
        )[0]

        # plot() entrega una imagen BGR
        annotated = result.plot(
            conf=True,
            boxes=True,
            masks=True,
            labels=True,
            line_width=3,
            font_size=18
        )

        # Convertir BGR a RGB con OpenCV
        annotated = cv2.cvtColor(
            annotated,
            cv2.COLOR_BGR2RGB
        )

        ax.imshow(annotated)
        ax.set_title(name.upper(), fontsize=14, weight="bold")
        ax.axis("off")

        counts = get_detection_counts(result)

        ax.text(
            .02, -.06,
            f"Botellas: {counts['botella']} | Rejas: {counts['reja']}",
            transform=ax.transAxes,
            fontsize=11,
            weight="bold"
        )

    plt.suptitle(
        f"Resultado de detección: {image_path.name}",
        fontsize=16
    )
    plt.tight_layout()
    plt.show()


for image_path in selected_images:
    show_predictions(
        image_path,
        available_models,
        conf=CONFIDENCE
    )
""")

md("""## 10. Visualizar máscaras por separado

Esta sección permite comprobar que las máscaras realmente existen y que no estamos viendo únicamente bounding boxes.
""")

code("""def show_masks(image_path, model, model_name, conf=0.25):

    result = model.predict(
        source=str(image_path),
        conf=conf,
        imgsz=IMAGE_SIZE,
        retina_masks=True,
        verbose=False
    )[0]

    image = cv2.imread(str(image_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(image)
    axes[0].set_title("Original")
    axes[0].axis("off")

    # Máscaras y cajas
    plotted = result.plot(
        conf=True,
        boxes=True,
        masks=True,
        labels=True,
        line_width=3
    )

    plotted = cv2.cvtColor(plotted, cv2.COLOR_BGR2RGB)
    axes[1].imshow(plotted)
    axes[1].set_title("Detección y segmentación")
    axes[1].axis("off")

    # Solo máscaras, sin cajas
    plotted_masks = result.plot(
        conf=False,
        boxes=False,
        masks=True,
        labels=False
    )

    plotted_masks = cv2.cvtColor(
        plotted_masks,
        cv2.COLOR_BGR2RGB
    )

    axes[2].imshow(plotted_masks)
    axes[2].set_title("Máscaras")
    axes[2].axis("off")

    plt.suptitle(f"{model_name}: {image_path.name}")
    plt.tight_layout()
    plt.show()

    if result.masks is None:
        print("No se generaron máscaras para esta imagen.")
    else:
        print("Cantidad de máscaras:", len(result.masks.data))


# Mostrar ejemplos con el primer modelo disponible
if available_models and selected_images:
    model_name, model = next(iter(available_models.items()))

    for image_path in selected_images[:4]:
        show_masks(image_path, model, model_name, CONFIDENCE)
""")

md("""## 11. Conteo de objetos y confianza

Se recopilan las detecciones del conjunto test con un umbral bajo para observar su distribución de confianza.

Esto no mide por sí solo la precisión real: es necesario comparar las predicciones con las anotaciones.
""")

code("""confidence_data = {}
prediction_counts = []

for model_name, model in available_models.items():

    confidence_data[model_name] = {
        "botella": [],
        "reja": []
    }

    for image_path in image_files:

        result = model.predict(
            source=str(image_path),
            conf=0.001,
            imgsz=IMAGE_SIZE,
            verbose=False
        )[0]

        counts = {"botella": 0, "reja": 0}

        if result.boxes is not None:

            for cls_id, confidence in zip(
                result.boxes.cls.cpu().numpy(),
                result.boxes.conf.cpu().numpy()
            ):

                class_name = result.names[int(cls_id)]

                if class_name in confidence_data[model_name]:
                    confidence_data[model_name][class_name].append(
                        float(confidence)
                    )
                    counts[class_name] += 1

        prediction_counts.append({
            "Modelo": model_name,
            "Imagen": image_path.name,
            "Botellas": counts["botella"],
            "Rejas": counts["reja"]
        })

display(pd.DataFrame(prediction_counts).head(20))
""")

md("""### 11.1 Histogramas de confianza""")

code("""for class_name in ["botella", "reja"]:

    plt.figure(figsize=(9, 5))

    for model_name, data in confidence_data.items():

        values = data[class_name]

        if values:
            plt.hist(
                values,
                bins=np.linspace(0, 1, 21),
                alpha=.5,
                label=model_name
            )

    plt.title(f"Confianza de detección: {class_name}")
    plt.xlabel("Confianza")
    plt.ylabel("Cantidad de detecciones")
    plt.xlim(0, 1)
    plt.grid(alpha=.3)
    plt.legend()
    plt.show()
""")

md("""### 11.2 Estadísticas de confianza""")

code("""summary = []

for model_name, data in confidence_data.items():

    for class_name, values in data.items():

        summary.append({
            "Modelo": model_name,
            "Clase": class_name,
            "Detecciones": len(values),
            "Media": np.mean(values) if values else np.nan,
            "Mediana": np.median(values) if values else np.nan,
            "Mínima": np.min(values) if values else np.nan,
            "Máxima": np.max(values) if values else np.nan
        })

display(pd.DataFrame(summary).round(3))
""")

md("""## 12. Resultado funcional: reja con o sin botellas

El objetivo final es que el sistema pueda responder:

- ¿Se detectó una reja?
- ¿Se detectaron botellas?
- ¿Cuántas botellas aparecen?
- ¿La reja tiene botellas?

Por ahora mostramos los conteos por imagen. La asociación geométrica entre botellas y rejas se implementará después, especialmente si hay varias rejas en una misma imagen.
""")

code("""if not prediction_counts:
    print("No hay predicciones disponibles.")

else:
    functional = pd.DataFrame(prediction_counts)

    functional["Estado estimado"] = np.where(
        functional["Botellas"] > 0,
        "CON BOTELLAS",
        "SIN BOTELLAS"
    )

    functional.loc[
        functional["Rejas"] == 0,
        "Estado estimado"
    ] = "NO SE DETECTÓ REJA"

    display(functional)
""")

md("""## 13. Conclusiones

La evaluación debe considerar:

1. Que las rejas sean detectadas.
2. Que las botellas sean detectadas incluso si están parcialmente ocultas.
3. Que los falsos negativos de botellas sean reducidos.
4. Que las máscaras cubran razonablemente los objetos.
5. Que la aplicación pueda determinar si una reja contiene botellas.

La segmentación es complementaria. Si las cajas ofrecen un desempeño superior y suficiente para la aplicación, también podemos desarrollar la primera versión funcional utilizando bounding boxes.

El conjunto TEST debe permanecer como evaluación final y no utilizarse para ajustar el entrenamiento.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3"
    },
    "language_info": {
        "name": "python",
        "version": "3.12"
    }
}

output = ROOT / "analisis_experimentos_yolo26.ipynb"
nbf.write(nb, output)

print("=" * 60)
print("NOTEBOOK GENERADO CORRECTAMENTE")
print(output)
print("Celdas:", len(cells))
print("=" * 60)
