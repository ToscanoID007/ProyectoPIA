import sys
import cv2
import torch
import time
import threading
import numpy as np
import json

from pathlib import Path
from ultralytics import YOLO

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel,
    QPushButton, QFileDialog, QVBoxLayout,
    QHBoxLayout, QMessageBox, QSlider
)
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage

from roi_editor import ROIEditor
from trackers.reja_tracker import RejaRegistry
from trackers.bottle_tracker import BottleRegistry
from trackers.association import (
    classify_bottles_to_rejas,
    AssociationStabilizer
)


BASE_DIR = Path(__file__).resolve().parent.parent
ROI_PATH = BASE_DIR / "config" / "area.json"
MODEL_CONFIG_PATH = BASE_DIR / "config" / "model.json"
OUTPUT_DIR = BASE_DIR / "output"
CURRENT_COUNT_PATH = OUTPUT_DIR / "current_count.json"


class CameraWorker(QThread):
    frame_ready = Signal(QImage, str)

    def __init__(self):
        super().__init__()
        self.running = True
        self.model = None
        self.model_lock = threading.Lock()
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.confidence = 0.35
        self.roi_polygon = None
        self.roi_lock = threading.Lock()
        self.reja_registry = RejaRegistry(memory_seconds=2.0)
        self.bottle_registry = BottleRegistry(memory_seconds=0.7)
        self.association_stabilizer = AssociationStabilizer(hold_seconds=0.5)
        self.last_json_write = 0.0

    def write_current_count(self, counts, reja_tracks):
        now = time.monotonic()

        if now - self.last_json_write < 0.5:
            return

        rejas = [
            {
                "id": index,
                "botellas": int(counts.get(reja_id, 0))
            }
            for index, reja_id in enumerate(sorted(reja_tracks), start=1)
        ]

        data = {
            "rejas": rejas,
            "total_rejas": len(rejas),
            "total_botellas": sum(item["botellas"] for item in rejas)
        }

        try:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

            temporary_path = CURRENT_COUNT_PATH.with_suffix(".tmp")
            temporary_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8"
            )
            temporary_path.replace(CURRENT_COUNT_PATH)

            self.last_json_write = now

        except OSError as error:
            print(f"Error al guardar el conteo JSON: {error}")

    def set_model(self, model):
        with self.model_lock:
            self.model = model
        self.reja_registry.reset()
        self.bottle_registry.reset()
        self.association_stabilizer.reset()

    def set_confidence(self, value):
        self.confidence = value / 100.0

    def set_roi_polygon(self, points):
        with self.roi_lock:
            self.roi_polygon = (
                [tuple(map(float, p)) for p in points]
                if points and len(points) >= 3 else None
            )

    def run(self):
        camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

        if not camera.isOpened():
            camera.release()
            camera = cv2.VideoCapture(0, cv2.CAP_MSMF)

        if not camera.isOpened():
            self.frame_ready.emit(
                QImage(), "ERROR: No se pudo abrir la cámara"
            )
            return

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        previous = time.time()
        last_detections = 0

        while self.running:
            ok, frame = camera.read()

            if not ok:
                continue

            with self.model_lock:
                model = self.model

            confidence = self.confidence
            reja_count = 0
            bottle_count = 0
            assigned_total = 0
            association_summary = 'Sin asignaciones'

            if model is not None:
                try:
                    results = model.track(
                        frame,
                        imgsz=640,
                        conf=confidence,
                        device=self.device,
                        tracker=str(Path(__file__).resolve().parent / "trackers" / "bytetrack_pia.yaml"),
                        persist=True,
                        verbose=False
                    )

                    result = results[0]

                    with self.roi_lock:
                        polygon = self.roi_polygon

                    if polygon and result.boxes is not None:
                        height, width = frame.shape[:2]
                        contour = np.array(
                            [[x * width, y * height] for x, y in polygon],
                            dtype=np.float32
                        ).reshape((-1, 1, 2))

                        keep_indices = []
                        for i, box in enumerate(result.boxes.xyxy):
                            x1, y1, x2, y2 = box.tolist()
                            anchor = (float((x1 + x2) / 2), float(y2))
                            if cv2.pointPolygonTest(contour, anchor, False) >= 0:
                                keep_indices.append(i)

                        result = result[keep_indices]

                    reja_count = self.reja_registry.update(
                        result, model.names
                    )
                    bottle_count = self.bottle_registry.update(
                        result, model.names
                    )

                    reja_tracks = self.reja_registry.get_tracks()
                    bottle_tracks = self.bottle_registry.get_tracks()

                    assignments, statuses, counts = classify_bottles_to_rejas(
                        bottle_tracks,
                        reja_tracks,
                        min_overlap=0.20,
                        min_margin=0.08
                    )

                    assignments, counts = self.association_stabilizer.update(
                        assignments, bottle_tracks, reja_tracks
                    )

                    self.write_current_count(counts, reja_tracks)

                    assigned_total = sum(counts.values())

                    # Etiquetas consecutivas coherentes entre rejas y botellas.
                    reja_labels = {
                        reja_id: index
                        for index, reja_id in enumerate(
                            sorted(reja_tracks), start=1
                        )
                    }

                    association_summary = (
                        ' | '.join(
                            f'R{reja_labels[reja_id]}: {count}'
                            for reja_id, count in sorted(counts.items())
                        ) or 'Sin rejas'
                    )

                    # YOLO conserva las mascaras; las cajas se dibujan manualmente.
                    frame = result.plot(
                        boxes=False,
                        masks=True,
                        labels=False,
                        conf=False
                    )

                    # Visualizacion de asignaciones botella-reja.
                    if result.boxes is not None and result.boxes.id is not None:
                        track_ids = result.boxes.id.detach().cpu().tolist()
                        class_ids = result.boxes.cls.detach().cpu().tolist()
                        coordinates = result.boxes.xyxy.detach().cpu().tolist()

                        for track_id, class_id, bbox in zip(
                            track_ids, class_ids, coordinates
                        ):
                            track_id = int(track_id)
                            class_id = int(class_id)

                            if isinstance(model.names, dict):
                                class_name = model.names.get(class_id, "")
                            else:
                                class_name = model.names[class_id]

                            x1, y1, x2, y2 = map(int, bbox)

                            if str(class_name).strip().lower() == "botella":
                                reja_id = assignments.get(track_id)

                                status = statuses.get(track_id, "outside")

                                if status == "assigned" and reja_id is not None:
                                    color = (0, 255, 0)
                                    label = f"Botella -> R{reja_labels.get(reja_id, '?')}"
                                elif status == "ambiguous":
                                    color = (0, 255, 255)
                                    label = "Botella ambigua"
                                else:
                                    color = (0, 0, 255)
                                    label = "Botella fuera"

                                cv2.rectangle(
                                    frame, (x1, y1), (x2, y2),
                                    color, 2
                                )
                                cv2.putText(
                                    frame, label,
                                    (x1, max(y1 - 8, 20)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5, color, 2
                                )

                    # Identificacion visual de cada reja.
                    for index, (reja_id, reja) in enumerate(
                        sorted(reja_tracks.items()), start=1
                    ):
                        x1, y1, x2, y2 = map(int, reja["bbox"])
                        color = (255, 180, 0)

                        cv2.rectangle(
                            frame, (x1, y1), (x2, y2),
                            color, 2
                        )
                        cv2.putText(
                            frame, f"R{reja_labels[reja_id]}",
                            (x1, max(y1 - 8, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, color, 2
                        )

                    last_detections = len(result.boxes) if result.boxes is not None else 0

                except Exception as e:
                    self.frame_ready.emit(
                        QImage(), f"Error de detección: {e}"
                    )
                    with self.model_lock:
                        self.model = None
                    continue

            now = time.time()
            fps = 1 / max(now - previous, 0.001)
            previous = now

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape

            image = QImage(
                rgb.data, w, h, ch * w,
                QImage.Format_RGB888
            ).copy()

            if model is None:
                message = "CÁMARA ACTIVA | Selecciona un modelo"
            else:
                message = (
                    f"FPS: {fps:.1f} | Rejas: {reja_count} "
                    f"| Botellas: {bottle_count} "
                    f"| Por reja: {association_summary} "
                    f"| Asignadas: {assigned_total} "
                    f"| Objetos: {last_detections} "
                    f"| Confianza: {confidence * 100:.0f}% "
                    f"| {self.device.upper()}"
                )

            self.frame_ready.emit(image, message)

        camera.release()

    def stop(self):
        self.running = False
        self.wait()


class PIAVision(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("PIA Vision")
        self.resize(1100, 900)

        central = QWidget()
        self.setCentralWidget(central)

        layout = QVBoxLayout(central)
        layout.setSpacing(8)

        title = QLabel("PIA VISION")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet(
            "font-size:32px;font-weight:bold;padding:12px;"
        )
        layout.addWidget(title)

        subtitle = QLabel("Detección de rejas y botellas")
        subtitle.setAlignment(Qt.AlignCenter)
        layout.addWidget(subtitle)

        # Vista de cámara y editor de polígono
        self.video = ROIEditor()
        self.video.polygon_changed.connect(self.sync_roi)
        self.video.setStyleSheet("""
            background-color: #0f172a;
            color: white;
            border: 2px solid #60a5fa;
            border-radius: 12px;
            font-size: 22px;
        """)
        layout.addWidget(self.video, 1)

        # Controles de región de interés
        roi_layout = QHBoxLayout()

        self.edit_roi_button = QPushButton("EDITAR ÁREA")
        self.edit_roi_button.setCheckable(True)
        self.edit_roi_button.setMinimumHeight(45)
        self.edit_roi_button.clicked.connect(self.toggle_roi_editing)

        self.close_roi_button = QPushButton("CERRAR ÁREA")
        self.close_roi_button.setMinimumHeight(45)
        self.close_roi_button.clicked.connect(self.close_roi)

        self.clear_roi_button = QPushButton("BORRAR ÁREA")
        self.clear_roi_button.setMinimumHeight(45)
        self.clear_roi_button.clicked.connect(self.clear_roi)

        roi_layout.addWidget(self.edit_roi_button)
        roi_layout.addWidget(self.close_roi_button)
        roi_layout.addWidget(self.clear_roi_button)
        layout.addLayout(roi_layout)

        save_load_layout = QHBoxLayout()

        self.save_roi_button = QPushButton("GUARDAR ÁREA")
        self.save_roi_button.setMinimumHeight(42)
        self.save_roi_button.clicked.connect(self.save_roi)

        self.load_roi_button = QPushButton("CARGAR ÁREA")
        self.load_roi_button.setMinimumHeight(42)
        self.load_roi_button.clicked.connect(self.load_roi)

        save_load_layout.addWidget(self.save_roi_button)
        save_load_layout.addWidget(self.load_roi_button)
        layout.addLayout(save_load_layout)

        self.roi_label = QLabel("Área: sin configurar")
        self.roi_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.roi_label)

        # Selección del modelo
        self.load_button = QPushButton("SELECCIONAR MODELO .PT")
        self.load_button.setMinimumHeight(52)
        self.load_button.clicked.connect(self.load_model)
        layout.addWidget(self.load_button)

        # Confianza
        confidence_layout = QHBoxLayout()

        self.confidence_label = QLabel("Confianza: 35%")
        self.confidence_label.setMinimumWidth(150)

        self.confidence_slider = QSlider(Qt.Horizontal)
        self.confidence_slider.setMinimum(10)
        self.confidence_slider.setMaximum(90)
        self.confidence_slider.setValue(35)
        self.confidence_slider.setTickPosition(QSlider.TicksBelow)
        self.confidence_slider.setTickInterval(10)
        self.confidence_slider.valueChanged.connect(
            self.change_confidence
        )

        confidence_layout.addWidget(self.confidence_label)
        confidence_layout.addWidget(self.confidence_slider, 1)
        layout.addLayout(confidence_layout)

        self.model_label = QLabel("Modelo: ninguno")
        self.model_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.model_label)

        self.classes_label = QLabel("Clases: ninguna")
        self.classes_label.setAlignment(Qt.AlignCenter)
        self.classes_label.setWordWrap(True)
        layout.addWidget(self.classes_label)

        self.status_label = QLabel("Iniciando cámara...")
        self.status_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.status_label)

        self.setStyleSheet("""
            QMainWindow {
                background-color: #172554;
            }

            QWidget {
                color: white;
            }

            QLabel {
                color: #ffffff;
                font-size: 15px;
                padding: 5px;
            }

            QPushButton {
                background-color: #2563eb;
                color: white;
                border: 2px solid #60a5fa;
                border-radius: 10px;
                padding: 10px;
                font-size: 14px;
                font-weight: bold;
            }

            QPushButton:hover {
                background-color: #1d4ed8;
            }

            QPushButton:pressed {
                background-color: #1e40af;
            }

            QPushButton:checked {
                background-color: #0891b2;
                border-color: #67e8f9;
            }

            QPushButton:disabled {
                background-color: #64748b;
                color: #cbd5e1;
            }

            QSlider::groove:horizontal {
                height: 8px;
                background: #475569;
                border-radius: 4px;
            }

            QSlider::handle:horizontal {
                background: #60a5fa;
                border: 2px solid white;
                width: 18px;
                margin: -7px 0;
                border-radius: 9px;
            }

            QSlider::sub-page:horizontal {
                background: #3b82f6;
                border-radius: 4px;
            }
        """)

        self.worker = CameraWorker()
        self.worker.set_confidence(35)
        self.worker.frame_ready.connect(self.update_frame)
        self.worker.start()

        self.load_saved_roi()
        self.load_saved_model()

    def sync_roi(self):
        if self.video.closed and len(self.video.points) >= 3:
            points = [(p.x(), p.y()) for p in self.video.points]
            self.worker.set_roi_polygon(points)
        else:
            self.worker.set_roi_polygon(None)

    def change_confidence(self, value):
        self.confidence_label.setText(f"Confianza: {value}%")
        self.worker.set_confidence(value)

    def toggle_roi_editing(self, enabled):
        self.video.set_editing(enabled)

        if enabled:
            self.status_label.setText(
                "EDICIÓN ACTIVA: clic para agregar y arrastra para mover"
            )
        else:
            self.status_label.setText("Edición de área desactivada")

    def close_roi(self):
        if self.video.close_polygon():
            self.edit_roi_button.setChecked(False)
            self.video.set_editing(False)
            self.update_roi_label()
            self.status_label.setText("Polígono cerrado correctamente")
        else:
            QMessageBox.warning(
                self,
                "Área incompleta",
                "Necesitas al menos 3 vértices para cerrar el área."
            )

    def clear_roi(self):
        self.video.clear_polygon()
        self.edit_roi_button.setChecked(False)
        self.video.set_editing(False)
        self.update_roi_label()
        self.status_label.setText("Área eliminada")

    def save_roi(self):
        if not self.video.closed or len(self.video.points) < 3:
            QMessageBox.warning(
                self,
                "Área no configurada",
                "Primero dibuja y cierra un polígono."
            )
            return

        try:
            self.video.save_polygon(ROI_PATH)
            self.update_roi_label()
            self.status_label.setText(
                f"Área guardada: {ROI_PATH.name}"
            )
            QMessageBox.information(
                self, "Guardado", f"Área guardada en:\n{ROI_PATH}"
            )
        except Exception as e:
            QMessageBox.critical(
                self, "Error al guardar", str(e)
            )

    def load_roi(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Cargar área",
            str(ROI_PATH.parent),
            "Configuración JSON (*.json)"
        )

        if not path:
            return

        try:
            self.video.load_polygon(path)
            self.edit_roi_button.setChecked(False)
            self.video.set_editing(False)
            self.update_roi_label()
            self.status_label.setText("Área cargada correctamente")
        except Exception as e:
            QMessageBox.critical(
                self, "Error al cargar área", str(e)
            )

    def load_saved_roi(self):
        if ROI_PATH.exists():
            try:
                self.video.load_polygon(ROI_PATH)
                self.sync_roi()
                self.update_roi_label()
            except Exception as e:
                self.status_label.setText(
                    f"No se pudo recuperar el área: {e}"
                )

    def update_roi_label(self):
        count = len(self.video.points)

        if self.video.closed:
            self.roi_label.setText(
                f"Área configurada | {count} vértices"
            )
        elif count:
            self.roi_label.setText(
                f"Área en edición | {count} vértices"
            )
        else:
            self.roi_label.setText("Área: sin configurar")

    def load_model(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar modelo YOLO",
            str(Path.home()),
            "Modelos YOLO (*.pt)"
        )

        if not path:
            return

        self.load_model_from_path(path, save_path=True)

    def load_saved_model(self):
        if not MODEL_CONFIG_PATH.exists():
            return

        try:
            config = json.loads(
                MODEL_CONFIG_PATH.read_text(encoding="utf-8")
            )
            model_path = config.get("model_path")

            if model_path and Path(model_path).is_file():
                self.load_model_from_path(model_path, save_path=False)
            else:
                self.status_label.setText(
                    "El modelo anterior ya no existe. Selecciona otro."
                )

        except Exception as e:
            self.status_label.setText(
                f"No se pudo recuperar el modelo anterior: {e}"
            )

    def load_model_from_path(self, path, save_path=False):
        self.load_button.setEnabled(False)
        self.status_label.setText("Cargando modelo...")
        QApplication.processEvents()

        try:
            model = YOLO(path)
            names = model.names

            if isinstance(names, dict):
                class_names = [
                    names[i] for i in sorted(names)
                ]
            else:
                class_names = list(names)

            self.worker.set_model(model)

            self.model_label.setText(
                f"Modelo: {Path(path).name}"
            )

            self.classes_label.setText(
                "Clases: " + ", ".join(map(str, class_names))
            )

            expected = {"botella", "reja"}
            detected = {
                str(name).strip().lower()
                for name in class_names
            }

            if save_path:
                MODEL_CONFIG_PATH.parent.mkdir(
                    parents=True, exist_ok=True
                )
                MODEL_CONFIG_PATH.write_text(
                    json.dumps(
                        {"model_path": str(Path(path).resolve())},
                        indent=2
                    ),
                    encoding="utf-8"
                )

            if expected.issubset(detected):
                self.status_label.setText(
                    "Modelo personalizado cargado correctamente"
                )
            else:
                self.status_label.setText(
                    "Modelo cargado. Verifica las clases."
                )

        except Exception as e:
            QMessageBox.critical(
                self, "Error al cargar modelo", str(e)
            )
            self.status_label.setText(
                "No se pudo cargar el modelo"
            )

        finally:
            self.load_button.setEnabled(True)

    def update_frame(self, image, info):
        if not image.isNull():
            self.video.set_frame(image)

        self.status_label.setText(info)

    def closeEvent(self, event):
        if self.worker is not None:
            self.worker.stop()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = PIAVision()
    window.show()
    sys.exit(app.exec())
