import json
from pathlib import Path

from PySide6.QtCore import Qt, Signal, QPointF, QRectF
from PySide6.QtGui import QPainter, QPen, QBrush, QColor, QPolygonF
from PySide6.QtWidgets import QLabel


class ROIEditor(QLabel):
    """Vista de cámara con editor de región poligonal normalizada."""

    polygon_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(800, 480)
        self.setAlignment(Qt.AlignCenter)

        self.frame = None
        self.points = []
        self.closed = False
        self.editing = False
        self.drag_index = None
        self.radius = 9

        self.setText("INICIANDO CÁMARA...")

    def set_frame(self, image):
        self.frame = image
        self.update()

    def set_editing(self, enabled):
        self.editing = enabled
        self.drag_index = None
        self.update()

    def close_polygon(self):
        if len(self.points) >= 3:
            self.closed = True
            self.editing = False
            self.polygon_changed.emit()
            self.update()
            return True
        return False

    def clear_polygon(self):
        self.points.clear()
        self.closed = False
        self.drag_index = None
        self.polygon_changed.emit()
        self.update()

    def _image_rect(self):
        if self.frame is None or self.frame.isNull():
            return QRectF()

        iw, ih = self.frame.width(), self.frame.height()
        scale = min(self.width() / iw, self.height() / ih)
        w, h = iw * scale, ih * scale
        return QRectF((self.width() - w) / 2,
                      (self.height() - h) / 2, w, h)

    def _widget_to_normalized(self, pos):
        rect = self._image_rect()
        if rect.isEmpty() or not rect.contains(pos):
            return None
        return QPointF(
            (pos.x() - rect.left()) / rect.width(),
            (pos.y() - rect.top()) / rect.height()
        )

    def _normalized_to_widget(self, point):
        rect = self._image_rect()
        return QPointF(
            rect.left() + point.x() * rect.width(),
            rect.top() + point.y() * rect.height()
        )

    def _nearest_vertex(self, pos):
        best, best_distance = None, self.radius * 2
        for i, point in enumerate(self.points):
            p = self._normalized_to_widget(point)
            distance = ((p.x() - pos.x()) ** 2 +
                        (p.y() - pos.y()) ** 2) ** 0.5
            if distance < best_distance:
                best, best_distance = i, distance
        return best

    def mousePressEvent(self, event):
        if not self.editing:
            return super().mousePressEvent(event)

        if event.button() == Qt.LeftButton:
            index = self._nearest_vertex(event.position())
            if index is not None:
                self.drag_index = index
            else:
                point = self._widget_to_normalized(event.position())
                if point is not None:
                    self.points.append(point)
                    self.closed = False
                    self.polygon_changed.emit()
                    self.update()

        elif event.button() == Qt.RightButton:
            index = self._nearest_vertex(event.position())
            if index is not None:
                self.points.pop(index)
                self.closed = False
                self.polygon_changed.emit()
                self.update()

    def mouseMoveEvent(self, event):
        if self.editing and self.drag_index is not None:
            point = self._widget_to_normalized(event.position())
            if point is not None:
                self.points[self.drag_index] = point
                self.polygon_changed.emit()
                self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drag_index = None

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        if self.frame is not None and not self.frame.isNull():
            rect = self._image_rect()
            painter.drawImage(rect, self.frame)

        if len(self.points) > 0:
            widget_points = [
                self._normalized_to_widget(p) for p in self.points
            ]

            pen = QPen(QColor("#22d3ee"), 3)
            painter.setPen(pen)

            for i in range(len(widget_points) - 1):
                painter.drawLine(widget_points[i], widget_points[i + 1])

            if self.closed and len(widget_points) >= 3:
                painter.drawLine(widget_points[-1], widget_points[0])
                painter.setBrush(QColor(34, 211, 238, 55))
                painter.setPen(Qt.NoPen)
                painter.drawPolygon(QPolygonF(widget_points))
                painter.setPen(pen)

            for i, point in enumerate(widget_points):
                painter.setBrush(QColor("#facc15"))
                painter.drawEllipse(point, self.radius, self.radius)
                painter.drawText(point.x() + 12, point.y() - 10, str(i + 1))

        painter.end()

    def save_polygon(self, path):
        data = {
            "format": "pia-roi-v1",
            "coordinate_system": "normalized",
            "points": [[round(p.x(), 6), round(p.y(), 6)]
                       for p in self.points],
            "closed": self.closed
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def load_polygon(self, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("coordinate_system") != "normalized":
            raise ValueError("Sistema de coordenadas no compatible")

        points = data.get("points", [])
        if not isinstance(points, list):
            raise ValueError("Formato de polígono inválido")

        parsed = []
        for item in points:
            if (not isinstance(item, list) or len(item) != 2
                    or not all(isinstance(v, (int, float)) for v in item)):
                raise ValueError("Coordenada inválida")
            x, y = float(item[0]), float(item[1])
            if not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError("Coordenada fuera del rango normalizado")
            parsed.append(QPointF(x, y))

        closed = bool(data.get("closed", False))
        if closed and len(parsed) < 3:
            raise ValueError("Un polígono cerrado requiere al menos 3 vértices")

        self.points = parsed
        self.closed = closed
        self.polygon_changed.emit()
        self.update()

