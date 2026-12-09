import sys
import cv2

from PySide6.QtWidgets import QApplication, QLabel
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QImage, QPixmap

app = QApplication(sys.argv)

window = QLabel("Iniciando cámara...")
window.setWindowTitle("PIA Vision - Prueba de cámara")
window.setMinimumSize(800, 600)
window.setAlignment(Qt.AlignCenter)
window.show()

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    window.setText("ERROR: No se pudo abrir la cámara")
else:
    timer = QTimer()

    def update_frame():
        ret, frame = cap.read()

        if not ret:
            window.setText("ERROR: No se recibió imagen")
            return

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = frame.shape

        image = QImage(frame.data, w, h, ch*w, QImage.Format_RGB888).copy()
        window.setPixmap(QPixmap.fromImage(image).scaled(
            window.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        ))

    timer.timeout.connect(update_frame)
    timer.start(30)

sys.exit(app.exec())
