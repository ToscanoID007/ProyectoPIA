import cv2
import numpy as np


def get_roi_keep_indices(boxes_xyxy, polygon, frame_shape):
    """Devuelve los índices de detecciones cuyo ancla está dentro del ROI."""

    if boxes_xyxy is None:
        return []

    if polygon is None or len(polygon) < 3:
        return list(range(len(boxes_xyxy)))

    height, width = frame_shape[:2]

    contour = np.asarray(
        [[x * width, y * height] for x, y in polygon],
        dtype=np.float32
    ).reshape((-1, 1, 2))

    keep_indices = []

    for index, box in enumerate(boxes_xyxy):
        coordinates = box.tolist() if hasattr(box, "tolist") else list(box)
        x1, y1, x2, y2 = map(float, coordinates)

        anchor = ((x1 + x2) / 2, y2)

        if cv2.pointPolygonTest(contour, anchor, False) >= 0:
            keep_indices.append(index)

    return keep_indices
