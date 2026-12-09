import time
import threading


class BottleRegistry:
    """Registro temporal de botellas detectadas por YOLO."""

    def __init__(self, memory_seconds=0.7):
        self.memory_seconds = memory_seconds
        self.tracks = {}
        self.lock = threading.Lock()

    def reset(self):
        with self.lock:
            self.tracks.clear()

    def update(self, result, class_names):
        now = time.monotonic()
        boxes = result.boxes

        with self.lock:
            if boxes is not None and boxes.id is not None:
                ids = boxes.id.detach().cpu().tolist()
                classes = boxes.cls.detach().cpu().tolist()
                coordinates = boxes.xyxy.detach().cpu().tolist()

                for track_id, class_id, bbox in zip(ids, classes, coordinates):
                    class_id = int(class_id)

                    if isinstance(class_names, dict):
                        name = class_names.get(class_id, "")
                    else:
                        name = (
                            class_names[class_id]
                            if class_id < len(class_names) else ""
                        )

                    if str(name).strip().lower() != "botella":
                        continue

                    x1, y1, x2, y2 = map(float, bbox)

                    self.tracks[int(track_id)] = {
                        "id": int(track_id),
                        "bbox": (x1, y1, x2, y2),
                        "center": ((x1 + x2) / 2, (y1 + y2) / 2),
                        "last_seen": now
                    }

            expired = [
                track_id
                for track_id, data in self.tracks.items()
                if now - data["last_seen"] > self.memory_seconds
            ]

            for track_id in expired:
                del self.tracks[track_id]

            return len(self.tracks)

    def get_tracks(self):
        with self.lock:
            return {
                track_id: dict(data)
                for track_id, data in self.tracks.items()
            }
