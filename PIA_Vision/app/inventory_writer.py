import json
from pathlib import Path


class InventoryWriter:
    """Construye y guarda el inventario de cajas y botellas."""

    def __init__(self, output_path):
        self.output_path = Path(output_path)
        self.last_data = None

    @staticmethod
    def build_inventory(counts, reja_tracks):
        cajas = []

        for reja_id in sorted(reja_tracks):
            numero_botellas = int(
                counts.get(reja_id, counts.get(str(reja_id), 0))
            )

            cajas.append({
                "id_caja": int(reja_id),
                "numero_botellas": numero_botellas
            })

        return {
            "numero_cajas": len(cajas),
            "numero_botellas": sum(
                caja["numero_botellas"] for caja in cajas
            ),
            "cajas": cajas
        }

    def save_if_changed(self, counts, reja_tracks):
        data = self.build_inventory(counts, reja_tracks)

        if data == self.last_data:
            return False

        # Evita reescribir el archivo si ya contiene el mismo inventario.
        if self.last_data is None and self.output_path.exists():
            try:
                existing_data = json.loads(
                    self.output_path.read_text(encoding="utf-8")
                )
                if existing_data == data:
                    self.last_data = data
                    return False
            except (OSError, json.JSONDecodeError):
                pass

        try:
            self.output_path.parent.mkdir(
                parents=True, exist_ok=True
            )

            temporary_path = self.output_path.with_suffix(".tmp")
            temporary_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8"
            )
            temporary_path.replace(self.output_path)

            self.last_data = data
            return True

        except OSError as error:
            print(f"Error al guardar el inventario JSON: {error}")
            return False
