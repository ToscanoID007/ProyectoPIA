def overlap_ratio(bottle_box, reja_box):
    """Porcentaje de la caja de la botella dentro de la caja de la reja."""

    bx1, by1, bx2, by2 = bottle_box
    rx1, ry1, rx2, ry2 = reja_box

    intersection_x1 = max(bx1, rx1)
    intersection_y1 = max(by1, ry1)
    intersection_x2 = min(bx2, rx2)
    intersection_y2 = min(by2, ry2)

    width = max(0.0, intersection_x2 - intersection_x1)
    height = max(0.0, intersection_y2 - intersection_y1)

    intersection_area = width * height
    bottle_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    if bottle_area <= 0:
        return 0.0

    return intersection_area / bottle_area


def classify_bottles_to_rejas(
    bottles,
    rejas,
    min_overlap=0.20,
    min_margin=0.08
):
    """
    Clasifica botellas seg?n su relaci?n espacial con las rejas.

    Estados:
        assigned: pertenece claramente a una reja.
        ambiguous: existe m?s de una asignaci?n posible.
        outside: no tiene suficiente superposici?n.

    Devuelve:
        assignments: ID de botella -> ID de reja o None.
        statuses: ID de botella -> estado.
        counts: ID de reja -> n?mero de botellas asignadas.
    """

    assignments = {}
    statuses = {}
    counts = {reja_id: 0 for reja_id in rejas}

    for bottle_id, bottle in bottles.items():
        candidates = []

        for reja_id, reja in rejas.items():
            ratio = overlap_ratio(
                bottle["bbox"],
                reja["bbox"]
            )
            candidates.append((ratio, reja_id))

        candidates.sort(reverse=True)

        if not candidates:
            assignments[bottle_id] = None
            statuses[bottle_id] = "outside"
            continue

        best_ratio, best_reja = candidates[0]
        second_ratio = candidates[1][0] if len(candidates) > 1 else 0.0

        if best_ratio < min_overlap:
            assignments[bottle_id] = None
            statuses[bottle_id] = "outside"

        elif best_ratio - second_ratio < min_margin:
            assignments[bottle_id] = None
            statuses[bottle_id] = "ambiguous"

        else:
            assignments[bottle_id] = best_reja
            statuses[bottle_id] = "assigned"
            counts[best_reja] += 1

    return assignments, statuses, counts


def associate_bottles_to_rejas(
    bottles,
    rejas,
    min_overlap=0.20,
    min_margin=0.08
):
    """
    Mantiene compatibilidad con el formato de asociaci?n anterior.
    """

    assignments, _, counts = classify_bottles_to_rejas(
        bottles,
        rejas,
        min_overlap,
        min_margin
    )

    return assignments, counts

import time


class AssociationStabilizer:
    """Evita cambios bruscos de asignación entre botellas y rejas."""

    def __init__(self, hold_seconds=0.5):
        self.hold_seconds = hold_seconds
        self.previous = {}

    def reset(self):
        self.previous.clear()

    def update(self, assignments, bottles, rejas):
        now = time.monotonic()
        stable_assignments = {}
        counts = {reja_id: 0 for reja_id in rejas}

        for bottle_id in bottles:
            current_reja = assignments.get(bottle_id)

            if current_reja in rejas:
                self.previous[bottle_id] = {
                    "reja_id": current_reja,
                    "timestamp": now
                }
                selected_reja = current_reja

            else:
                previous = self.previous.get(bottle_id)

                if (
                    previous
                    and previous["reja_id"] in rejas
                    and now - previous["timestamp"] <= self.hold_seconds
                ):
                    selected_reja = previous["reja_id"]
                else:
                    selected_reja = None
                    self.previous.pop(bottle_id, None)

            stable_assignments[bottle_id] = selected_reja

            if selected_reja is not None:
                counts[selected_reja] += 1

        # Elimina referencias a botellas que ya no están registradas.
        for bottle_id in list(self.previous):
            if bottle_id not in bottles:
                del self.previous[bottle_id]

        return stable_assignments, counts
