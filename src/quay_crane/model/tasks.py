"""Shared task extraction and crane-position helpers."""

from __future__ import annotations

from .problem import CraneAllocationModel, Ship
from .solution import EventTask


def ship_by_name(model: CraneAllocationModel) -> dict[str, Ship]:
    return {ship.name: ship for ship in model.ships}


def initial_positions(model: CraneAllocationModel) -> dict[int, float]:
    positions = model.initial_crane_position
    if not isinstance(positions, dict):
        raise ValueError("The event model requires explicit initial crane positions.")
    return positions


def processing_time_on_crane(
    model: CraneAllocationModel,
    task: EventTask,
    crane: int,
    *,
    containers: float | None = None,
) -> float:
    """Return processing time using the assigned crane's observed rate."""

    quantity = task.container_count if containers is None else containers
    return float(quantity) / model.crane_productivity[crane]


def positive_tasks(model: CraneAllocationModel) -> tuple[EventTask, ...]:
    if model.hold_positions is None:
        raise ValueError("The event model requires fixed hold_positions p_ij.")

    tasks: list[EventTask] = []
    for ship in model.ships:
        container_counts = ship.hold_container_counts or tuple(ship.hold_work)
        for hold_index, work in enumerate(ship.hold_work, start=1):
            if work <= 0:
                continue
            container_count = float(container_counts[hold_index - 1])
            if container_count <= 0:
                raise ValueError(
                    f"{ship.name}-{hold_index} has positive work but nonpositive container count."
                )
            hold = (ship.name, hold_index)
            tasks.append(
                EventTask(
                    task_id=len(tasks),
                    hold=hold,
                    ship_name=ship.name,
                    hold_index=hold_index,
                    position=model.hold_positions[hold],
                    processing_time=work,
                    container_count=container_count,
                )
            )
    return tuple(tasks)
