"""Configuration loading and command-line entry point."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .problem import CraneAllocationModel, Ship


@dataclass(frozen=True)
class LoadedInstance:
    name: str
    model: CraneAllocationModel
    container_counts: dict[tuple[str, int], float]
    crane_productivity: float
    crane_productivities: dict[int, float]
    time_limit_seconds: float | None
    mip_gap: float | None
    stagnation_time_seconds: float | None
    stagnation_gap_tolerance: float
    stagnation_objective_tolerance: float
    output_flag: int
    enforce_ordered_crane_zones: bool
    focus: int | None
    presolve: int | None
    cuts: int | None
    heuristics: float | None
    threads: int | None
    symmetry: int | None
    numeric_focus: int | None
    improve_start_gap: float | None
    no_rel_heur_time: float | None
    rins: int | None
    collapse_order_vars: bool
    link_order_to_start_times: bool
    use_branch_priorities: bool
    warm_start: bool


def _as_float(value: Any, field_name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be numeric.") from exc


def _as_int(value: Any, field_name: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be an integer.") from exc


def _optional_float(value: Any, field_name: str) -> float | None:
    if value is None:
        return None
    return _as_float(value, field_name)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError("Config root must be a JSON object.")
    return data


def _initial_crane_positions(raw: Any, cranes: int) -> dict[int, float]:
    if not isinstance(raw, dict):
        raise ValueError("initial_crane_positions must be an object keyed by crane id.")
    positions = {int(key): _as_float(value, f"initial_crane_positions[{key}]") for key, value in raw.items()}
    expected = set(range(1, cranes + 1))
    if set(positions) != expected:
        raise ValueError(f"initial_crane_positions must define exactly cranes {sorted(expected)}.")
    return positions


def load_instance_from_config(path: Path) -> LoadedInstance:
    data = _load_json(path)

    name = str(data.get("name", path.stem))
    horizon = _as_float(data["horizon"], "horizon")
    cranes = _as_int(data["cranes"], "cranes")
    quay_length = _as_float(data["quay_length"], "quay_length")
    safe_distance = _as_float(data.get("safe_distance", 0.0), "safe_distance")
    crane_travel_speed = _as_float(data["crane_travel_speed"], "crane_travel_speed")
    crane_productivity = _as_float(data["crane_productivity"], "crane_productivity")
    if crane_productivity <= 0:
        raise ValueError("crane_productivity must be positive.")
    objective_time_coefficient = _as_float(
        data.get("objective_time_coefficient", 100.0),
        "objective_time_coefficient",
    )
    objective_penalty_coefficient = _as_float(
        data.get("objective_penalty_coefficient", 10_000.0),
        "objective_penalty_coefficient",
    )

    initial_positions = _initial_crane_positions(data["initial_crane_positions"], cranes)
    raw_productivities = data.get("crane_productivities")
    if raw_productivities is None:
        crane_productivities = {crane: crane_productivity for crane in range(1, cranes + 1)}
    else:
        if not isinstance(raw_productivities, dict):
            raise ValueError("crane_productivities must be an object keyed by crane id.")
        crane_productivities = {
            int(key): _as_float(value, f"crane_productivities[{key}]")
            for key, value in raw_productivities.items()
        }
        if set(crane_productivities) != set(range(1, cranes + 1)):
            raise ValueError("crane_productivities must define every crane.")
        if any(rate <= 0 for rate in crane_productivities.values()):
            raise ValueError("crane_productivities must be positive.")
    time_limit_seconds = _optional_float(data.get("time_limit_seconds"), "time_limit_seconds")
    mip_gap = _optional_float(data.get("mip_gap"), "mip_gap")
    stagnation_time_seconds = _optional_float(
        data.get("stagnation_time_seconds", 1800.0),
        "stagnation_time_seconds",
    )
    stagnation_gap_tolerance = _as_float(
        data.get("stagnation_gap_tolerance", 1e-4),
        "stagnation_gap_tolerance",
    )
    stagnation_objective_tolerance = _as_float(
        data.get("stagnation_objective_tolerance", 1e-6),
        "stagnation_objective_tolerance",
    )
    output_flag = _as_int(data.get("output_flag", 1), "output_flag")
    enforce_ordered_crane_zones = bool(data.get("enforce_ordered_crane_zones", True))
    focus = _as_int(data.get("focus", 2), "focus")
    presolve = _as_int(data.get("presolve", 2), "presolve")
    cuts = _as_int(data.get("cuts", -1), "cuts")
    heuristics = _optional_float(data.get("heuristics", 0.05), "heuristics")
    threads = None if data.get("threads") is None else _as_int(data.get("threads"), "threads")
    symmetry = _as_int(data.get("symmetry", 2), "symmetry")
    numeric_focus = _as_int(data.get("numeric_focus", 1), "numeric_focus")
    improve_start_gap = _optional_float(data.get("improve_start_gap"), "improve_start_gap")
    no_rel_heur_time = _optional_float(data.get("no_rel_heur_time"), "no_rel_heur_time")
    rins = None if data.get("rins") is None else _as_int(data.get("rins"), "rins")
    collapse_order_vars = bool(data.get("collapse_order_vars", True))
    link_order_to_start_times = bool(data.get("link_order_to_start_times", False))
    use_branch_priorities = bool(data.get("use_branch_priorities", True))
    warm_start = bool(data.get("warm_start", True))

    raw_ships = data.get("ships")
    if not isinstance(raw_ships, list) or not raw_ships:
        raise ValueError("ships must be a nonempty list.")

    ships: list[Ship] = []
    hold_positions: dict[tuple[str, int], float] = {}
    container_counts: dict[tuple[str, int], float] = {}

    for ship_index, raw_ship in enumerate(raw_ships, start=1):
        if not isinstance(raw_ship, dict):
            raise ValueError(f"ships[{ship_index}] must be an object.")
        ship_name = str(raw_ship.get("name", f"V{ship_index}"))
        container_values = raw_ship.get("hold_container_counts")
        if not isinstance(container_values, list) or not container_values:
            raise ValueError(f"{ship_name}.hold_container_counts must be a nonempty list.")

        containers = tuple(_as_float(value, f"{ship_name}.hold_container_counts") for value in container_values)
        if any(value < 0 for value in containers):
            raise ValueError(f"{ship_name}.hold_container_counts cannot contain negative values.")

        raw_positions = raw_ship.get("hold_positions")
        if raw_positions is None:
            positions = tuple(float(len(hold_positions) + index) for index in range(1, len(containers) + 1))
        elif isinstance(raw_positions, list) and len(raw_positions) == len(containers):
            positions = tuple(_as_float(value, f"{ship_name}.hold_positions") for value in raw_positions)
        else:
            raise ValueError(
                f"{ship_name}.hold_positions must be omitted or have the same length as hold_container_counts."
            )

        hold_work = tuple(container / crane_productivity for container in containers)
        arrival_time = _as_float(raw_ship.get("arrival_time", 0.0), f"{ship_name}.arrival_time")
        minimum_berth_time = _as_float(
            raw_ship.get("minimum_berth_time", 0.0),
            f"{ship_name}.minimum_berth_time",
        )
        scheduled_departure_time = _optional_float(
            raw_ship.get("scheduled_departure_time"),
            f"{ship_name}.scheduled_departure_time",
        )
        max_berth_time = _optional_float(
            raw_ship.get("max_berth_time"),
            f"{ship_name}.max_berth_time",
        )
        cost = _as_float(raw_ship.get("cost", 1.0), f"{ship_name}.cost")

        ships.append(
            Ship(
                ship_name,
                hold_work,
                cost=cost,
                arrival_time=arrival_time,
                minimum_berth_time=minimum_berth_time,
                scheduled_departure_time=scheduled_departure_time,
                max_berth_time=max_berth_time,
                hold_container_counts=containers,
            )
        )

        for hold_index, (position, container_count) in enumerate(zip(positions, containers), start=1):
            hold = (ship_name, hold_index)
            hold_positions[hold] = position
            container_counts[hold] = container_count

    model = CraneAllocationModel.from_ships(
        ships=tuple(ships),
        cranes=cranes,
        horizon=horizon,
        hold_positions=hold_positions,
        quay_length=quay_length,
        initial_crane_positions=initial_positions,
        safe_distance=safe_distance,
        crane_travel_speed=crane_travel_speed,
        big_m=_as_float(data.get("big_m", 1_000.0), "big_m"),
        objective_time_coefficient=objective_time_coefficient,
        objective_penalty_coefficient=objective_penalty_coefficient,
        crane_productivities=crane_productivities,
    )

    return LoadedInstance(
        name=name,
        model=model,
        container_counts=container_counts,
        crane_productivity=crane_productivity,
        crane_productivities=crane_productivities,
        time_limit_seconds=time_limit_seconds,
        mip_gap=mip_gap,
        stagnation_time_seconds=stagnation_time_seconds,
        stagnation_gap_tolerance=stagnation_gap_tolerance,
        stagnation_objective_tolerance=stagnation_objective_tolerance,
        output_flag=output_flag,
        enforce_ordered_crane_zones=enforce_ordered_crane_zones,
        focus=focus,
        presolve=presolve,
        cuts=cuts,
        heuristics=heuristics,
        threads=threads,
        symmetry=symmetry,
        numeric_focus=numeric_focus,
        improve_start_gap=improve_start_gap,
        no_rel_heur_time=no_rel_heur_time,
        rins=rins,
        collapse_order_vars=collapse_order_vars,
        link_order_to_start_times=link_order_to_start_times,
        use_branch_priorities=use_branch_priorities,
        warm_start=warm_start,
    )
