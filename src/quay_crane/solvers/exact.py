"""Exact continuous-event MILP solver, validation, and visualization."""

from __future__ import annotations

import os
import random
import tempfile
import time
from itertools import combinations, permutations
from pathlib import Path
from typing import Any
from math import exp, inf

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", tempfile.gettempdir())

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colormaps

from ..model.problem import CraneAllocationModel, Ship
from ..model.solution import EventTask, ScheduleResult, ScheduledEventTask
from ..model.tasks import (
    initial_positions as _initial_positions,
    positive_tasks as _positive_tasks,
    processing_time_on_crane,
    ship_by_name as _ship_by_name,
)


# Minimum positive workload used to distinguish a processed task from numerical
# zero in the continuous TEU-equivalent formulation.
COMPLETION_EPSILON_TEU = 1e-5


def _import_gurobi() -> tuple[Any, Any]:
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except ImportError as exc:
        raise RuntimeError(
            "gurobipy is not installed in this Python environment. Install Gurobi "
            "and gurobipy, then run this file again."
        ) from exc
    return gp, GRB


def _travel_time(model: CraneAllocationModel, left: EventTask, right: EventTask) -> float:
    return abs(left.position - right.position) / model.crane_travel_speed


def _initial_travel_time(
    model: CraneAllocationModel,
    initial_positions: dict[int, float],
    crane: int,
    task: EventTask,
) -> float:
    return abs(task.position - initial_positions[crane]) / model.crane_travel_speed


def _time_big_m(model: CraneAllocationModel, tasks: tuple[EventTask, ...]) -> float:
    slowest_rate = min(model.crane_productivity.values())
    total_work = sum(task.container_count / slowest_rate for task in tasks)
    if not tasks:
        return model.horizon + 1.0
    positions = [task.position for task in tasks]
    initial = _initial_positions(model)
    max_distance = max(
        max(positions) - min(positions),
        max(abs(position - initial_position) for position in positions for initial_position in initial.values()),
    )
    max_travel = max_distance / model.crane_travel_speed
    return model.horizon + total_work + 2.0 * max_travel + 1.0


def _initial_reach_big_m(initial_travel_time: float, task_start_lb: float) -> float:
    return max(0.0, initial_travel_time - task_start_lb)


def _ship_departure_ub(ship: Ship, horizon: float) -> float:
    return ship.latest_departure_time if ship.latest_departure_time is not None else horizon


def _set_gurobi_parameters(
    model: Any,
    *,
    output_flag: int | None,
    time_limit_seconds: float | None,
    mip_gap: float | None,
    focus: int | None,
    presolve: int | None,
    cuts: int | None,
    heuristics: float | None,
    threads: int | None,
    log_path: Path | None,
    symmetry: int | None = None,
    numeric_focus: int | None = None,
    improve_start_gap: float | None = None,
    no_rel_heur_time: float | None = None,
    rins: int | None = None,
) -> None:
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        model.Params.LogFile = str(log_path)
    if output_flag is not None:
        model.Params.OutputFlag = output_flag
    if time_limit_seconds is not None:
        model.Params.TimeLimit = time_limit_seconds
    if mip_gap is not None:
        model.Params.MIPGap = mip_gap
    if focus is not None:
        model.Params.MIPFocus = focus
    if presolve is not None:
        model.Params.Presolve = presolve
    if cuts is not None:
        model.Params.Cuts = cuts
    if heuristics is not None:
        model.Params.Heuristics = heuristics
    if threads is not None:
        model.Params.Threads = threads
    # Additive, model-preserving solver knobs. Each stays inactive (None) unless
    # explicitly requested, so existing callers see identical behaviour.
    if symmetry is not None:
        model.Params.Symmetry = symmetry
    if numeric_focus is not None:
        model.Params.NumericFocus = numeric_focus
    if improve_start_gap is not None:
        model.Params.ImproveStartGap = improve_start_gap
    if no_rel_heur_time is not None:
        model.Params.NoRelHeurTime = no_rel_heur_time
    if rins is not None:
        model.Params.RINS = rins


def _apply_ordered_sweep_warm_start(
    gp_model: Any,
    crane_model: CraneAllocationModel,
    tasks: tuple[EventTask, ...],
    cranes: tuple[int, ...],
    initial_positions: dict[int, float],
    start: Any,
    finish: Any,
    assign: Any,
    completed_containers: Any,
    duration: Any,
    before: Any,
    departure: Any,
    all_done: Any,
    *,
    collapse_order_vars: bool = True,
) -> None:
    """Provide a feasible ordered-zone sweep solution as a MIP start.

    The start keeps crane order by splitting the sorted task list into
    contiguous workload-balanced zones. It does not change the model; it only
    gives Gurobi a good incumbent at the beginning of branch-and-bound.
    """

    if not tasks:
        return

    schedules = build_warm_start_schedule_candidates(
        crane_model,
        tasks,
        cranes,
        initial_positions,
        limit=8,
    )
    if not schedules:
        return

    gp_model.NumStart = len(schedules)
    task_by_id = {task.task_id: task for task in tasks}
    task_by_id_value = {task.task_id: task for task in tasks}
    ships = _ship_by_name(crane_model)

    for start_index, (task_start, task_finish, assigned_crane) in enumerate(schedules):
        gp_model.Params.StartNumber = start_index
        warm_start_start: dict[int, float] = {}
        warm_start_finish: dict[int, float] = {}
        warm_start_duration: dict[int, float] = {}
        warm_start_completed: dict[int, float] = {}
        warm_start_crane: dict[int, int] = {}

        for crane in cranes:
            current_time = 0.0
            current_position = initial_positions[crane]
            crane_task_ids = [
                task_id
                for task_id, assigned in sorted(
                    assigned_crane.items(),
                    key=lambda item: task_start[item[0]],
                )
                if assigned == crane
            ]
            for task_id in crane_task_ids:
                task = task_by_id_value[task_id]
                ship = ships[task.ship_name]
                latest_departure = _ship_departure_ub(ship, crane_model.horizon)
                travel = abs(task.position - current_position) / crane_model.crane_travel_speed
                start_time = max(current_time + travel, ship.arrival_time)
                available_duration = max(0.0, latest_departure - start_time)
                full_duration = processing_time_on_crane(crane_model, task, crane)
                work_duration = min(full_duration, available_duration)
                if work_duration <= 1e-9:
                    continue
                completed = min(
                    task.container_count,
                    work_duration * crane_model.crane_productivity[crane],
                )
                finish_time = start_time + work_duration
                warm_start_start[task_id] = start_time
                warm_start_finish[task_id] = finish_time
                warm_start_duration[task_id] = work_duration
                warm_start_completed[task_id] = completed
                warm_start_crane[task_id] = crane
                current_time = finish_time
                current_position = task.position

        for task in tasks:
            task_id = task.task_id
            default_start = max(
                ships[task.ship_name].arrival_time,
                min(
                    _initial_travel_time(crane_model, initial_positions, crane, task)
                    for crane in cranes
                ),
            )
            start_value = warm_start_start.get(task_id, default_start)
            start[task_id].Start = start_value
            finish[task_id].Start = warm_start_finish.get(task_id, start_value)
            duration[task_id].Start = warm_start_duration.get(task_id, 0.0)
            completed_containers[task_id].Start = warm_start_completed.get(task_id, 0.0)
            for crane in cranes:
                assign[task_id, crane].Start = 1.0 if warm_start_crane.get(task_id) == crane else 0.0

        for left_id in task_by_id:
            for right_id in task_by_id:
                if left_id >= right_id:
                    continue
                left_start = warm_start_start.get(left_id, task_start.get(left_id, 0.0))
                right_start = warm_start_start.get(right_id, task_start.get(right_id, 0.0))
                order_value = 1.0 if left_start <= right_start else 0.0
                if collapse_order_vars:
                    before[left_id, right_id].Start = order_value
                else:
                    for crane in cranes:
                        if warm_start_crane.get(left_id) == crane and warm_start_crane.get(right_id) == crane:
                            before[left_id, right_id, crane].Start = order_value
                        else:
                            before[left_id, right_id, crane].Start = 0.0

        for ship in crane_model.ships:
            ship_finishes = [
                warm_start_finish[task.task_id]
                for task in tasks
                if task.ship_name == ship.name and task.task_id in warm_start_finish
            ]
            ship_tasks = [task for task in tasks if task.ship_name == ship.name]
            unfinished = any(
                warm_start_completed.get(task.task_id, 0.0) + 1e-7 < task.container_count
                for task in ship_tasks
            )
            latest_departure = _ship_departure_ub(ship, crane_model.horizon)
            if ship.name in all_done:
                all_done[ship.name].Start = 0.0 if unfinished else 1.0
            if unfinished:
                departure[ship.name].Start = latest_departure
            else:
                departure[ship.name].Start = min(
                    latest_departure,
                    max([ship.arrival_time + ship.minimum_berth_time, *ship_finishes]),
                )

    gp_model.Params.StartNumber = 0


def _segment_travel_and_order(
    model: CraneAllocationModel,
    segment: tuple[EventTask, ...],
    initial_position: float,
) -> tuple[float, tuple[EventTask, ...]]:
    if not segment:
        return 0.0, ()

    ascending = tuple(sorted(segment, key=lambda task: task.position))
    descending = tuple(reversed(ascending))
    left_position = ascending[0].position
    right_position = ascending[-1].position
    span = right_position - left_position

    ascending_travel = abs(initial_position - left_position) + span
    descending_travel = abs(initial_position - right_position) + span
    if ascending_travel <= descending_travel:
        return ascending_travel / model.crane_travel_speed, ascending
    return descending_travel / model.crane_travel_speed, descending


def _segment_cost(
    model: CraneAllocationModel,
    segment: tuple[EventTask, ...],
    initial_position: float,
) -> float:
    travel, _ = _segment_travel_and_order(model, segment, initial_position)
    return travel + sum(task.processing_time for task in segment)


def _single_ship_segment_finish_time(
    model: CraneAllocationModel,
    segment: tuple[EventTask, ...],
    initial_position: float,
    ship: Ship,
    crane: int,
) -> float:
    if not segment:
        return 0.0

    ordered = tuple(sorted(segment, key=lambda task: task.position))
    left_position = ordered[0].position
    right_position = ordered[-1].position
    span_travel = (right_position - left_position) / model.crane_travel_speed
    work = sum(processing_time_on_crane(model, task, crane) for task in ordered)

    finish_from_left = (
        max(abs(initial_position - left_position) / model.crane_travel_speed, ship.arrival_time)
        + span_travel
        + work
    )
    finish_from_right = (
        max(abs(initial_position - right_position) / model.crane_travel_speed, ship.arrival_time)
        + span_travel
        + work
    )
    return min(finish_from_left, finish_from_right)


def _single_ship_ordered_zone_departure_lower_bound(
    model: CraneAllocationModel,
    tasks: tuple[EventTask, ...],
    cranes: tuple[int, ...],
    initial_positions: dict[int, float],
    ship: Ship,
) -> float:
    sorted_tasks = tuple(sorted(tasks, key=lambda task: task.position))
    task_count = len(sorted_tasks)
    crane_count = len(cranes)

    dp = [[inf for _ in range(task_count + 1)] for _ in range(crane_count + 1)]
    dp[0][0] = 0.0

    segment_finish: dict[tuple[int, int, int], float] = {}
    for crane_index, crane in enumerate(cranes, start=1):
        for left in range(task_count + 1):
            for right in range(left, task_count + 1):
                segment_finish[crane_index, left, right] = _single_ship_segment_finish_time(
                    model,
                    sorted_tasks[left:right],
                    initial_positions[crane],
                    ship,
                    crane,
                )

    for crane_index in range(1, crane_count + 1):
        for right in range(task_count + 1):
            best_value = inf
            for left in range(right + 1):
                if dp[crane_index - 1][left] == inf:
                    continue
                if not _can_split_between(model, sorted_tasks, left):
                    continue
                best_value = min(
                    best_value,
                    max(
                        dp[crane_index - 1][left],
                        segment_finish[crane_index, left, right],
                    ),
                )
            dp[crane_index][right] = best_value

    return max(ship.arrival_time + ship.minimum_berth_time, dp[crane_count][task_count])


def _can_split_between(
    model: CraneAllocationModel,
    sorted_tasks: tuple[EventTask, ...],
    split_index: int,
) -> bool:
    if split_index <= 0 or split_index >= len(sorted_tasks):
        return True
    return (
        sorted_tasks[split_index - 1].position + model.safe_distance
        <= sorted_tasks[split_index].position
    )


def _build_contiguous_zone_warm_start(
    model: CraneAllocationModel,
    tasks: tuple[EventTask, ...],
    cranes: tuple[int, ...],
    initial_positions: dict[int, float],
) -> dict[int, tuple[EventTask, ...]]:
    sorted_tasks = tuple(sorted(tasks, key=lambda task: task.position))
    task_count = len(sorted_tasks)
    crane_count = len(cranes)

    dp = [[inf for _ in range(task_count + 1)] for _ in range(crane_count + 1)]
    parent: list[list[int | None]] = [
        [None for _ in range(task_count + 1)] for _ in range(crane_count + 1)
    ]
    dp[0][0] = 0.0

    segment_cost: dict[tuple[int, int, int], float] = {}
    for crane_index, crane in enumerate(cranes, start=1):
        for left in range(task_count + 1):
            for right in range(left, task_count + 1):
                segment = sorted_tasks[left:right]
                segment_cost[crane_index, left, right] = _segment_cost(
                    model,
                    segment,
                    initial_positions[crane],
                )

    for crane_index in range(1, crane_count + 1):
        for right in range(task_count + 1):
            best_value = inf
            best_left: int | None = None
            for left in range(right + 1):
                if dp[crane_index - 1][left] == inf:
                    continue
                if not _can_split_between(model, sorted_tasks, left):
                    continue
                value = max(
                    dp[crane_index - 1][left],
                    segment_cost[crane_index, left, right],
                )
                if value < best_value:
                    best_value = value
                    best_left = left
            dp[crane_index][right] = best_value
            parent[crane_index][right] = best_left

    zones: dict[int, tuple[EventTask, ...]] = {crane: () for crane in cranes}
    right = task_count
    for crane_index in range(crane_count, 0, -1):
        left = parent[crane_index][right]
        if left is None:
            return _fallback_ordered_zones(tasks, cranes)
        crane = cranes[crane_index - 1]
        segment = sorted_tasks[left:right]
        _, ordered_segment = _segment_travel_and_order(
            model,
            segment,
            initial_positions[crane],
        )
        zones[crane] = ordered_segment
        right = left
    return zones


def _fallback_ordered_zones(
    tasks: tuple[EventTask, ...],
    cranes: tuple[int, ...],
) -> dict[int, tuple[EventTask, ...]]:
    sorted_tasks = tuple(sorted(tasks, key=lambda task: task.position))
    zones: dict[int, list[EventTask]] = {crane: [] for crane in cranes}
    for index, task in enumerate(sorted_tasks):
        crane = cranes[min(len(cranes) - 1, index * len(cranes) // max(len(sorted_tasks), 1))]
        zones[crane].append(task)
    return {crane: tuple(zone) for crane, zone in zones.items()}


def _zones_from_boundaries(
    sorted_tasks: tuple[EventTask, ...],
    cranes: tuple[int, ...],
    boundaries: tuple[int, ...],
) -> dict[int, tuple[EventTask, ...]]:
    return {
        crane: sorted_tasks[boundaries[index] : boundaries[index + 1]]
        for index, crane in enumerate(cranes)
    }


def _zone_boundaries_from_zones(
    sorted_tasks: tuple[EventTask, ...],
    cranes: tuple[int, ...],
    zones: dict[int, tuple[EventTask, ...]],
) -> tuple[int, ...]:
    index_by_task = {task.task_id: index for index, task in enumerate(sorted_tasks)}
    boundaries = [0]
    for crane in cranes[:-1]:
        zone = zones.get(crane, ())
        if zone:
            boundaries.append(max(index_by_task[task.task_id] for task in zone) + 1)
        else:
            boundaries.append(boundaries[-1])
    boundaries.append(len(sorted_tasks))
    return tuple(boundaries)


def _is_valid_boundary_tuple(
    model: CraneAllocationModel,
    sorted_tasks: tuple[EventTask, ...],
    boundaries: tuple[int, ...],
) -> bool:
    if boundaries[0] != 0 or boundaries[-1] != len(sorted_tasks):
        return False
    if any(left > right for left, right in zip(boundaries, boundaries[1:])):
        return False
    return all(_can_split_between(model, sorted_tasks, split) for split in boundaries[1:-1])


def _nearest_safe_split(
    model: CraneAllocationModel,
    sorted_tasks: tuple[EventTask, ...],
    target: int,
    lower: int,
    upper: int,
) -> int:
    target = min(max(target, lower), upper)
    for distance in range(max(len(sorted_tasks), 1) + 1):
        candidates = (target - distance, target + distance)
        for split in candidates:
            if lower <= split <= upper and _can_split_between(model, sorted_tasks, split):
                return split
    return target


def _repair_boundaries(
    model: CraneAllocationModel,
    sorted_tasks: tuple[EventTask, ...],
    raw_boundaries: tuple[int, ...],
) -> tuple[int, ...]:
    task_count = len(sorted_tasks)
    boundaries = [0]
    for raw in raw_boundaries[1:-1]:
        split = _nearest_safe_split(
            model,
            sorted_tasks,
            raw,
            boundaries[-1],
            task_count,
        )
        boundaries.append(split)
    boundaries.append(task_count)
    return tuple(boundaries)


def _equal_count_boundaries(
    model: CraneAllocationModel,
    sorted_tasks: tuple[EventTask, ...],
    cranes: tuple[int, ...],
) -> tuple[int, ...]:
    task_count = len(sorted_tasks)
    raw = tuple(round(index * task_count / len(cranes)) for index in range(len(cranes) + 1))
    return _repair_boundaries(model, sorted_tasks, raw)


def _equal_work_boundaries(
    model: CraneAllocationModel,
    sorted_tasks: tuple[EventTask, ...],
    cranes: tuple[int, ...],
) -> tuple[int, ...]:
    total_work = sum(task.processing_time for task in sorted_tasks)
    boundaries = [0]
    cursor = 0
    accumulated = 0.0
    for crane_index in range(1, len(cranes)):
        target = total_work * crane_index / len(cranes)
        while cursor < len(sorted_tasks) and accumulated < target:
            accumulated += sorted_tasks[cursor].processing_time
            cursor += 1
        boundaries.append(cursor)
    boundaries.append(len(sorted_tasks))
    return _repair_boundaries(model, sorted_tasks, tuple(boundaries))


def _initial_position_boundaries(
    model: CraneAllocationModel,
    sorted_tasks: tuple[EventTask, ...],
    cranes: tuple[int, ...],
    initial_positions: dict[int, float],
) -> tuple[int, ...]:
    boundaries = [0]
    for left_crane, right_crane in zip(cranes, cranes[1:]):
        midpoint = (initial_positions[left_crane] + initial_positions[right_crane]) / 2
        split = sum(1 for task in sorted_tasks if task.position <= midpoint)
        boundaries.append(split)
    boundaries.append(len(sorted_tasks))
    return _repair_boundaries(model, sorted_tasks, tuple(boundaries))


def _ship_risk_boundaries(
    model: CraneAllocationModel,
    sorted_tasks: tuple[EventTask, ...],
    cranes: tuple[int, ...],
) -> tuple[int, ...]:
    work_by_ship = _ship_work(model)
    risk_by_ship = {
        ship.name: work_by_ship[ship.name]
        / max(ship.latest_departure_time - ship.arrival_time, 1e-9)
        for ship in model.ships
    }
    total_risk = sum(risk_by_ship.values())
    if total_risk <= 0:
        return _equal_work_boundaries(model, sorted_tasks, cranes)

    crane_count_by_ship = {
        ship.name: max(1, round(len(cranes) * risk_by_ship[ship.name] / total_risk))
        for ship in model.ships
    }
    while sum(crane_count_by_ship.values()) > len(cranes):
        name = min(crane_count_by_ship, key=lambda key: (crane_count_by_ship[key], risk_by_ship[key]))
        if crane_count_by_ship[name] <= 1:
            break
        crane_count_by_ship[name] -= 1
    while sum(crane_count_by_ship.values()) < len(cranes):
        name = max(crane_count_by_ship, key=lambda key: risk_by_ship[key] / crane_count_by_ship[key])
        crane_count_by_ship[name] += 1

    raw_boundaries = [0]
    task_index_by_ship: dict[str, list[int]] = {}
    for index, task in enumerate(sorted_tasks):
        task_index_by_ship.setdefault(task.ship_name, []).append(index)

    for ship in sorted(model.ships, key=lambda item: min(task.position for task in sorted_tasks if task.ship_name == item.name)):
        indices = task_index_by_ship.get(ship.name, [])
        if not indices:
            continue
        start = indices[0]
        stop = indices[-1] + 1
        ship_tasks = sorted_tasks[start:stop]
        local_cranes = crane_count_by_ship[ship.name]
        ship_total_work = sum(task.processing_time for task in ship_tasks)
        cursor = start
        accumulated = 0.0
        for local_index in range(1, local_cranes):
            target = ship_total_work * local_index / local_cranes
            while cursor < stop and accumulated < target:
                accumulated += sorted_tasks[cursor].processing_time
                cursor += 1
            raw_boundaries.append(cursor)
        if stop < len(sorted_tasks):
            raw_boundaries.append(stop)

    while len(raw_boundaries) < len(cranes):
        raw_boundaries.append(raw_boundaries[-1])
    raw_boundaries = raw_boundaries[: len(cranes)]
    raw_boundaries.append(len(sorted_tasks))
    return _repair_boundaries(model, sorted_tasks, tuple(raw_boundaries))


def _evaluate_warm_start_boundaries(
    model: CraneAllocationModel,
    sorted_tasks: tuple[EventTask, ...],
    cranes: tuple[int, ...],
    initial_positions: dict[int, float],
    boundaries: tuple[int, ...],
) -> tuple[float, dict[int, float], dict[int, float], dict[int, int]]:
    strategies = (
        "travel",
        "left_to_right",
        "right_to_left",
        "arrival",
        "latest_departure",
        "workload",
        "dynamic_groups",
        "dynamic_tasks",
        "best_group_permutation",
    )
    base_zones = _zones_from_boundaries(sorted_tasks, cranes, boundaries)
    best_objective = -inf
    best_schedule: tuple[dict[int, float], dict[int, float], dict[int, int]] | None = None
    best_zones: dict[int, tuple[EventTask, ...]] | None = None

    for strategy in strategies:
        zones = {
            crane: _order_zone_for_strategy(
                model,
                base_zones[crane],
                crane,
                initial_positions,
                strategy,
            )
            for crane in cranes
        }
        schedule = _simulate_warm_start_zones(model, zones, cranes, initial_positions)
        objective = _warm_start_objective(model, sorted_tasks, schedule[0], schedule[2])
        if objective > best_objective:
            best_objective = objective
            best_schedule = schedule
            best_zones = zones

    if best_zones is None:
        return -inf, {}, {}, {}

    improved = True
    while improved:
        improved = False
        for target_crane in cranes:
            crane_best_objective = best_objective
            crane_best_zones = best_zones
            crane_best_schedule = best_schedule
            for strategy in strategies:
                candidate_zones = dict(best_zones)
                candidate_zones[target_crane] = _order_zone_for_strategy(
                    model,
                    base_zones[target_crane],
                    target_crane,
                    initial_positions,
                    strategy,
                )
                schedule = _simulate_warm_start_zones(
                    model,
                    candidate_zones,
                    cranes,
                    initial_positions,
                )
                objective = _warm_start_objective(model, sorted_tasks, schedule[0], schedule[2])
                if objective > crane_best_objective + 1e-9:
                    crane_best_objective = objective
                    crane_best_zones = candidate_zones
                    crane_best_schedule = schedule
            if crane_best_objective > best_objective + 1e-9:
                best_objective = crane_best_objective
                best_zones = crane_best_zones
                best_schedule = crane_best_schedule
                improved = True

    if best_schedule is None:
        return -inf, {}, {}, {}
    return best_objective, *best_schedule


def _local_search_zone_boundaries(
    model: CraneAllocationModel,
    sorted_tasks: tuple[EventTask, ...],
    cranes: tuple[int, ...],
    initial_positions: dict[int, float],
    seed_boundaries: tuple[int, ...],
) -> tuple[int, ...]:
    current = _repair_boundaries(model, sorted_tasks, seed_boundaries)
    best = current
    best_objective = _evaluate_warm_start_boundaries(
        model,
        sorted_tasks,
        cranes,
        initial_positions,
        best,
    )[0]
    tabu: set[tuple[int, ...]] = {best}

    for _ in range(80):
        improved = False
        candidate_best = best
        candidate_objective = best_objective
        for boundary_index in range(1, len(cranes)):
            for step in (-5, -3, -2, -1, 1, 2, 3, 5):
                raw = list(best)
                raw[boundary_index] += step
                candidate = _repair_boundaries(model, sorted_tasks, tuple(raw))
                if candidate in tabu or not _is_valid_boundary_tuple(model, sorted_tasks, candidate):
                    continue
                objective = _evaluate_warm_start_boundaries(
                    model,
                    sorted_tasks,
                    cranes,
                    initial_positions,
                    candidate,
                )[0]
                tabu.add(candidate)
                if objective > candidate_objective + 1e-9:
                    candidate_best = candidate
                    candidate_objective = objective
                    improved = True
        if not improved:
            break
        best = candidate_best
        best_objective = candidate_objective
    return best


def _fast_boundary_objective(
    model: CraneAllocationModel,
    sorted_tasks: tuple[EventTask, ...],
    cranes: tuple[int, ...],
    initial_positions: dict[int, float],
    boundaries: tuple[int, ...],
) -> float:
    zones = _zones_from_boundaries(sorted_tasks, cranes, boundaries)
    ordered_zones = {
        crane: _order_zone_dynamic_tasks(model, zones[crane], initial_positions[crane])
        for crane in cranes
    }
    schedule = _simulate_warm_start_zones(model, ordered_zones, cranes, initial_positions)
    return _warm_start_objective(model, sorted_tasks, schedule[0], schedule[2])


def _anneal_zone_boundaries(
    model: CraneAllocationModel,
    sorted_tasks: tuple[EventTask, ...],
    cranes: tuple[int, ...],
    initial_positions: dict[int, float],
    seed_boundaries: tuple[tuple[int, ...], ...],
    *,
    iterations: int = 90,
) -> tuple[tuple[int, ...], ...]:
    """Black-box split search inspired by dual annealing.

    The MILP remains unchanged.  The annealer only searches contiguous crane
    split boundaries and scores them with the same deterministic schedule
    simulator used for MIP starts.
    """

    if not seed_boundaries or len(cranes) <= 1:
        return ()

    rng = random.Random(20260610 + len(sorted_tasks) * 31 + len(cranes))
    current = max(
        (_repair_boundaries(model, sorted_tasks, boundaries) for boundaries in seed_boundaries),
        key=lambda boundaries: _fast_boundary_objective(
            model,
            sorted_tasks,
            cranes,
            initial_positions,
            boundaries,
        ),
    )
    current_score = _fast_boundary_objective(
        model,
        sorted_tasks,
        cranes,
        initial_positions,
        current,
    )
    best_seen: dict[tuple[int, ...], float] = {current: current_score}
    best = current
    best_score = current_score
    task_count = len(sorted_tasks)

    for step_index in range(iterations):
        temperature = max(0.05, 1.0 - step_index / max(iterations, 1))
        span = max(1, round(task_count * (0.18 * temperature + 0.02)))
        raw = list(current)
        changes = 1 + (1 if rng.random() < 0.25 else 0)
        for _ in range(changes):
            boundary_index = rng.randrange(1, len(cranes))
            raw[boundary_index] += rng.randint(-span, span)
        raw[1:-1] = sorted(raw[1:-1])
        candidate = _repair_boundaries(model, sorted_tasks, tuple(raw))
        if not _is_valid_boundary_tuple(model, sorted_tasks, candidate):
            continue
        candidate_score = best_seen.get(candidate)
        if candidate_score is None:
            candidate_score = _fast_boundary_objective(
                model,
                sorted_tasks,
                cranes,
                initial_positions,
                candidate,
            )
            best_seen[candidate] = candidate_score

        delta = candidate_score - current_score
        scale = max(abs(best_score), 1.0)
        if delta >= 0 or rng.random() < exp(delta / (scale * max(temperature, 1e-6))):
            current = candidate
            current_score = candidate_score
        if candidate_score > best_score:
            best = candidate
            best_score = candidate_score

    ranked = sorted(best_seen.items(), key=lambda item: item[1], reverse=True)
    return tuple(boundaries for boundaries, _ in ranked[:5] if boundaries != best) + (best,)


def _warm_start_zone_candidates(
    model: CraneAllocationModel,
    tasks: tuple[EventTask, ...],
    cranes: tuple[int, ...],
    initial_positions: dict[int, float],
) -> tuple[dict[int, tuple[EventTask, ...]], ...]:
    sorted_tasks = tuple(sorted(tasks, key=lambda task: task.position))
    task_count = len(sorted_tasks)
    dp_zones = _build_contiguous_zone_warm_start(model, tasks, cranes, initial_positions)
    seed_boundaries = {
        _zone_boundaries_from_zones(sorted_tasks, cranes, dp_zones),
        _equal_count_boundaries(model, sorted_tasks, cranes),
        _equal_work_boundaries(model, sorted_tasks, cranes),
        _initial_position_boundaries(model, sorted_tasks, cranes, initial_positions),
        _ship_risk_boundaries(model, sorted_tasks, cranes),
    }
    annealed_boundaries = set(
        _anneal_zone_boundaries(
            model,
            sorted_tasks,
            cranes,
            initial_positions,
            tuple(seed_boundaries),
        )
    )
    improved_boundaries = {
        _local_search_zone_boundaries(
            model,
            sorted_tasks,
            cranes,
            initial_positions,
            boundaries,
        )
        for boundaries in seed_boundaries
    }
    candidates: list[dict[int, tuple[EventTask, ...]]] = [
        _zones_from_boundaries(sorted_tasks, cranes, boundaries)
        for boundaries in (*seed_boundaries, *annealed_boundaries, *improved_boundaries)
        if _is_valid_boundary_tuple(model, sorted_tasks, boundaries)
    ]

    if len(cranes) <= 4 and task_count <= 80 and task_count >= len(cranes):
        safe_splits = [
            split
            for split in range(1, task_count)
            if _can_split_between(model, sorted_tasks, split)
        ]
        for split_points in combinations(safe_splits, len(cranes) - 1):
            boundaries = (0, *split_points, task_count)
            zones = {
                crane: sorted_tasks[boundaries[index] : boundaries[index + 1]]
                for index, crane in enumerate(cranes)
            }
            candidates.append(zones)

    seen: set[tuple[tuple[int, ...], ...]] = set()
    unique_candidates: list[dict[int, tuple[EventTask, ...]]] = []
    for zones in candidates:
        key = tuple(tuple(task.task_id for task in zones[crane]) for crane in cranes)
        if key in seen:
            continue
        seen.add(key)
        unique_candidates.append(zones)
    return tuple(unique_candidates)


def _ship_work(model: CraneAllocationModel) -> dict[str, float]:
    return {
        ship.name: sum(ship.hold_work)
        for ship in model.ships
    }


def _order_group_from_position(
    model: CraneAllocationModel,
    tasks: tuple[EventTask, ...],
    current_position: float,
) -> tuple[EventTask, ...]:
    if not tasks:
        return ()
    ascending = tuple(sorted(tasks, key=lambda task: task.position))
    descending = tuple(reversed(ascending))
    left_position = ascending[0].position
    right_position = ascending[-1].position
    span = right_position - left_position
    ascending_distance = abs(current_position - left_position) + span
    descending_distance = abs(current_position - right_position) + span
    if ascending_distance <= descending_distance:
        return ascending
    return descending


def _order_zone_by_ship_groups(
    model: CraneAllocationModel,
    zone: tuple[EventTask, ...],
    initial_position: float,
    strategy: str,
) -> tuple[EventTask, ...]:
    ships = _ship_by_name(model)
    work = _ship_work(model)
    groups: dict[str, list[EventTask]] = {}
    for task in zone:
        groups.setdefault(task.ship_name, []).append(task)

    if strategy == "arrival":
        ordered_ship_names = sorted(
            groups,
            key=lambda name: (ships[name].arrival_time, ships[name].latest_departure_time, -work[name]),
        )
    elif strategy == "latest_departure":
        ordered_ship_names = sorted(
            groups,
            key=lambda name: (ships[name].latest_departure_time, ships[name].arrival_time, -work[name]),
        )
    else:
        ordered_ship_names = sorted(
            groups,
            key=lambda name: (
                -work[name],
                ships[name].arrival_time,
                ships[name].latest_departure_time,
            ),
        )

    ordered_tasks: list[EventTask] = []
    current_position = initial_position
    for ship_name in ordered_ship_names:
        ordered_group = _order_group_from_position(
            model,
            tuple(groups[ship_name]),
            current_position,
        )
        ordered_tasks.extend(ordered_group)
        if ordered_group:
            current_position = ordered_group[-1].position
    return tuple(ordered_tasks)


def _simulate_task_sequence(
    model: CraneAllocationModel,
    sequence: tuple[EventTask, ...],
    current_time: float,
    current_position: float,
) -> tuple[float, float]:
    ships = _ship_by_name(model)
    for task in sequence:
        ship = ships[task.ship_name]
        travel = abs(task.position - current_position) / model.crane_travel_speed
        start_time = max(current_time + travel, ship.arrival_time)
        current_time = start_time + task.processing_time
        current_position = task.position
    return current_time, current_position


def _order_zone_dynamic_groups(
    model: CraneAllocationModel,
    zone: tuple[EventTask, ...],
    initial_position: float,
) -> tuple[EventTask, ...]:
    ships = _ship_by_name(model)
    groups: dict[str, list[EventTask]] = {}
    for task in zone:
        groups.setdefault(task.ship_name, []).append(task)

    ordered_tasks: list[EventTask] = []
    current_time = 0.0
    current_position = initial_position
    while groups:
        best_ship: str | None = None
        best_sequence: tuple[EventTask, ...] = ()
        best_score: tuple[float, float] = (inf, inf)
        best_finish = inf

        for ship_name, group in groups.items():
            sequence = _order_group_from_position(model, tuple(group), current_position)
            finish_time, _ = _simulate_task_sequence(
                model,
                sequence,
                current_time,
                current_position,
            )
            ship = ships[ship_name]
            score = (max(0.0, finish_time - ship.latest_departure_time), finish_time)
            if (score, finish_time) < (best_score, best_finish):
                best_ship = ship_name
                best_sequence = sequence
                best_score = score
                best_finish = finish_time

        if best_ship is None:
            break
        ordered_tasks.extend(best_sequence)
        current_time, current_position = _simulate_task_sequence(
            model,
            best_sequence,
            current_time,
            current_position,
        )
        del groups[best_ship]

    return tuple(ordered_tasks)


def _order_zone_dynamic_tasks(
    model: CraneAllocationModel,
    zone: tuple[EventTask, ...],
    initial_position: float,
) -> tuple[EventTask, ...]:
    ships = _ship_by_name(model)
    remaining = list(zone)
    ordered_tasks: list[EventTask] = []
    current_time = 0.0
    current_position = initial_position

    while remaining:
        best_index = 0
        best_score: tuple[float, float] = (inf, inf)
        best_finish = inf
        best_travel = inf
        for index, task in enumerate(remaining):
            ship = ships[task.ship_name]
            travel = abs(task.position - current_position) / model.crane_travel_speed
            start_time = max(current_time + travel, ship.arrival_time)
            finish_time = start_time + task.processing_time
            score = (max(0.0, finish_time - ship.latest_departure_time), finish_time)
            if (score, finish_time, travel) < (best_score, best_finish, best_travel):
                best_index = index
                best_score = score
                best_finish = finish_time
                best_travel = travel

        task = remaining.pop(best_index)
        ordered_tasks.append(task)
        current_time, current_position = _simulate_task_sequence(
            model,
            (task,),
            current_time,
            current_position,
        )

    return tuple(ordered_tasks)


def _order_zone_best_group_permutation(
    model: CraneAllocationModel,
    zone: tuple[EventTask, ...],
    initial_position: float,
) -> tuple[EventTask, ...]:
    ships = _ship_by_name(model)
    groups: dict[str, list[EventTask]] = {}
    for task in zone:
        groups.setdefault(task.ship_name, []).append(task)

    if len(groups) > 6:
        return _order_zone_dynamic_groups(model, zone, initial_position)

    best_score = -inf
    best_order: tuple[EventTask, ...] = ()
    for ship_order in permutations(groups):
        current_time = 0.0
        current_position = initial_position
        ordered_tasks: list[EventTask] = []
        local_score = 0.0

        for ship_name in ship_order:
            ordered_group = _order_group_from_position(
                model,
                tuple(groups[ship_name]),
                current_position,
            )
            current_time, current_position = _simulate_task_sequence(
                model,
                ordered_group,
                current_time,
                current_position,
            )
            ordered_tasks.extend(ordered_group)
            lateness = max(0.0, current_time - ships[ship_name].latest_departure_time)
            local_score += model.horizon - current_time - lateness

        if local_score > best_score:
            best_score = local_score
            best_order = tuple(ordered_tasks)

    return best_order


def _order_zone_for_strategy(
    model: CraneAllocationModel,
    zone: tuple[EventTask, ...],
    crane: int,
    initial_positions: dict[int, float],
    strategy: str,
) -> tuple[EventTask, ...]:
    if strategy == "travel":
        _, ordered_segment = _segment_travel_and_order(
            model,
            zone,
            initial_positions[crane],
        )
        return ordered_segment
    if strategy == "left_to_right":
        return tuple(sorted(zone, key=lambda task: task.position))
    if strategy == "right_to_left":
        return tuple(sorted(zone, key=lambda task: task.position, reverse=True))
    if strategy == "dynamic_groups":
        return _order_zone_dynamic_groups(model, zone, initial_positions[crane])
    if strategy == "dynamic_tasks":
        return _order_zone_dynamic_tasks(model, zone, initial_positions[crane])
    if strategy == "best_group_permutation":
        return _order_zone_best_group_permutation(model, zone, initial_positions[crane])
    return _order_zone_by_ship_groups(
        model,
        zone,
        initial_positions[crane],
        strategy,
    )


def _simulate_warm_start_zones(
    model: CraneAllocationModel,
    zones: dict[int, tuple[EventTask, ...]],
    cranes: tuple[int, ...],
    initial_positions: dict[int, float],
) -> tuple[dict[int, float], dict[int, float], dict[int, int]]:
    ships = _ship_by_name(model)
    task_start: dict[int, float] = {}
    task_finish: dict[int, float] = {}
    assigned_crane: dict[int, int] = {}

    for crane in cranes:
        current_time = 0.0
        current_position = initial_positions[crane]
        for task in zones[crane]:
            ship = ships[task.ship_name]
            travel = abs(task.position - current_position) / model.crane_travel_speed
            task_start[task.task_id] = max(current_time + travel, ship.arrival_time)
            task_finish[task.task_id] = (
                task_start[task.task_id]
                + processing_time_on_crane(model, task, crane)
            )
            assigned_crane[task.task_id] = crane
            current_time = task_finish[task.task_id]
            current_position = task.position

    return task_start, task_finish, assigned_crane


def _warm_start_objective(
    model: CraneAllocationModel,
    tasks: tuple[EventTask, ...],
    task_start: dict[int, float],
    assigned_crane: dict[int, int],
) -> float:
    ships = _ship_by_name(model)
    ship_finish: dict[str, list[float]] = {ship.name: [] for ship in model.ships}
    ship_unfinished: dict[str, float] = {ship.name: 0.0 for ship in model.ships}

    for task in tasks:
        ship = ships[task.ship_name]
        if task.task_id not in assigned_crane or task.task_id not in task_start:
            ship_unfinished[task.ship_name] += task.container_count
            continue
        latest_departure = _ship_departure_ub(ship, model.horizon)
        start_time = task_start[task.task_id]
        available_duration = max(0.0, latest_departure - start_time)
        crane = assigned_crane[task.task_id]
        full_duration = processing_time_on_crane(model, task, crane)
        work_duration = min(full_duration, available_duration)
        completed = min(task.container_count, work_duration * model.crane_productivity[crane])
        if completed > 1e-9:
            ship_finish[task.ship_name].append(start_time + work_duration)
        ship_unfinished[task.ship_name] += max(0.0, task.container_count - completed)

    objective = 0.0
    for ship in model.ships:
        latest_departure = _ship_departure_ub(ship, model.horizon)
        unfinished = ship_unfinished[ship.name]
        if unfinished > 1e-7:
            departure = latest_departure
        else:
            departure = min(
                latest_departure,
                max([ship.arrival_time + ship.minimum_berth_time, *ship_finish[ship.name]]),
            )
        objective += model.objective_time_coefficient * departure
        objective += model.objective_penalty_coefficient * unfinished

    # Candidate search maximizes scores; negate the minimization objective.
    return -objective


def _build_best_warm_start_schedule(
    model: CraneAllocationModel,
    tasks: tuple[EventTask, ...],
    cranes: tuple[int, ...],
    initial_positions: dict[int, float],
) -> tuple[dict[int, float], dict[int, float], dict[int, int]]:
    candidates = build_warm_start_schedule_candidates(
        model,
        tasks,
        cranes,
        initial_positions,
        limit=1,
    )
    if candidates:
        return candidates[0]
    fallback = _fallback_ordered_zones(tasks, cranes)
    return _simulate_warm_start_zones(model, fallback, cranes, initial_positions)


def build_warm_start_schedule_candidates(
    model: CraneAllocationModel,
    tasks: tuple[EventTask, ...],
    cranes: tuple[int, ...],
    initial_positions: dict[int, float],
    *,
    limit: int,
) -> tuple[tuple[dict[int, float], dict[int, float], dict[int, int]], ...]:
    strategies = (
        "travel",
        "left_to_right",
        "right_to_left",
        "arrival",
        "latest_departure",
        "workload",
        "dynamic_groups",
        "dynamic_tasks",
        "best_group_permutation",
    )
    candidates: list[tuple[float, tuple[dict[int, float], dict[int, float], dict[int, int]]]] = []
    seen: set[tuple[tuple[int, tuple[int, ...]], ...]] = set()

    for base_zones in _warm_start_zone_candidates(model, tasks, cranes, initial_positions):
        for strategy in strategies:
            zones = {
                crane: _order_zone_for_strategy(
                    model,
                    base_zones[crane],
                    crane,
                    initial_positions,
                    strategy,
                )
                for crane in cranes
            }
            schedule = _simulate_warm_start_zones(model, zones, cranes, initial_positions)
            task_start, _, assigned_crane = schedule
            key = tuple(
                (
                    crane,
                    tuple(
                        task_id
                        for task_id, assigned in sorted(
                            assigned_crane.items(),
                            key=lambda item: task_start[item[0]],
                        )
                        if assigned == crane
                    ),
                )
                for crane in cranes
            )
            if key in seen:
                continue
            seen.add(key)
            objective = _warm_start_objective(model, tasks, schedule[0], schedule[2])
            candidates.append((objective, schedule))

    if not candidates:
        fallback = _fallback_ordered_zones(tasks, cranes)
        schedule = _simulate_warm_start_zones(model, fallback, cranes, initial_positions)
        return (schedule,)

    candidates.sort(key=lambda item: item[0], reverse=True)
    return tuple(schedule for _, schedule in candidates[:limit])


def build_continuous_event_gurobi_model(
    crane_model: CraneAllocationModel,
    *,
    enforce_ordered_crane_zones: bool = True,
    time_limit_seconds: float | None = None,
    mip_gap: float | None = None,
    output_flag: int | None = None,
    focus: int | None = 2,
    presolve: int | None = 2,
    cuts: int | None = -1,
    heuristics: float | None = 0.05,
    threads: int | None = None,
    symmetry: int | None = 2,
    numeric_focus: int | None = 1,
    improve_start_gap: float | None = None,
    no_rel_heur_time: float | None = None,
    rins: int | None = None,
    collapse_order_vars: bool = True,
    link_order_to_start_times: bool = False,
    use_branch_priorities: bool = True,
    use_objective_dominance_fixing: bool = True,
    warm_start: bool = True,
    output_lp_path: Path | None = None,
    log_path: Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Build a finite-dimensional continuous-time MILP for Gurobi.

    This is the computational counterpart of the function-based continuous-time
    model in ``quay_crane.domain.model``. Time remains continuous through start
    and finish variables. Each positive-work hold can be partially processed:
    q_ij is the completed container count, and its processing duration is
    q_ij divided by crane productivity.

    The current objective is

        min sum_i alpha * d_i
            + sum_i beta * sum_j (n_ij - q_ij),

    where d_i is the actual departure time, n_ij is the total container count
    of hold j on ship i, q_ij is the number completed before departure, alpha
    is the vessel-hour cost coefficient, and beta is the unfinished-container
    penalty cost coefficient.
    """

    if crane_model.formulation != "SCA1":
        raise ValueError("The Gurobi event model currently implements the SCA1 spatial formulation.")
    if crane_model.hold_positions is None:
        raise ValueError("The Gurobi event model requires fixed hold_positions p_ij.")
    if crane_model.quay_length is None:
        raise ValueError("The Gurobi event model requires fixed quay_length G.")
    if crane_model.delta_upper_bounds is not None:
        larger_than_one = [
            key for key, value in crane_model.delta_upper_bounds.items() if value > 1
        ]
        if larger_than_one:
            raise ValueError(
                "The finite event model represents each hold as one crane block, "
                "so Delta_ij(t) values above 1 are not supported."
            )

    gp, GRB = _import_gurobi()

    tasks = _positive_tasks(crane_model)
    ships = _ship_by_name(crane_model)
    cranes = tuple(crane_model.crane_set)
    initial_positions = _initial_positions(crane_model)
    big_m = _time_big_m(crane_model, tasks)

    model = gp.Model("continuous_event_crane_allocation")
    model.Params.Seed = 0
    _set_gurobi_parameters(
        model,
        output_flag=output_flag,
        time_limit_seconds=time_limit_seconds,
        mip_gap=mip_gap,
        focus=focus,
        presolve=presolve,
        cuts=cuts,
        heuristics=heuristics,
        threads=threads,
        log_path=log_path,
        symmetry=symmetry,
        numeric_focus=numeric_focus,
        improve_start_gap=improve_start_gap,
        no_rel_heur_time=no_rel_heur_time,
        rins=rins,
    )

    task_ids = tuple(task.task_id for task in tasks)
    task_by_id = {task.task_id: task for task in tasks}
    dominance_upper_bound: float | None = None
    if use_objective_dominance_fixing and warm_start and tasks:
        warm_start_schedules = build_warm_start_schedule_candidates(
            crane_model,
            tasks,
            cranes,
            initial_positions,
            limit=8,
        )
        if warm_start_schedules:
            dominance_upper_bound = min(
                -_warm_start_objective(crane_model, tasks, schedule[0], schedule[2])
                for schedule in warm_start_schedules
            )
    # Release-time tightening (strictly valid bound reduction, identical feasible
    # region): a task is processed by exactly one crane, so it cannot start before
    # the *fastest* crane could travel from its initial position to the hold. This
    # raises the start lower bound above the ship arrival time and, because the
    # sequencing big-M reuses this lower bound, also shrinks every big-M coefficient.
    task_start_lb = {
        task.task_id: max(
            ships[task.ship_name].arrival_time,
            min(
                _initial_travel_time(crane_model, initial_positions, crane, task)
                for crane in cranes
            ),
        )
        for task in tasks
    }
    task_start_ub = {
        task.task_id: max(
            task_start_lb[task.task_id],
            _ship_departure_ub(ships[task.ship_name], crane_model.horizon),
        )
        for task in tasks
    }
    task_finish_lb = {
        task.task_id: task_start_lb[task.task_id]
        for task in tasks
    }
    departure_lb = {
        ship.name: ship.arrival_time + ship.minimum_berth_time
        for ship in crane_model.ships
    }
    departure_ub = {
        ship.name: _ship_departure_ub(ship, crane_model.horizon)
        for ship in crane_model.ships
    }
    for task in tasks:
        if task_start_ub[task.task_id] + 1e-9 < task_start_lb[task.task_id]:
            raise ValueError(
                f"{task.ship_name}-{task.hold_index} has inconsistent start bounds."
            )
    for ship in crane_model.ships:
        if departure_ub[ship.name] + 1e-9 < departure_lb[ship.name]:
            raise ValueError(
                f"{ship.name} latest departure time is before its earliest allowed departure."
            )

    start = model.addVars(task_ids, lb=task_start_lb, ub=task_start_ub, name="start")
    task_finish_ub = {
        task.task_id: max(task_finish_lb[task.task_id], _ship_departure_ub(ships[task.ship_name], crane_model.horizon))
        for task in tasks
    }
    finish = model.addVars(task_ids, lb=task_finish_lb, ub=task_finish_ub, name="finish")
    assign = model.addVars(task_ids, cranes, vtype=GRB.BINARY, name="assign")
    ship_crane_used = model.addVars(
        crane_model.ship_set,
        cranes,
        vtype=GRB.BINARY,
        name="ship_crane_used",
    )
    max_ship_crane_count = len(cranes)
    ship_crane_count_choice = model.addVars(
        crane_model.ship_set,
        range(1, max_ship_crane_count + 1),
        vtype=GRB.BINARY,
        name="ship_crane_count_choice",
    )
    slowest_rate = min(crane_model.crane_productivity.values())
    fastest_rate = max(crane_model.crane_productivity.values())
    full_duration_upper = {
        task.task_id: task.container_count / slowest_rate for task in tasks
    }
    max_duration = {
        task.task_id: min(
            full_duration_upper[task.task_id],
            max(0.0, departure_ub[task.ship_name] - task_start_lb[task.task_id]),
        )
        for task in tasks
    }
    max_completed_containers = {
        task.task_id: min(task.container_count, max_duration[task.task_id] * fastest_rate)
        for task in tasks
    }
    completed_containers = model.addVars(
        task_ids,
        lb=0.0,
        ub=max_completed_containers,
        name="completed_containers",
    )
    duration = model.addVars(
        task_ids,
        lb=0.0,
        ub=max_duration,
        name="duration",
    )
    # Order variables. The disjunctive no-overlap constraints below are only active
    # for the (at most one) crane that processes both tasks, because the
    # `same_crane_relax` term relaxes them otherwise. A per-crane copy
    # before[l, r, q] is therefore redundant: a single before[l, r] decides the
    # processing order of the pair and is read by whichever crane owns both tasks.
    # Collapsing the copies leaves the feasible region and every optimal solution
    # unchanged while cutting the binary count by a factor of |cranes|.
    if collapse_order_vars:
        before = model.addVars(
            ((left, right) for left in task_ids for right in task_ids if left < right),
            vtype=GRB.BINARY,
            name="before",
        )

        def _before(left: int, right: int, crane: int) -> Any:
            return before[left, right]
    else:
        before = model.addVars(
            ((left, right, crane) for left in task_ids for right in task_ids if left < right for crane in cranes),
            vtype=GRB.BINARY,
            name="before",
        )

        def _before(left: int, right: int, crane: int) -> Any:
            return before[left, right, crane]

    departure = model.addVars(crane_model.ship_set, lb=departure_lb, ub=departure_ub, name="departure")
    all_done = model.addVars(crane_model.ship_set, vtype=GRB.BINARY, name="all_done")

    if use_branch_priorities:
        for variable in ship_crane_count_choice.values():
            variable.BranchPriority = 40
        for variable in ship_crane_used.values():
            variable.BranchPriority = 35
        for variable in assign.values():
            variable.BranchPriority = 20
        for variable in before.values():
            variable.BranchPriority = 1
        for variable in all_done.values():
            variable.BranchPriority = 30

    for task in tasks:
        completion = gp.quicksum(assign[task.task_id, crane] for crane in cranes)
        task_can_fit = max_duration[task.task_id] > 1e-9
        model.addConstr(
            completion <= (1 if task_can_fit else 0),
            name=f"assign_if_reachable_{task.ship_name}_{task.hold_index}",
        )
        model.addConstr(
            completion <= 1,
            name=f"at_most_one_crane_{task.ship_name}_{task.hold_index}",
        )
        model.addConstr(
            completed_containers[task.task_id] <= max_completed_containers[task.task_id] * completion,
            name=f"containers_only_if_assigned_{task.ship_name}_{task.hold_index}",
        )
        model.addConstr(
            completed_containers[task.task_id] >= COMPLETION_EPSILON_TEU * completion,
            name=f"assigned_only_if_positive_work_{task.ship_name}_{task.hold_index}",
        )
        for crane in cranes:
            model.addConstr(
                assign[task.task_id, crane] <= ship_crane_used[task.ship_name, crane],
                name=f"ship_crane_used_if_assign_{task.ship_name}_{task.hold_index}_{crane}",
            )
        model.addConstr(
            duration[task.task_id] <= full_duration_upper[task.task_id] * completion,
            name=f"duration_only_if_assigned_{task.ship_name}_{task.hold_index}",
        )
        for crane in cranes:
            rate = crane_model.crane_productivity[crane]
            duration_m = full_duration_upper[task.task_id]
            model.addConstr(
                duration[task.task_id]
                >= completed_containers[task.task_id] / rate
                - duration_m * (1 - assign[task.task_id, crane]),
                name=f"duration_rate_lower_{task.ship_name}_{task.hold_index}_{crane}",
            )
            model.addConstr(
                duration[task.task_id]
                <= completed_containers[task.task_id] / rate
                + duration_m * (1 - assign[task.task_id, crane]),
                name=f"duration_rate_upper_{task.ship_name}_{task.hold_index}_{crane}",
            )
        model.addConstr(
            finish[task.task_id] == start[task.task_id] + duration[task.task_id],
            name=f"duration_{task.ship_name}_{task.hold_index}",
        )

        for crane in cranes:
            initial_travel = _initial_travel_time(crane_model, initial_positions, crane, task)
            if initial_travel <= task_start_lb[task.task_id]:
                continue
            initial_m = _initial_reach_big_m(initial_travel, task_start_lb[task.task_id])
            model.addConstr(
                start[task.task_id]
                >= initial_travel
                - initial_m * (1 - assign[task.task_id, crane]),
                name=f"initial_reach_{task.ship_name}_{task.hold_index}_{crane}",
            )

    if collapse_order_vars and link_order_to_start_times:
        # Make the collapsed pair-order binaries describe chronological order.
        # For tasks on different cranes this adds no no-overlap requirement; it
        # only removes free binary choices because any feasible schedule can set
        # before[l, r] according to the two start times.
        for left_id in task_ids:
            for right_id in task_ids:
                if left_id >= right_id:
                    continue
                right_after_left_m = max(0.0, task_start_ub[left_id] - task_start_lb[right_id])
                left_after_right_m = max(0.0, task_start_ub[right_id] - task_start_lb[left_id])
                model.addConstr(
                    start[right_id]
                    >= start[left_id]
                    - right_after_left_m * (1 - before[left_id, right_id]),
                    name=f"chronology_{left_id}_before_{right_id}",
                )
                model.addConstr(
                    start[left_id]
                    >= start[right_id]
                    - left_after_right_m * before[left_id, right_id],
                    name=f"chronology_{right_id}_before_{left_id}",
                )

    if enforce_ordered_crane_zones:
        sorted_tasks = tuple(sorted(tasks, key=lambda task: (task.position, task.task_id)))
        for left_index, left in enumerate(sorted_tasks):
            for right in sorted_tasks[left_index + 1 :]:
                position_gap = right.position - left.position
                # Every distinct pair of work locations closer than the required
                # separation must use the same crane when both are assigned.  It
                # is not sufficient to constrain only neighbors in the full task
                # list: an unassigned intermediate task would break transitivity.
                if position_gap < crane_model.safe_distance:
                    left_completion = gp.quicksum(assign[left.task_id, crane] for crane in cranes)
                    right_completion = gp.quicksum(assign[right.task_id, crane] for crane in cranes)
                    for crane in cranes:
                        model.addConstr(
                            assign[left.task_id, crane] - assign[right.task_id, crane]
                            <= 1 - right_completion,
                            name=f"same_safe_cluster_left_{left.task_id}_{right.task_id}_q{crane}",
                        )
                        model.addConstr(
                            assign[right.task_id, crane] - assign[left.task_id, crane]
                            <= 1 - left_completion,
                            name=f"same_safe_cluster_right_{left.task_id}_{right.task_id}_q{crane}",
                        )
                # Enforce monotone crane indices for every strictly ordered pair.
                # Applying this only to consecutive tasks is insufficient when
                # one of those consecutive tasks remains unassigned.
                if left.position < right.position:
                    left_completion = gp.quicksum(assign[left.task_id, crane] for crane in cranes)
                    for crane_limit in cranes[:-1]:
                        lower_or_equal_left = gp.quicksum(
                            assign[left.task_id, crane]
                            for crane in cranes
                            if crane <= crane_limit
                        )
                        lower_or_equal_right = gp.quicksum(
                            assign[right.task_id, crane]
                            for crane in cranes
                            if crane <= crane_limit
                        )
                        model.addConstr(
                            lower_or_equal_left + (1 - left_completion) >= lower_or_equal_right,
                            name=(
                                "monotone_ordered_assignment_"
                                f"{left.task_id}_{right.task_id}_up_to_q{crane_limit}"
                            ),
                        )

    for left_id in task_ids:
        left = task_by_id[left_id]
        for right_id in task_ids:
            if left_id >= right_id:
                continue
            right = task_by_id[right_id]
            for crane in cranes:
                travel_left_to_right = _travel_time(crane_model, left, right)
                travel_right_to_left = _travel_time(crane_model, right, left)
                left_to_right_m = max(
                    0.0,
                    task_finish_ub[left_id] + travel_left_to_right - task_start_lb[right_id],
                )
                right_to_left_m = max(
                    0.0,
                    task_finish_ub[right_id] + travel_right_to_left - task_start_lb[left_id],
                )
                same_crane_relax_left_to_right = (
                    left_to_right_m * (2 - assign[left_id, crane] - assign[right_id, crane])
                )
                same_crane_relax_right_to_left = (
                    right_to_left_m * (2 - assign[left_id, crane] - assign[right_id, crane])
                )
                model.addConstr(
                    start[right_id]
                    >= finish[left_id]
                    + travel_left_to_right
                    - left_to_right_m * (1 - _before(left_id, right_id, crane))
                    - same_crane_relax_left_to_right,
                    name=f"sequence_{left_id}_before_{right_id}_q{crane}",
                )
                model.addConstr(
                    start[left_id]
                    >= finish[right_id]
                    + travel_right_to_left
                    - right_to_left_m * _before(left_id, right_id, crane)
                    - same_crane_relax_right_to_left,
                    name=f"sequence_{right_id}_before_{left_id}_q{crane}",
                )

    if enforce_ordered_crane_zones:
        tasks_by_ship = {
            ship.name: tuple(task for task in tasks if task.ship_name == ship.name)
            for ship in crane_model.ships
        }
        ship_position_bounds = {
            ship_name: (
                min(task.position for task in ship_tasks),
                max(task.position for task in ship_tasks),
            )
            for ship_name, ship_tasks in tasks_by_ship.items()
            if ship_tasks
        }
        for left_ship in crane_model.ships:
            if left_ship.name not in ship_position_bounds:
                continue
            left_min, left_max = ship_position_bounds[left_ship.name]
            for right_ship in crane_model.ships:
                if right_ship.name not in ship_position_bounds or left_ship.name == right_ship.name:
                    continue
                right_min, right_max = ship_position_bounds[right_ship.name]
                if left_max + crane_model.safe_distance > right_min + 1e-9:
                    continue
                for lower_crane in cranes:
                    for higher_crane in cranes:
                        if lower_crane >= higher_crane:
                            continue
                        model.addConstr(
                            ship_crane_used[left_ship.name, higher_crane]
                            + ship_crane_used[right_ship.name, lower_crane]
                            <= 1,
                            name=(
                                "ship_level_no_crossing_"
                                f"{left_ship.name}_{right_ship.name}_"
                                f"{higher_crane}_{lower_crane}"
                            ),
                        )

        # Upper-ship suffix-availability cuts.
        #
        # Because the monotone ordered-assignment constraints force completed-task
        # crane indices to be non-decreasing in position, every crane serving the
        # right (upper) ship has an index >= every crane serving the left (lower)
        # ship. Hence if the lower ship uses crane c, the upper ship can only use
        # cranes in the suffix {c, c+1, ..., max}. Its completion time is therefore
        # at least the best ordered-zone completion lower bound achievable with any
        # crane subset drawn from that suffix. This is a strictly valid inequality
        # (it never removes a feasible completion): it only forbids the LP from
        # crediting the upper ship with the globally cheapest crane subset (the low
        # cranes) while those cranes are simultaneously occupied by the lower ship.
        ordered_cranes = tuple(sorted(cranes))
        for lower_ship in crane_model.ships:
            if lower_ship.name not in ship_position_bounds:
                continue
            lower_min, lower_max = ship_position_bounds[lower_ship.name]
            for upper_ship in crane_model.ships:
                if (
                    upper_ship.name not in ship_position_bounds
                    or upper_ship.name == lower_ship.name
                ):
                    continue
                upper_min, _ = ship_position_bounds[upper_ship.name]
                # Require the lower ship to lie strictly left of the upper ship's
                # zone (with safe distance) so the cross-ship monotone ordering of
                # crane indices is in force.
                if lower_max + crane_model.safe_distance > upper_min + 1e-9:
                    continue
                upper_tasks = tasks_by_ship[upper_ship.name]
                if not upper_tasks:
                    continue
                for crane_index, crane in enumerate(ordered_cranes):
                    suffix = ordered_cranes[crane_index:]
                    suffix_completion_lb = min(
                        _single_ship_ordered_zone_departure_lower_bound(
                            crane_model,
                            upper_tasks,
                            crane_subset,
                            initial_positions,
                            upper_ship,
                        )
                        for subset_size in range(1, len(suffix) + 1)
                        for crane_subset in combinations(suffix, subset_size)
                    )
                    suffix_m = max(
                        0.0,
                        suffix_completion_lb - departure_lb[upper_ship.name],
                    )
                    if suffix_m <= 1e-9:
                        continue
                    model.addConstr(
                        departure[upper_ship.name]
                        >= suffix_completion_lb
                        - suffix_m * (1 - ship_crane_used[lower_ship.name, crane])
                        - suffix_m * (1 - all_done[upper_ship.name]),
                        name=(
                            "upper_ship_suffix_availability_"
                            f"{upper_ship.name}_if_{lower_ship.name}_uses_{crane}"
                        ),
                    )

    for ship in crane_model.ships:
        ship_tasks = tuple(task for task in tasks if task.ship_name == ship.name)
        if ship_tasks:
            ship_parallel_capacity = min(crane_model.cranes, len(ship_tasks))
            if enforce_ordered_crane_zones:
                complete_departure_lb = _single_ship_ordered_zone_departure_lower_bound(
                    crane_model,
                    ship_tasks,
                    cranes,
                    initial_positions,
                    ship,
                )
                complete_departure_lb_by_crane_count = {
                    crane_count: min(
                        _single_ship_ordered_zone_departure_lower_bound(
                            crane_model,
                            ship_tasks,
                            crane_subset,
                            initial_positions,
                            ship,
                        )
                        for crane_subset in combinations(cranes, crane_count)
                    )
                    for crane_count in range(1, max_ship_crane_count + 1)
                }
                complete_departure_lb_by_crane_subset = {
                    crane_subset: _single_ship_ordered_zone_departure_lower_bound(
                        crane_model,
                        ship_tasks,
                        crane_subset,
                        initial_positions,
                        ship,
                    )
                    for crane_count in range(1, max_ship_crane_count + 1)
                    for crane_subset in combinations(cranes, crane_count)
                }
            else:
                # Ordered-zone completion bounds are not valid for the relaxed
                # model.  Retain only the universal vessel-window lower bound.
                complete_departure_lb = departure_lb[ship.name]
                complete_departure_lb_by_crane_count = {
                    crane_count: departure_lb[ship.name]
                    for crane_count in range(1, max_ship_crane_count + 1)
                }
                complete_departure_lb_by_crane_subset = {
                    crane_subset: departure_lb[ship.name]
                    for crane_count in range(1, max_ship_crane_count + 1)
                    for crane_subset in combinations(cranes, crane_count)
                }
            ship_crane_count = gp.quicksum(
                ship_crane_used[ship.name, crane] for crane in cranes
            )
            for crane in cranes:
                model.addConstr(
                    ship_crane_used[ship.name, crane]
                    <= gp.quicksum(assign[task.task_id, crane] for task in ship_tasks),
                    name=f"ship_crane_used_only_if_assigned_{ship.name}_{crane}",
                )
            model.addConstr(
                gp.quicksum(
                    ship_crane_count_choice[ship.name, crane_count]
                    for crane_count in range(1, max_ship_crane_count + 1)
                )
                == all_done[ship.name],
                name=f"choose_ship_crane_count_if_complete_{ship.name}",
            )
            model.addConstr(
                ship_crane_count
                - gp.quicksum(
                    crane_count * ship_crane_count_choice[ship.name, crane_count]
                    for crane_count in range(1, max_ship_crane_count + 1)
                )
                <= max_ship_crane_count * (1 - all_done[ship.name]),
                name=f"ship_crane_count_choice_upper_{ship.name}",
            )
            model.addConstr(
                ship_crane_count
                - gp.quicksum(
                    crane_count * ship_crane_count_choice[ship.name, crane_count]
                    for crane_count in range(1, max_ship_crane_count + 1)
                )
                >= -max_ship_crane_count * (1 - all_done[ship.name]),
                name=f"ship_crane_count_choice_lower_{ship.name}",
            )
            model.addConstr(
                departure[ship.name]
                >= ship.arrival_time
                + gp.quicksum(duration[task.task_id] for task in ship_tasks) / ship_parallel_capacity,
                name=f"departure_after_processed_capacity_{ship.name}",
            )
            model.addConstr(
                gp.quicksum(duration[task.task_id] for task in ship_tasks)
                <= crane_model.cranes * max(0.0, departure_ub[ship.name] - ship.arrival_time),
                name=f"ship_total_window_capacity_{ship.name}",
            )
            completion_fractions = [
                completed_containers[task.task_id] / task.container_count
                for task in ship_tasks
            ]
            total_unfinished = gp.quicksum(
                task.container_count - completed_containers[task.task_id]
                for task in ship_tasks
            )
            model.addConstr(
                total_unfinished >= COMPLETION_EPSILON_TEU * (1 - all_done[ship.name]),
                name=f"incomplete_has_positive_unfinished_{ship.name}",
            )
            for task, completion_fraction in zip(ship_tasks, completion_fractions):
                model.addConstr(
                    all_done[ship.name] <= completion_fraction,
                    name=f"all_done_implies_{ship.name}_{task.hold_index}",
                )
            force_ship_complete = False
            if dominance_upper_bound is not None:
                unfinished_objective_lb = (
                    crane_model.objective_time_coefficient * departure_ub[ship.name]
                    + sum(
                        crane_model.objective_time_coefficient * departure_lb[other_ship.name]
                        for other_ship in crane_model.ships
                        if other_ship.name != ship.name
                    )
                )
                if unfinished_objective_lb > dominance_upper_bound + 1e-7:
                    force_ship_complete = True
                    model.addConstr(
                        all_done[ship.name] == 1,
                        name=f"dominance_fix_complete_{ship.name}",
                    )
            if force_ship_complete:
                for task in ship_tasks:
                    completion = gp.quicksum(assign[task.task_id, crane] for crane in cranes)
                    model.addConstr(
                        completed_containers[task.task_id] == task.container_count,
                        name=f"dominance_fix_completed_{ship.name}_{task.hold_index}",
                    )
                    model.addConstr(
                        completion == 1,
                        name=f"dominance_fix_assigned_{ship.name}_{task.hold_index}",
                    )
            latest_departure = departure_ub[ship.name]
            latest_to_complete_m = latest_departure - complete_departure_lb
            model.addConstr(
                departure[ship.name]
                >= latest_departure - latest_to_complete_m * all_done[ship.name],
                name=f"depart_latest_or_complete_lb_{ship.name}",
            )
            model.addConstr(
                departure[ship.name]
                >= gp.quicksum(
                    complete_departure_lb_by_crane_count[crane_count]
                    * ship_crane_count_choice[ship.name, crane_count]
                    for crane_count in range(1, max_ship_crane_count + 1)
                ),
                name=f"departure_after_complete_crane_count_lb_{ship.name}",
            )
            for crane_subset, subset_departure_lb in complete_departure_lb_by_crane_subset.items():
                mismatch = gp.quicksum(
                    1 - ship_crane_used[ship.name, crane]
                    for crane in crane_subset
                ) + gp.quicksum(
                    ship_crane_used[ship.name, crane]
                    for crane in cranes
                    if crane not in crane_subset
                )
                subset_m = max(0.0, subset_departure_lb - departure_lb[ship.name])
                model.addConstr(
                    departure[ship.name]
                    >= subset_departure_lb
                    - subset_m * mismatch
                    - subset_m * (1 - all_done[ship.name]),
                    name=(
                        f"departure_after_complete_crane_subset_lb_"
                        f"{ship.name}_{'_'.join(map(str, crane_subset))}"
                    ),
                )
        else:
            # A ship with no positive-work holds is complete by definition.
            model.addConstr(
                all_done[ship.name] == 1,
                name=f"zero_work_ship_complete_{ship.name}",
            )
        for task in tasks:
            if task.ship_name != ship.name:
                continue
            completion = gp.quicksum(assign[task.task_id, crane] for crane in cranes)
            departure_finish_m = max(0.0, task_finish_ub[task.task_id] - departure_lb[ship.name])
            model.addConstr(
                departure[ship.name]
                >= finish[task.task_id] - departure_finish_m * (1 - completion),
                name=f"departure_after_{ship.name}_{task.hold_index}",
            )

    weighted_departure_time = gp.quicksum(
        crane_model.objective_time_coefficient * departure[ship_name]
        for ship_name in crane_model.ship_set
    )
    unfinished_container_penalty = gp.quicksum(
        crane_model.objective_penalty_coefficient
        * (task.container_count - completed_containers[task.task_id])
        for task in tasks
    )
    objective = weighted_departure_time + unfinished_container_penalty
    model.setObjective(objective, GRB.MINIMIZE)

    if warm_start and enforce_ordered_crane_zones:
        _apply_ordered_sweep_warm_start(
            model,
            crane_model,
            tasks,
            cranes,
            initial_positions,
            start,
            finish,
            assign,
            completed_containers,
            duration,
            before,
            departure,
            all_done,
            collapse_order_vars=collapse_order_vars,
        )

    if output_lp_path is not None:
        output_lp_path.parent.mkdir(parents=True, exist_ok=True)
        model.write(str(output_lp_path))

    variables = {
        "tasks": tasks,
        "ships": ships,
        "cranes": cranes,
        "start": start,
        "finish": finish,
        "assign": assign,
        "ship_crane_used": ship_crane_used,
        "ship_crane_count_choice": ship_crane_count_choice,
        "completed_containers": completed_containers,
        "duration": duration,
        "before": before,
        "departure": departure,
        "all_done": all_done,
        "big_m": big_m,
        "enforce_ordered_crane_zones": enforce_ordered_crane_zones,
    }
    return model, variables


def solve_continuous_event_model(
    crane_model: CraneAllocationModel,
    *,
    enforce_ordered_crane_zones: bool = True,
    time_limit_seconds: float | None = None,
    mip_gap: float | None = None,
    stagnation_time_seconds: float | None = 1800.0,
    stagnation_gap_tolerance: float = 1e-4,
    stagnation_objective_tolerance: float = 1e-6,
    output_flag: int | None = None,
    focus: int | None = 2,
    presolve: int | None = 2,
    cuts: int | None = -1,
    heuristics: float | None = 0.05,
    threads: int | None = None,
    symmetry: int | None = 2,
    numeric_focus: int | None = 1,
    improve_start_gap: float | None = None,
    no_rel_heur_time: float | None = None,
    rins: int | None = None,
    collapse_order_vars: bool = True,
    link_order_to_start_times: bool = False,
    use_branch_priorities: bool = True,
    use_objective_dominance_fixing: bool = True,
    warm_start: bool = True,
    output_lp_path: Path | None = None,
    log_path: Path | None = None,
) -> ScheduleResult:
    gp_model, variables = build_continuous_event_gurobi_model(
        crane_model,
        enforce_ordered_crane_zones=enforce_ordered_crane_zones,
        time_limit_seconds=time_limit_seconds,
        mip_gap=mip_gap,
        output_flag=output_flag,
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
        use_objective_dominance_fixing=use_objective_dominance_fixing,
        warm_start=warm_start,
        output_lp_path=output_lp_path,
        log_path=log_path,
    )
    termination_reason: str | None = None

    def _optimize_weighted_with_optional_stagnation() -> None:
        nonlocal termination_reason
        if stagnation_time_seconds is not None and stagnation_time_seconds > 0:
            _, GRB = _import_gurobi()
            is_minimize = gp_model.ModelSense == 1
            progress = {
                "last_time": time.monotonic(),
                "best_obj": None,
                "best_bound": None,
                "best_gap": None,
            }

            def _stagnation_callback(model: Any, where: int) -> None:
                nonlocal termination_reason
                if where != GRB.Callback.MIP:
                    return

                now = time.monotonic()
                sol_count = int(model.cbGet(GRB.Callback.MIP_SOLCNT))
                if sol_count <= 0:
                    progress["last_time"] = now
                    return

                incumbent = float(model.cbGet(GRB.Callback.MIP_OBJBST))
                bound = float(model.cbGet(GRB.Callback.MIP_OBJBND))
                gap: float | None = None
                if abs(incumbent) > 1e-12 and incumbent not in (inf, -inf) and bound not in (inf, -inf):
                    gap = abs(bound - incumbent) / abs(incumbent)

                improved = False
                best_obj = progress["best_obj"]
                if best_obj is None or (
                    incumbent < best_obj - stagnation_objective_tolerance
                    if is_minimize
                    else incumbent > best_obj + stagnation_objective_tolerance
                ):
                    progress["best_obj"] = incumbent
                    improved = True

                best_bound = progress["best_bound"]
                if best_bound is None or (
                    bound > best_bound + stagnation_objective_tolerance
                    if is_minimize
                    else bound < best_bound - stagnation_objective_tolerance
                ):
                    progress["best_bound"] = bound
                    improved = True

                best_gap = progress["best_gap"]
                if gap is not None and (
                    best_gap is None or gap < best_gap - stagnation_gap_tolerance
                ):
                    progress["best_gap"] = gap
                    improved = True

                if improved:
                    progress["last_time"] = now
                    return

                if now - progress["last_time"] >= stagnation_time_seconds:
                    termination_reason = (
                        "stagnation: no incumbent/bound/gap improvement for "
                        f"{stagnation_time_seconds:.0f}s"
                    )
                    model.terminate()

            gp_model.optimize(_stagnation_callback)
        else:
            gp_model.optimize()

    _optimize_weighted_with_optional_stagnation()

    status = _gurobi_status_name(gp_model)
    has_solution = gp_model.SolCount > 0
    if not has_solution:
        return ScheduleResult(
            status=status,
            objective_value=None,
            objective_bound=_safe_attr(gp_model, "ObjBound"),
            mip_gap=None,
            runtime_seconds=_safe_attr(gp_model, "Runtime"),
            node_count=_safe_attr(gp_model, "NodeCount"),
            departure_times={},
            tasks=(),
            unscheduled_tasks=(),
            lp_path=output_lp_path,
            termination_reason=termination_reason,
        )

    start = variables["start"]
    finish = variables["finish"]
    assign = variables["assign"]
    completed_containers = variables["completed_containers"]
    duration = variables["duration"]
    departure = variables["departure"]
    tasks: tuple[EventTask, ...] = variables["tasks"]
    cranes: tuple[int, ...] = variables["cranes"]

    scheduled: list[ScheduledEventTask] = []
    unscheduled: list[EventTask] = []
    for task in tasks:
        done = max(0.0, min(task.container_count, completed_containers[task.task_id].X))
        remaining = max(0.0, task.container_count - done)
        if remaining <= 1e-6:
            done = task.container_count
            remaining = 0.0
        elif done <= 1e-6:
            done = 0.0
            remaining = task.container_count
        completion = sum(assign[task.task_id, crane].X for crane in cranes)
        if done <= 1e-7:
            if remaining > 1e-7:
                unscheduled.append(task)
            continue
        if remaining > 1e-7:
            unscheduled.append(
                EventTask(
                    task_id=task.task_id,
                    hold=task.hold,
                    ship_name=task.ship_name,
                    hold_index=task.hold_index,
                    position=task.position,
                    processing_time=task.processing_time * remaining / task.container_count,
                    container_count=remaining,
                )
            )
        if completion < 0.5:
            unscheduled.append(task)
            continue
        assigned_crane = max(cranes, key=lambda crane: assign[task.task_id, crane].X)
        scheduled.append(
            ScheduledEventTask(
                task=task,
                crane=assigned_crane,
                start=start[task.task_id].X,
                finish=finish[task.task_id].X,
                completed_containers=done,
                work_duration=duration[task.task_id].X,
            )
        )

    departure_times = {
        ship_name: departure[ship_name].X
        for ship_name in variables["ships"]
    }
    weighted_objective_value = (
        crane_model.objective_time_coefficient * sum(departure_times.values())
        + crane_model.objective_penalty_coefficient
        * sum(task.container_count for task in unscheduled)
    )
    objective_bound = _safe_attr(gp_model, "ObjBound")
    mip_gap = None
    if objective_bound is not None and abs(weighted_objective_value) > 1e-12:
        mip_gap = abs(weighted_objective_value - objective_bound) / abs(weighted_objective_value)
    elif objective_bound is not None:
        mip_gap = 0.0 if abs(objective_bound) <= 1e-12 else None
    return ScheduleResult(
        status=status,
        objective_value=weighted_objective_value,
        objective_bound=objective_bound,
        mip_gap=mip_gap,
        runtime_seconds=_safe_attr(gp_model, "Runtime"),
        node_count=_safe_attr(gp_model, "NodeCount"),
        departure_times=departure_times,
        tasks=tuple(sorted(scheduled, key=lambda item: (item.crane, item.start))),
        unscheduled_tasks=tuple(sorted(unscheduled, key=lambda task: (task.ship_name, task.hold_index))),
        lp_path=output_lp_path,
        termination_reason=termination_reason,
    )


def _safe_attr(model: Any, name: str) -> float | None:
    try:
        return float(getattr(model, name))
    except Exception:
        return None


def _gurobi_status_name(model: Any) -> str:
    status_by_code = {
        1: "LOADED",
        2: "OPTIMAL",
        3: "INFEASIBLE",
        4: "INF_OR_UNBD",
        5: "UNBOUNDED",
        6: "CUTOFF",
        7: "ITERATION_LIMIT",
        8: "NODE_LIMIT",
        9: "TIME_LIMIT",
        10: "SOLUTION_LIMIT",
        11: "INTERRUPTED",
        12: "NUMERIC",
        13: "SUBOPTIMAL",
        14: "INPROGRESS",
        15: "USER_OBJ_LIMIT",
    }
    return status_by_code.get(model.Status, f"STATUS_{model.Status}")


def validate_event_solution(
    crane_model: CraneAllocationModel,
    result: ScheduleResult,
    *,
    tolerance: float = 1e-6,
) -> tuple[str, ...]:
    # Compatibility import path.  The production implementation lives in the
    # validation package so exact and heuristic solvers use one definition.
    from ..validation.validator import validate_event_solution as canonical_validate

    return canonical_validate(crane_model, result, tolerance=tolerance)


def plot_event_solution(
    result: ScheduleResult,
    output_path: Path,
) -> None:
    if not result.tasks:
        raise ValueError("Cannot plot an empty solution.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cranes = sorted({task.crane for task in result.tasks})
    palette = ["#2E86AB", "#4CAF50", "#F39C12", "#8E44AD", "#6C757D"]
    if len(cranes) <= len(palette):
        colors = {crane: color for crane, color in zip(cranes, palette)}
    else:
        cmap = colormaps["tab10"].resampled(len(cranes))
        colors = {crane: cmap(index) for index, crane in enumerate(cranes)}

    fig, ax = plt.subplots(figsize=(14, 5), constrained_layout=True)
    for scheduled in result.tasks:
        ax.barh(
            scheduled.crane,
            scheduled.finish - scheduled.start,
            left=scheduled.start,
            height=0.6,
            color=colors[scheduled.crane],
            edgecolor="white",
            linewidth=0.8,
        )
        ax.text(
            scheduled.start + (scheduled.finish - scheduled.start) / 2,
            scheduled.crane,
            f"{scheduled.task.ship_name}-{scheduled.task.hold_index}",
            ha="center",
            va="center",
            fontsize=7,
            color="white",
            weight="bold",
        )

    ax.set_title(f"Gurobi Continuous-Time Event MILP Schedule ({result.status})")
    ax.set_xlabel("Time")
    ax.set_ylabel("Crane")
    ax.set_yticks(cranes)
    ax.grid(axis="x", alpha=0.25)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def build_demo_model() -> CraneAllocationModel:
    """Small demo instance for checking the Gurobi model wiring."""

    moves = (60, 2, 45, 35, 1, 52, 40, 3)
    productivity = 30.0
    hold_work = tuple(move / productivity for move in moves)
    hold_positions = {("Demo", index): float(index) for index in range(1, len(moves) + 1)}
    return CraneAllocationModel.from_ships(
        ships=(Ship("Demo", hold_work, cost=1.0, arrival_time=0.0, max_berth_time=8.0),),
        cranes=2,
        horizon=10.0,
        hold_positions=hold_positions,
        quay_length=12.0,
        initial_crane_positions={1: 1.0, 2: 6.0},
        safe_distance=1.0,
        crane_travel_speed=12.0,
        big_m=100.0,
    )


def main() -> int:
    model = build_demo_model()
    lp_path = Path("outputs/continuous_event_gurobi_model.lp")
    plot_path = Path("outputs/continuous_event_gurobi_schedule.png")
    try:
        result = solve_continuous_event_model(
            model,
            output_lp_path=lp_path,
        )
    except RuntimeError as exc:
        print(exc)
        print("The file was created successfully, but this environment cannot run Gurobi.")
        return 2

    print(f"Status: {result.status}")
    print(f"Objective: {result.objective_value}")
    print(f"Bound: {result.objective_bound}")
    print(f"MIP gap: {result.mip_gap}")
    print(f"LP file: {lp_path.resolve()}")
    for ship_name, departure in result.departure_times.items():
        print(f"Departure {ship_name}: {departure:.4f}")
    for message in validate_event_solution(model, result):
        print(message)
    if result.tasks:
        plot_event_solution(result, plot_path)
        print(f"Plot: {plot_path.resolve()}")
    return 0 if result.status == "OPTIMAL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
