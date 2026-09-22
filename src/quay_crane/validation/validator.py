"""Canonical production validator for the declared event-schedule model."""

from __future__ import annotations

import math

from ..model.problem import CraneAllocationModel
from ..model.solution import ScheduleResult
from ..model.tasks import initial_positions, positive_tasks, ship_by_name


def validate_event_solution(
    crane_model: CraneAllocationModel,
    result: ScheduleResult,
    *,
    tolerance: float = 1e-6,
    enforce_ordered_zones: bool = True,
) -> tuple[str, ...]:
    """Validate assignment, workload, time, travel, zones, departure, and cost."""

    messages: list[str] = []
    originals = {task.hold: task for task in positive_tasks(crane_model)}
    ships = ship_by_name(crane_model)
    positions = initial_positions(crane_model)

    if result.objective_value is not None and not math.isfinite(result.objective_value):
        return ("FAIL: nonfinite objective.",)
    if any(not math.isfinite(t.container_count) or t.container_count < 0 for t in result.unscheduled_tasks):
        return ("FAIL: invalid residual quantity.",)

    if result.objective_value is None:
        return (f"FAIL: no objective-bearing solution is available (status={result.status}).",)
    if not result.tasks and not result.unscheduled_tasks and originals:
        return (f"FAIL: no task records are available (status={result.status}).",)

    scheduled_by_hold: dict[tuple[str, int], list] = {}
    residual_by_hold: dict[tuple[str, int], list] = {}
    for item in result.tasks:
        scheduled_by_hold.setdefault(item.task.hold, []).append(item)
    for task in result.unscheduled_tasks:
        residual_by_hold.setdefault(task.hold, []).append(task)

    unknown = (set(scheduled_by_hold) | set(residual_by_hold)) - set(originals)
    duplicates = [hold for hold, items in scheduled_by_hold.items() if len(items) != 1]
    residual_duplicates = [hold for hold, items in residual_by_hold.items() if len(items) != 1]
    if unknown or duplicates or residual_duplicates:
        messages.append(
            f"FAIL: assignment records are inconsistent; unknown={sorted(unknown)}, "
            f"scheduled_duplicates={sorted(duplicates)}, residual_duplicates={sorted(residual_duplicates)}."
        )

    workload_ok = True
    for hold, task in originals.items():
        completed = sum(item.completed_containers for item in scheduled_by_hold.get(hold, ()))
        residual = sum(item.container_count for item in residual_by_hold.get(hold, ()))
        if (
            completed < -tolerance
            or residual < -tolerance
            or abs(completed + residual - task.container_count) > tolerance
        ):
            workload_ok = False
            messages.append(
                f"FAIL: workload conservation for {hold}: completed={completed:.9g}, "
                f"residual={residual:.9g}, original={task.container_count:.9g}."
            )
    if workload_ok:
        messages.append("PASS: assignments and completed/residual workload are conserved.")

    timing_ok = True
    for item in result.tasks:
        task = originals.get(item.task.hold)
        if task is None:
            continue
        ship = ships[task.ship_name]
        if item.task != task:
            messages.append(f"FAIL: schedule task metadata differs from model for {task.hold}.")
        rate = crane_model.crane_productivity.get(item.crane)
        values = (item.start, item.finish, item.completed_containers, item.work_duration)
        if item.crane not in crane_model.crane_set or rate is None:
            messages.append(f"FAIL: invalid crane assignment for {task.hold}: QC{item.crane}.")
            timing_ok = False
            continue
        if not all(math.isfinite(value) for value in values):
            messages.append(f"FAIL: nonfinite schedule value for {task.hold}.")
            timing_ok = False
            continue
        expected_duration = item.completed_containers / rate
        if (
            item.completed_containers <= 0.0
            or item.completed_containers > task.container_count + tolerance
            or item.start + tolerance < ship.arrival_time
            or item.finish + tolerance < item.start
            or abs((item.finish - item.start) - item.work_duration) > tolerance
            or abs(item.work_duration - expected_duration) > tolerance
        ):
            messages.append(
                f"FAIL: processing/start/finish inconsistency for {task.hold} on QC{item.crane}."
            )
            timing_ok = False
    if timing_ok:
        messages.append("PASS: processing duration equals completed workload divided by assigned-crane rate.")

    travel_ok = True
    for crane in crane_model.crane_set:
        crane_tasks = sorted((item for item in result.tasks if item.crane == crane), key=lambda item: item.start)
        if crane_tasks:
            first = crane_tasks[0]
            reach = abs(first.task.position - positions[crane]) / crane_model.crane_travel_speed
            if first.start + tolerance < reach:
                messages.append(f"FAIL: QC{crane} violates initial travel to {first.task.hold}.")
                travel_ok = False
        for left, right in zip(crane_tasks, crane_tasks[1:]):
            travel = abs(left.task.position - right.task.position) / crane_model.crane_travel_speed
            if right.start + tolerance < left.finish + travel:
                messages.append(
                    f"FAIL: QC{crane} travel/nonoverlap violation from {left.task.hold} to {right.task.hold}."
                )
                travel_ok = False
    if travel_ok:
        messages.append("PASS: initial and same-crane travel/nonoverlap constraints are satisfied.")

    ordered_ok = True
    for left in result.tasks:
        for right in result.tasks:
            if enforce_ordered_zones and left.crane < right.crane and left.task.position + crane_model.safe_distance > right.task.position + tolerance:
                messages.append(
                    f"FAIL: ordered-zone safety violation between {left.task.hold} on QC{left.crane} "
                    f"and {right.task.hold} on QC{right.crane}."
                )
                ordered_ok = False
                break
        if not ordered_ok:
            break
    if ordered_ok:
        messages.append("PASS: ordered-zone monotonicity and static safe distance are satisfied." if enforce_ordered_zones else "PASS: zone constraints intentionally omitted for mathematical relaxation (not dispatchable).")

    departure_ok = set(result.departure_times) == set(ships)
    if not departure_ok:
        messages.append("FAIL: departure_times must define every and only modeled vessel.")
    for ship_name, ship in ships.items():
        if ship_name not in result.departure_times:
            continue
        departure = result.departure_times[ship_name]
        latest = ship.latest_departure_time
        assert latest is not None
        ship_tasks = [item for item in result.tasks if item.task.ship_name == ship_name]
        unfinished = sum(
            task.container_count for task in result.unscheduled_tasks if task.ship_name == ship_name
        )
        if (
            not math.isfinite(departure)
            or departure + tolerance < ship.arrival_time + ship.minimum_berth_time
            or departure > latest + tolerance
            or any(departure + tolerance < item.finish for item in ship_tasks)
            or (unfinished > tolerance and abs(departure - latest) > tolerance)
        ):
            messages.append(f"FAIL: hard-departure logic is inconsistent for {ship_name}.")
            departure_ok = False
    if departure_ok:
        messages.append("PASS: hard departures and incomplete-vessel latest departure are satisfied.")

    expected_objective = (
        crane_model.objective_time_coefficient * sum(result.departure_times.values())
        + crane_model.objective_penalty_coefficient
        * sum(task.container_count for task in result.unscheduled_tasks)
    )
    if abs(expected_objective - result.objective_value) <= max(tolerance, 1e-5):
        messages.append("PASS: objective equals departure cost plus unfinished-work penalty.")
    else:
        messages.append(
            f"FAIL: objective mismatch; expected {expected_objective:.9g}, got {result.objective_value:.9g}."
        )
    return tuple(messages)


__all__ = ["validate_event_solution"]
