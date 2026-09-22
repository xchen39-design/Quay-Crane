"""Deterministic Beam Search for feasible quay-crane schedules."""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from itertools import product
from typing import Iterable

from .exact import build_warm_start_schedule_candidates
from ..model.problem import CraneAllocationModel
from ..model.solution import EventTask, ScheduleResult, ScheduledEventTask
from ..model.tasks import initial_positions as get_initial_positions
from ..model.tasks import positive_tasks, processing_time_on_crane, ship_by_name


@dataclass(frozen=True)
class BeamSearchParameters:
    beam_width: int = 80
    keep_per_level: int | None = None
    candidate_cranes_per_task: int | None = None
    allow_skip: bool = True
    objective_lookahead_weight: float = 1.0
    ordered_zone_seed_limit: int = 12


@dataclass(frozen=True)
class _BeamState:
    crane_times: tuple[float, ...]
    crane_positions: tuple[float, ...]
    last_crane_index: int
    last_scheduled_position: float | None = None
    scheduled: tuple[ScheduledEventTask, ...] = field(default_factory=tuple)
    unfinished: tuple[EventTask, ...] = field(default_factory=tuple)
    completed_by_task: tuple[tuple[int, float], ...] = field(default_factory=tuple)
    score: float = 0.0


def solve_beam_search(
    crane_model: CraneAllocationModel,
    *,
    parameters: BeamSearchParameters | None = None,
) -> ScheduleResult:
    """Construct a feasible ordered-zone schedule with beam search.

    This is a heuristic comparison solver. It preserves the key physical rules
    checked by validate_event_solution by scanning holds from left to right and
    assigning only nondecreasing crane indices.
    """

    params = parameters or BeamSearchParameters()
    start_clock = time.perf_counter()
    tasks = tuple(sorted(positive_tasks(crane_model), key=lambda task: (task.position, task.task_id)))
    ships = ship_by_name(crane_model)
    cranes = tuple(crane_model.crane_set)
    initial_positions_by_crane = get_initial_positions(crane_model)
    initial_positions = tuple(initial_positions_by_crane[crane] for crane in cranes)

    initial_state = _BeamState(
        crane_times=tuple(0.0 for _ in cranes),
        crane_positions=initial_positions,
        last_crane_index=0,
    )
    beam: list[_BeamState] = [initial_state]

    for task in tasks:
        expanded: list[_BeamState] = []
        for state in beam:
            expanded.extend(_expand_state(crane_model, ships, cranes, state, task, params))
        expanded.sort(key=lambda state: state.score)
        limit = params.keep_per_level or params.beam_width
        beam = _dedupe_states(expanded, limit)
        if not beam:
            beam = [initial_state]

    best_result: ScheduleResult | None = None
    best_objective = float("inf")
    for state in beam:
        result = _state_to_result(crane_model, state, time.perf_counter() - start_clock)
        result = _improve_by_tail_fill(crane_model, result, start_clock)
        if result.objective_value is not None and result.objective_value < best_objective:
            best_result = result
            best_objective = result.objective_value

    for result in _ordered_zone_seed_results(
        crane_model,
        tasks,
        cranes,
        initial_positions_by_crane,
        params,
        start_clock,
    ):
        result = _improve_by_tail_fill(crane_model, result, start_clock)
        if result.objective_value is not None and result.objective_value < best_objective:
            best_result = result
            best_objective = result.objective_value

    if best_result is None:
        return ScheduleResult(
            status="BEAM_NO_SOLUTION",
            objective_value=None,
            objective_bound=None,
            mip_gap=None,
            runtime_seconds=time.perf_counter() - start_clock,
            node_count=0.0,
            departure_times={},
            tasks=(),
            unscheduled_tasks=tasks,
            termination_reason="beam search found no candidate",
        )
    return replace(best_result, runtime_seconds=time.perf_counter() - start_clock)


def tune_beam_search(
    crane_model: CraneAllocationModel,
    parameter_grid: Iterable[BeamSearchParameters],
) -> tuple[BeamSearchParameters, ScheduleResult]:
    best_params: BeamSearchParameters | None = None
    best_result: ScheduleResult | None = None
    best_objective = float("inf")
    for params in parameter_grid:
        result = solve_beam_search(crane_model, parameters=params)
        objective = result.objective_value
        if objective is not None and objective < best_objective:
            best_params = params
            best_result = result
            best_objective = objective
    if best_params is None or best_result is None:
        raise RuntimeError("beam search parameter tuning found no feasible candidate")
    return best_params, best_result


def default_parameter_grid() -> tuple[BeamSearchParameters, ...]:
    return tuple(
        BeamSearchParameters(
            beam_width=beam_width,
            keep_per_level=beam_width,
            candidate_cranes_per_task=candidate_count,
            allow_skip=True,
            objective_lookahead_weight=lookahead,
            ordered_zone_seed_limit=seed_limit,
        )
        for beam_width in (20, 60, 120)
        for candidate_count in (None, 3)
        for lookahead in (0.25, 1.0)
        for seed_limit in (6, 18)
    )


def _expand_state(
    crane_model: CraneAllocationModel,
    ships: dict[str, object],
    cranes: tuple[int, ...],
    state: _BeamState,
    task: EventTask,
    params: BeamSearchParameters,
) -> list[_BeamState]:
    choices: list[_BeamState] = []
    crane_indices = range(state.last_crane_index, len(cranes))
    ranked: list[tuple[float, int]] = []
    ship = ships[task.ship_name]
    latest = ship.latest_departure_time
    assert latest is not None

    for crane_index in crane_indices:
        if not _safe_to_assign_to_crane_index(crane_model, state, task, crane_index):
            continue
        travel = abs(task.position - state.crane_positions[crane_index]) / crane_model.crane_travel_speed
        earliest_start = max(state.crane_times[crane_index] + travel, ship.arrival_time)
        available = max(0.0, latest - earliest_start)
        if available <= 1e-9:
            continue
        crane = cranes[crane_index]
        full_duration = processing_time_on_crane(crane_model, task, crane)
        work_duration = min(full_duration, available)
        completed = min(task.container_count, work_duration * crane_model.crane_productivity[crane])
        finish = earliest_start + work_duration
        unfinished = task.container_count - completed
        local_cost = (
            crane_model.objective_time_coefficient * finish
            + crane_model.objective_penalty_coefficient * unfinished * params.objective_lookahead_weight
        )
        ranked.append((local_cost, crane_index))

    ranked.sort(key=lambda item: item[0])
    if params.candidate_cranes_per_task is not None:
        ranked = ranked[: params.candidate_cranes_per_task]

    for _, crane_index in ranked:
        choices.append(_schedule_task(crane_model, ships, cranes, state, task, crane_index, params))

    if params.allow_skip:
        choices.append(_skip_task(crane_model, state, task, params))
    return choices


def _schedule_task(
    crane_model: CraneAllocationModel,
    ships: dict[str, object],
    cranes: tuple[int, ...],
    state: _BeamState,
    task: EventTask,
    crane_index: int,
    params: BeamSearchParameters,
) -> _BeamState:
    ship = ships[task.ship_name]
    latest = ship.latest_departure_time
    assert latest is not None
    travel = abs(task.position - state.crane_positions[crane_index]) / crane_model.crane_travel_speed
    start_time = max(state.crane_times[crane_index] + travel, ship.arrival_time)
    available = max(0.0, latest - start_time)
    crane = cranes[crane_index]
    full_duration = processing_time_on_crane(crane_model, task, crane)
    work_duration = min(full_duration, available)
    completed = min(task.container_count, work_duration * crane_model.crane_productivity[crane])
    finish_time = start_time + work_duration
    remaining = max(0.0, task.container_count - completed)

    scheduled_task = ScheduledEventTask(
        task=task,
            crane=crane,
        start=start_time,
        finish=finish_time,
        completed_containers=completed,
        work_duration=work_duration,
    )
    unfinished = state.unfinished
    if remaining > 1e-7:
        unfinished = (
            *unfinished,
            EventTask(
                task_id=task.task_id,
                hold=task.hold,
                ship_name=task.ship_name,
                hold_index=task.hold_index,
                position=task.position,
                processing_time=task.processing_time * remaining / task.container_count,
                container_count=remaining,
            ),
        )

    crane_times = list(state.crane_times)
    crane_positions = list(state.crane_positions)
    crane_times[crane_index] = finish_time
    crane_positions[crane_index] = task.position

    return _BeamState(
        crane_times=tuple(crane_times),
        crane_positions=tuple(crane_positions),
        last_crane_index=crane_index,
        last_scheduled_position=task.position,
        scheduled=(*state.scheduled, scheduled_task),
        unfinished=unfinished,
        completed_by_task=(*state.completed_by_task, (task.task_id, completed)),
        score=_partial_score(crane_model, state, task, finish_time, remaining, params),
    )


def _skip_task(
    crane_model: CraneAllocationModel,
    state: _BeamState,
    task: EventTask,
    params: BeamSearchParameters,
) -> _BeamState:
    return _BeamState(
        crane_times=state.crane_times,
        crane_positions=state.crane_positions,
        last_crane_index=state.last_crane_index,
        last_scheduled_position=state.last_scheduled_position,
        scheduled=state.scheduled,
        unfinished=(*state.unfinished, task),
        completed_by_task=state.completed_by_task,
        score=state.score + crane_model.objective_penalty_coefficient * task.container_count * params.objective_lookahead_weight,
    )


def _partial_score(
    crane_model: CraneAllocationModel,
    state: _BeamState,
    task: EventTask,
    finish_time: float,
    remaining: float,
    params: BeamSearchParameters,
) -> float:
    return (
        state.score
        + crane_model.objective_time_coefficient * finish_time
        + crane_model.objective_penalty_coefficient * remaining * params.objective_lookahead_weight
    )


def _safe_to_assign_to_crane_index(
    crane_model: CraneAllocationModel,
    state: _BeamState,
    task: EventTask,
    crane_index: int,
) -> bool:
    if crane_index <= state.last_crane_index:
        return True
    if state.last_scheduled_position is None:
        return True
    return state.last_scheduled_position + crane_model.safe_distance <= task.position + 1e-9


def _dedupe_states(states: list[_BeamState], limit: int) -> list[_BeamState]:
    kept: list[_BeamState] = []
    seen: set[tuple[tuple[int, ...], int, int]] = set()
    for state in states:
        key = (
            tuple(round(value * 1000) for value in state.crane_times),
            state.last_crane_index,
            None if state.last_scheduled_position is None else round(state.last_scheduled_position * 1000),
            len(state.unfinished),
        )
        if key in seen:
            continue
        seen.add(key)
        kept.append(state)
        if len(kept) >= limit:
            break
    return kept


def _state_to_result(
    crane_model: CraneAllocationModel,
    state: _BeamState,
    runtime_seconds: float,
) -> ScheduleResult:
    polished = _polish_zone_orientations(crane_model, state, runtime_seconds)
    if polished is not None:
        return polished

    return _raw_state_to_result(crane_model, state, runtime_seconds)


def _polish_zone_orientations(
    crane_model: CraneAllocationModel,
    state: _BeamState,
    runtime_seconds: float,
) -> ScheduleResult | None:
    if not state.scheduled:
        return None
    cranes = tuple(crane_model.crane_set)
    original_by_crane: dict[int, list[EventTask]] = {crane: [] for crane in cranes}
    for scheduled in state.scheduled:
        original_by_crane[scheduled.crane].append(scheduled.task)

    order_options: list[tuple[tuple[EventTask, ...], tuple[EventTask, ...]]] = []
    for crane in cranes:
        tasks = tuple(sorted(original_by_crane[crane], key=lambda task: (task.position, task.task_id)))
        order_options.append((tasks, tuple(reversed(tasks))))

    best: ScheduleResult | None = None
    best_objective = float("inf")
    # Scheduled tasks are simulated again at their ORIGINAL full quantity.
    # Their old partial residuals must not survive an orientation change.
    scheduled_ids = {item.task.task_id for item in state.scheduled}
    skipped = tuple(task for task in state.unfinished if task.task_id not in scheduled_ids)
    for orientation in product((0, 1), repeat=len(cranes)):
        ordered_by_crane = {
            crane: order_options[index][orientation[index]]
            for index, crane in enumerate(cranes)
        }
        candidate = _simulate_zone_orders(
            crane_model,
            ordered_by_crane,
            skipped=skipped,
            runtime_seconds=runtime_seconds,
        )
        if candidate.objective_value is not None and candidate.objective_value < best_objective:
            best = candidate
            best_objective = candidate.objective_value
    return best


def _simulate_zone_orders(
    crane_model: CraneAllocationModel,
    ordered_by_crane: dict[int, tuple[EventTask, ...]],
    *,
    skipped: tuple[EventTask, ...],
    runtime_seconds: float,
) -> ScheduleResult:
    ships = ship_by_name(crane_model)
    initial_positions = get_initial_positions(crane_model)
    scheduled: list[ScheduledEventTask] = []
    unfinished: list[EventTask] = list(skipped)

    for crane in crane_model.crane_set:
        current_time = 0.0
        current_position = initial_positions[crane]
        for task in ordered_by_crane.get(crane, ()):
            ship = ships[task.ship_name]
            latest = ship.latest_departure_time
            assert latest is not None
            travel = abs(task.position - current_position) / crane_model.crane_travel_speed
            start_time = max(current_time + travel, ship.arrival_time)
            available = max(0.0, latest - start_time)
            if available <= 1e-9:
                unfinished.append(task)
                current_time = start_time
                current_position = task.position
                continue
            full_duration = processing_time_on_crane(crane_model, task, crane)
            work_duration = min(full_duration, available)
            completed = min(task.container_count, work_duration * crane_model.crane_productivity[crane])
            finish_time = start_time + work_duration
            scheduled.append(
                ScheduledEventTask(
                    task=task,
                    crane=crane,
                    start=start_time,
                    finish=finish_time,
                    completed_containers=completed,
                    work_duration=work_duration,
                )
            )
            remaining = max(0.0, task.container_count - completed)
            if remaining > 1e-7:
                unfinished.append(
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
            current_time = finish_time
            current_position = task.position

    return _result_from_lists(crane_model, tuple(scheduled), tuple(unfinished), runtime_seconds)


def _ordered_zone_seed_results(
    crane_model: CraneAllocationModel,
    tasks: tuple[EventTask, ...],
    cranes: tuple[int, ...],
    initial_positions: dict[int, float],
    params: BeamSearchParameters,
    start_clock: float,
) -> tuple[ScheduleResult, ...]:
    if params.ordered_zone_seed_limit <= 0 or not tasks:
        return ()

    schedules = build_warm_start_schedule_candidates(
        crane_model,
        tasks,
        cranes,
        initial_positions,
        limit=params.ordered_zone_seed_limit,
    )
    candidates = []
    task_by_id = {task.task_id: task for task in tasks}
    for task_start, _, assigned_crane in schedules:
        ordered_by_crane = {
            crane: tuple(
                task_by_id[task_id]
                for task_id, assigned in sorted(
                    assigned_crane.items(), key=lambda item: task_start[item[0]]
                )
                if assigned == crane
            )
            for crane in cranes
        }
        candidates.append(
            _simulate_zone_orders(
                crane_model,
                ordered_by_crane,
                skipped=(),
                runtime_seconds=time.perf_counter() - start_clock,
            )
        )
    return tuple(candidate for candidate in candidates if _respects_ordered_safety(crane_model, candidate))


def _schedule_maps_to_result(
    crane_model: CraneAllocationModel,
    tasks: tuple[EventTask, ...],
    task_start: dict[int, float],
    assigned_crane: dict[int, int],
    runtime_seconds: float,
) -> ScheduleResult:
    ships = ship_by_name(crane_model)
    scheduled: list[ScheduledEventTask] = []
    unfinished: list[EventTask] = []

    for task in tasks:
        ship = ships[task.ship_name]
        latest = ship.latest_departure_time
        assert latest is not None
        if task.task_id not in task_start or task.task_id not in assigned_crane:
            unfinished.append(task)
            continue

        start_time = max(task_start[task.task_id], ship.arrival_time)
        available = max(0.0, latest - start_time)
        if available <= 1e-9:
            unfinished.append(task)
            continue

        crane = assigned_crane[task.task_id]
        full_duration = processing_time_on_crane(crane_model, task, crane)
        work_duration = min(full_duration, available)
        completed = min(task.container_count, work_duration * crane_model.crane_productivity[crane])
        finish_time = start_time + work_duration
        scheduled.append(
            ScheduledEventTask(
                task=task,
                crane=crane,
                start=start_time,
                finish=finish_time,
                completed_containers=completed,
                work_duration=work_duration,
            )
        )

        remaining = max(0.0, task.container_count - completed)
        if remaining > 1e-7:
            unfinished.append(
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

    return _result_from_lists(crane_model, tuple(scheduled), tuple(unfinished), runtime_seconds)


def _respects_ordered_safety(
    crane_model: CraneAllocationModel,
    result: ScheduleResult,
) -> bool:
    for left in result.tasks:
        for right in result.tasks:
            if left.crane >= right.crane:
                continue
            if left.task.position + crane_model.safe_distance > right.task.position + 1e-7:
                return False
    return True


def _improve_by_tail_fill(
    crane_model: CraneAllocationModel,
    result: ScheduleResult,
    start_clock: float,
) -> ScheduleResult:
    best = result
    improved = True
    while improved:
        improved = False
        candidate = _best_single_tail_fill(crane_model, best, time.perf_counter() - start_clock)
        if (
            candidate is not None
            and candidate.objective_value is not None
            and best.objective_value is not None
            and candidate.objective_value + 1e-7 < best.objective_value
        ):
            best = candidate
            improved = True
    return best


def _best_single_tail_fill(
    crane_model: CraneAllocationModel,
    result: ScheduleResult,
    runtime_seconds: float,
) -> ScheduleResult | None:
    ships = ship_by_name(crane_model)
    initial_positions = get_initial_positions(crane_model)
    scheduled_task_ids = {item.task.task_id for item in result.tasks}
    best: ScheduleResult | None = None
    best_objective = result.objective_value if result.objective_value is not None else float("inf")

    for unfinished_index, task in enumerate(result.unscheduled_tasks):
        if task.task_id in scheduled_task_ids:
            continue
        ship = ships[task.ship_name]
        latest = ship.latest_departure_time
        assert latest is not None
        for crane in crane_model.crane_set:
            if not _task_can_be_assigned_to_crane_safely(crane_model, result, task, crane):
                continue
            crane_tasks = sorted(
                (item for item in result.tasks if item.crane == crane),
                key=lambda item: item.finish,
            )
            if crane_tasks:
                previous = crane_tasks[-1]
                current_time = previous.finish
                current_position = previous.task.position
            else:
                current_time = 0.0
                current_position = initial_positions[crane]
            travel = abs(task.position - current_position) / crane_model.crane_travel_speed
            start_time = max(current_time + travel, ship.arrival_time)
            available = max(0.0, latest - start_time)
            if available <= 1e-9:
                continue
            full_duration = processing_time_on_crane(crane_model, task, crane)
            work_duration = min(full_duration, available)
            completed = min(task.container_count, work_duration * crane_model.crane_productivity[crane])
            if completed <= 1e-7:
                continue
            finish_time = start_time + work_duration
            scheduled = (
                *result.tasks,
                ScheduledEventTask(
                    task=task,
                    crane=crane,
                    start=start_time,
                    finish=finish_time,
                    completed_containers=completed,
                    work_duration=work_duration,
                ),
            )
            unfinished = list(result.unscheduled_tasks)
            unfinished.pop(unfinished_index)
            remaining = max(0.0, task.container_count - completed)
            if remaining > 1e-7:
                unfinished.append(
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
            candidate = _result_from_lists(crane_model, scheduled, tuple(unfinished), runtime_seconds)
            if not _respects_ordered_safety(crane_model, candidate):
                continue
            if candidate.objective_value is not None and candidate.objective_value < best_objective:
                best = candidate
                best_objective = candidate.objective_value
    return best


def _task_can_be_assigned_to_crane_safely(
    crane_model: CraneAllocationModel,
    result: ScheduleResult,
    task: EventTask,
    crane: int,
) -> bool:
    for scheduled in result.tasks:
        if scheduled.crane < crane:
            if scheduled.task.position + crane_model.safe_distance > task.position + 1e-7:
                return False
        elif scheduled.crane > crane:
            if task.position + crane_model.safe_distance > scheduled.task.position + 1e-7:
                return False
    return True


def _raw_state_to_result(
    crane_model: CraneAllocationModel,
    state: _BeamState,
    runtime_seconds: float,
) -> ScheduleResult:
    return _result_from_lists(crane_model, state.scheduled, state.unfinished, runtime_seconds)


def _result_from_lists(
    crane_model: CraneAllocationModel,
    scheduled: tuple[ScheduledEventTask, ...],
    unfinished: tuple[EventTask, ...],
    runtime_seconds: float,
) -> ScheduleResult:
    ships = ship_by_name(crane_model)
    departure_times: dict[str, float] = {}
    for ship in crane_model.ships:
        ship_scheduled = [item for item in scheduled if item.task.ship_name == ship.name]
        ship_unfinished = [task for task in unfinished if task.ship_name == ship.name]
        latest = ship.latest_departure_time
        assert latest is not None
        if ship_unfinished:
            departure_times[ship.name] = latest
        else:
            finish = max((item.finish for item in ship_scheduled), default=ship.arrival_time + ship.minimum_berth_time)
            departure_times[ship.name] = min(latest, max(ship.arrival_time + ship.minimum_berth_time, finish))

    objective = (
        crane_model.objective_time_coefficient * sum(departure_times.values())
        + crane_model.objective_penalty_coefficient * sum(task.container_count for task in unfinished)
    )
    return ScheduleResult(
        status="BEAM_FEASIBLE",
        objective_value=objective,
        objective_bound=None,
        mip_gap=None,
        runtime_seconds=runtime_seconds,
        node_count=float(len(scheduled) + len(unfinished)),
        departure_times=departure_times,
        tasks=tuple(sorted(scheduled, key=lambda item: (item.crane, item.start))),
        unscheduled_tasks=tuple(sorted(unfinished, key=lambda task: (task.ship_name, task.hold_index))),
        termination_reason=None,
    )
