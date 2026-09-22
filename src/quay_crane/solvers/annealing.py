"""Simulated Annealing and Beam-initialized hybrid optimization."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from itertools import product
from typing import Iterable

from .beam import (
    _improve_by_tail_fill,
    _respects_ordered_safety,
    _simulate_zone_orders,
)
from ..model.problem import CraneAllocationModel
from ..model.solution import EventTask, ScheduleResult
from ..model.tasks import initial_positions as get_initial_positions
from ..model.tasks import positive_tasks


@dataclass(frozen=True)
class SimulatedAnnealingParameters:
    steps: int = 2_000
    restarts: int = 4
    initial_temperature: float = 1_000.0
    final_temperature: float = 1.0
    random_seed: int = 42
    boundary_move_probability: float = 0.75
    max_orientation_enumeration_cranes: int = 5
    initial_states: tuple[tuple[int, ...], ...] | None = None


def solve_simulated_annealing(
    crane_model: CraneAllocationModel,
    *,
    parameters: SimulatedAnnealingParameters | None = None,
) -> ScheduleResult:
    params = parameters or SimulatedAnnealingParameters()
    start_clock = time.perf_counter()
    rng = random.Random(params.random_seed)
    tasks = tuple(sorted(positive_tasks(crane_model), key=lambda task: (task.position, task.task_id)))
    cranes = tuple(crane_model.crane_set)
    if not tasks:
        return ScheduleResult(
            status="SA_NO_TASKS",
            objective_value=crane_model.objective_time_coefficient * sum(ship.arrival_time + ship.minimum_berth_time for ship in crane_model.ships),
            objective_bound=None,
            mip_gap=None,
            runtime_seconds=time.perf_counter() - start_clock,
            node_count=0.0,
            departure_times={ship.name: ship.arrival_time + ship.minimum_berth_time for ship in crane_model.ships},
            tasks=(),
            unscheduled_tasks=(),
            termination_reason=None,
        )

    best_state: tuple[int, ...] | None = None
    best_result: ScheduleResult | None = None
    best_energy = float("inf")

    if params.steps <= 0 or params.restarts <= 0:
        raise ValueError("SA steps and restarts must be positive")
    if params.initial_temperature <= 0 or params.final_temperature <= 0:
        raise ValueError("SA temperatures must be positive")
    seeds = _seed_states(crane_model, tasks, len(cranes), params, rng)
    for seed_state in seeds:
        current_state = seed_state
        current_energy, current_result = _evaluate_state(crane_model, tasks, cranes, current_state, params, start_clock)
        if current_result is not None and current_energy < best_energy:
            best_state = current_state
            best_result = current_result
            best_energy = current_energy

        for step in range(params.steps):
            temperature = _temperature(params, step)
            neighbor = _move_state(current_state, len(cranes), rng, params.boundary_move_probability)
            neighbor_energy, neighbor_result = _evaluate_state(crane_model, tasks, cranes, neighbor, params, start_clock)
            accept = neighbor_energy <= current_energy
            if not accept and math.isfinite(neighbor_energy) and math.isfinite(current_energy):
                accept = rng.random() < math.exp((current_energy - neighbor_energy) / max(temperature, 1e-9))
            if accept:
                current_state = neighbor
                current_energy = neighbor_energy
                current_result = neighbor_result
            if current_result is not None and current_energy < best_energy:
                best_state = current_state
                best_result = current_result
                best_energy = current_energy

    if best_result is None or best_state is None:
        return ScheduleResult(
            status="SA_NO_SOLUTION",
            objective_value=None,
            objective_bound=None,
            mip_gap=None,
            runtime_seconds=time.perf_counter() - start_clock,
            node_count=float(params.steps * params.restarts),
            departure_times={},
            tasks=(),
            unscheduled_tasks=tasks,
            termination_reason="simulated annealing found no feasible assignment",
        )

    return ScheduleResult(
        status="SA_FEASIBLE",
        objective_value=best_result.objective_value,
        objective_bound=None,
        mip_gap=None,
        runtime_seconds=time.perf_counter() - start_clock,
        node_count=float(params.steps * params.restarts),
        departure_times=best_result.departure_times,
        tasks=best_result.tasks,
        unscheduled_tasks=best_result.unscheduled_tasks,
        termination_reason=None,
    )


def default_sa_parameter_grid() -> tuple[SimulatedAnnealingParameters, ...]:
    return (
        SimulatedAnnealingParameters(steps=500, restarts=3, initial_temperature=500.0, final_temperature=1.0),
        SimulatedAnnealingParameters(steps=1_500, restarts=4, initial_temperature=1_000.0, final_temperature=0.5),
        SimulatedAnnealingParameters(steps=3_000, restarts=5, initial_temperature=2_000.0, final_temperature=0.1),
    )


def tune_simulated_annealing(
    crane_model: CraneAllocationModel,
    parameter_grid: Iterable[SimulatedAnnealingParameters],
) -> tuple[SimulatedAnnealingParameters, ScheduleResult]:
    best_params: SimulatedAnnealingParameters | None = None
    best_result: ScheduleResult | None = None
    best_objective = float("inf")
    for params in parameter_grid:
        result = solve_simulated_annealing(crane_model, parameters=params)
        if result.objective_value is not None and result.objective_value < best_objective:
            best_params = params
            best_result = result
            best_objective = result.objective_value
    if best_params is None or best_result is None:
        raise RuntimeError("simulated annealing parameter tuning found no feasible candidate")
    return best_params, best_result


def _initial_states(
    tasks: tuple[EventTask, ...],
    crane_count: int,
    restart_count: int,
    rng: random.Random,
) -> tuple[tuple[int, ...], ...]:
    task_count = len(tasks)
    states: list[tuple[int, ...]] = []
    states.append(tuple(min(crane_count - 1, index * crane_count // task_count) for index in range(task_count)))
    total_quantity = sum(task.container_count for task in tasks)
    cumulative = 0.0
    quantity_state: list[int] = []
    for task in tasks:
        midpoint = cumulative + task.container_count / 2.0
        quantity_state.append(min(crane_count - 1, int(midpoint * crane_count / total_quantity)))
        cumulative += task.container_count
    states.append(tuple(quantity_state))
    attempts = 0
    while len(states) < restart_count and attempts < max(50, restart_count * 20):
        attempts += 1
        cuts = sorted(rng.sample(range(task_count + crane_count - 1), crane_count - 1))
        state: list[int] = []
        previous = -1
        for crane_index, cut in enumerate((*cuts, task_count + crane_count - 1)):
            size = cut - previous - 1
            state.extend([crane_index] * max(0, size))
            previous = cut
        state = (state + [crane_count - 1] * task_count)[:task_count]
        candidate = tuple(state)
        if candidate not in states:
            states.append(candidate)
    for crane_index in range(crane_count):
        candidate = tuple(crane_index for _ in tasks)
        if candidate not in states:
            states.append(candidate)
        if len(states) >= restart_count:
            break
    return tuple(states[:restart_count])


def _seed_states(
    crane_model: CraneAllocationModel,
    tasks: tuple[EventTask, ...],
    crane_count: int,
    params: SimulatedAnnealingParameters,
    rng: random.Random,
) -> tuple[tuple[int, ...], ...]:
    seeds: list[tuple[int, ...]] = []
    if params.initial_states is not None:
        for state in params.initial_states:
            if len(state) != len(tasks):
                raise ValueError("initial SA state length must equal the number of positive tasks")
            if any(crane_index < 0 or crane_index >= crane_count for crane_index in state):
                raise ValueError("initial SA state crane indices are out of range")
            feasible = _feasible_monotone_seed(crane_model, tasks, state)
            if feasible not in seeds:
                seeds.append(feasible)
    generated = _initial_states(tasks, crane_count, max(params.restarts * 2, 2), rng)
    for state in generated:
        if len(seeds) >= params.restarts:
            break
        feasible = _feasible_monotone_seed(crane_model, tasks, state)
        if feasible not in seeds:
            seeds.append(feasible)
    if len(seeds) < params.restarts:
        for crane_index in range(crane_count):
            state = tuple(crane_index for _ in tasks)
            if state not in seeds:
                seeds.append(state)
            if len(seeds) >= params.restarts:
                break
    return tuple(seeds[: params.restarts])


def _feasible_monotone_seed(
    crane_model: CraneAllocationModel,
    tasks: tuple[EventTask, ...],
    state: tuple[int, ...],
) -> tuple[int, ...]:
    """Project an initialization onto the ordered-zone feasible set.

    Crane indices are made nondecreasing, then every chain of task locations
    closer than the declared safe distance is assigned to one crane.  This
    keeps Beam-derived information where possible while ensuring every restart
    begins at finite energy.
    """

    projected: list[int] = []
    last = 0
    for value in state:
        last = max(last, value)
        projected.append(last)
    for index in range(1, len(tasks)):
        if tasks[index - 1].position + crane_model.safe_distance > tasks[index].position + 1e-9:
            projected[index] = projected[index - 1]
    feasible = tuple(projected)
    if not _state_has_ordered_safety(crane_model, tasks, feasible):
        # A single monotone zone is always feasible under the paper's static
        # inter-crane separation rule.
        feasible = tuple(0 for _ in tasks)
    return feasible


def _temperature(params: SimulatedAnnealingParameters, step: int) -> float:
    if params.steps <= 1:
        return params.final_temperature
    ratio = step / (params.steps - 1)
    return params.initial_temperature * ((params.final_temperature / params.initial_temperature) ** ratio)


def _move_state(
    state: tuple[int, ...],
    crane_count: int,
    rng: random.Random,
    boundary_move_probability: float,
) -> tuple[int, ...]:
    moved = list(state)
    if rng.random() < boundary_move_probability:
        boundary_indices = [
            index
            for index in range(len(state))
            if (index > 0 and state[index - 1] != state[index])
            or (index + 1 < len(state) and state[index + 1] != state[index])
        ]
        index = rng.choice(boundary_indices) if boundary_indices else rng.randrange(len(state))
        delta = rng.choice((-1, 1))
        moved[index] = min(crane_count - 1, max(0, moved[index] + delta))
    else:
        index = rng.randrange(len(state))
        moved[index] = rng.randrange(crane_count)
    return tuple(moved)


def _evaluate_state(
    crane_model: CraneAllocationModel,
    tasks: tuple[EventTask, ...],
    cranes: tuple[int, ...],
    state: tuple[int, ...],
    params: SimulatedAnnealingParameters,
    start_clock: float,
) -> tuple[float, ScheduleResult | None]:
    if not _state_has_ordered_safety(crane_model, tasks, state):
        return float("inf"), None

    zones: dict[int, tuple[EventTask, ...]] = {crane: () for crane in cranes}
    for task, crane_index in zip(tasks, state):
        crane = cranes[crane_index]
        zones[crane] = (*zones[crane], task)

    best_result: ScheduleResult | None = None
    best_objective = float("inf")
    if len(cranes) <= params.max_orientation_enumeration_cranes:
        orientation_options = product((0, 1), repeat=len(cranes))
    else:
        orientation_options = (_directional_orientation(crane_model, zones, cranes),)

    for orientation in orientation_options:
        ordered: dict[int, tuple[EventTask, ...]] = {}
        for index, crane in enumerate(cranes):
            crane_tasks = tuple(sorted(zones[crane], key=lambda task: (task.position, task.task_id)))
            ordered[crane] = tuple(reversed(crane_tasks)) if orientation[index] else crane_tasks
        result = _simulate_zone_orders(
            crane_model,
            ordered,
            skipped=(),
            runtime_seconds=time.perf_counter() - start_clock,
        )
        if not _respects_ordered_safety(crane_model, result):
            continue
        result = _improve_by_tail_fill(crane_model, result, start_clock)
        if result.objective_value is not None and result.objective_value < best_objective:
            best_objective = result.objective_value
            best_result = result

    if best_result is None:
        return float("inf"), None
    return best_objective, best_result


def _directional_orientation(
    crane_model: CraneAllocationModel,
    zones: dict[int, tuple[EventTask, ...]],
    cranes: tuple[int, ...],
) -> tuple[int, ...]:
    initial_positions = get_initial_positions(crane_model)
    orientation: list[int] = []
    for crane in cranes:
        crane_tasks = zones[crane]
        if not crane_tasks:
            orientation.append(0)
            continue
        midpoint = (min(task.position for task in crane_tasks) + max(task.position for task in crane_tasks)) / 2
        orientation.append(1 if initial_positions[crane] > midpoint else 0)
    return tuple(orientation)


def _state_has_ordered_safety(
    crane_model: CraneAllocationModel,
    tasks: tuple[EventTask, ...],
    state: tuple[int, ...],
) -> bool:
    max_position_by_lower_crane: dict[int, float] = {}
    min_position_by_upper_crane: dict[int, float] = {}
    for task, crane_index in zip(tasks, state):
        max_position_by_lower_crane[crane_index] = max(
            max_position_by_lower_crane.get(crane_index, -float("inf")),
            task.position,
        )
        min_position_by_upper_crane[crane_index] = min(
            min_position_by_upper_crane.get(crane_index, float("inf")),
            task.position,
        )
    for lower_crane, lower_max in max_position_by_lower_crane.items():
        for upper_crane, upper_min in min_position_by_upper_crane.items():
            if lower_crane >= upper_crane:
                continue
            if lower_max + crane_model.safe_distance > upper_min + 1e-9:
                return False
    return True
