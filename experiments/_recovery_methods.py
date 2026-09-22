"""Shared recovery comparators used by publication experiments.

This is a source-preserving extraction of the rate-aware simulation, local
repair, and continue-plan methods from the historical research module.
"""

from __future__ import annotations

import random
import time
from dataclasses import replace

from quay_crane.solvers.beam import BeamSearchParameters, solve_beam_search
from quay_crane.model.problem import CraneAllocationModel
from quay_crane.model.solution import EventTask, ScheduledEventTask
from quay_crane.model.tasks import initial_positions as get_initial_positions
from quay_crane.model.tasks import positive_tasks, ship_by_name

NOMINAL_RATE = 30.0

# Standard configuration used for the main-comparison-style recovery solves.
BEAM_PARAMS = BeamSearchParameters(
    beam_width=20,
    keep_per_level=20,
    candidate_cranes_per_task=None,
    objective_lookahead_weight=0.25,
    ordered_zone_seed_limit=6,
)

# Fast configuration for the heavy heterogeneous / crane-removed solves, where
# the seed-heavy warm start is disproportionately expensive. This mirrors the
# FAST_BEAM_PARAMS used in the existing review_response_experiments module.
FAST_BEAM_PARAMS = BeamSearchParameters(
    beam_width=12,
    keep_per_level=12,
    candidate_cranes_per_task=None,
    objective_lookahead_weight=0.25,
    ordered_zone_seed_limit=0,
)


# --------------------------------------------------------------------------- #
# Shared rate-aware evaluation engine                                         #
# --------------------------------------------------------------------------- #
def _objective(model: CraneAllocationModel, departures: dict[str, float], unfinished: float) -> float:
    return (
        model.objective_time_coefficient * sum(departures.values())
        + model.objective_penalty_coefficient * unfinished
    )


def _ordered_state_from_cuts(task_count: int, crane_count: int, cuts: tuple[int, ...]) -> tuple[int, ...]:
    cuts = tuple(sorted(max(0, min(task_count, c)) for c in cuts))
    state: list[int] = []
    previous = 0
    for crane_index, cut in enumerate((*cuts, task_count)):
        state.extend([crane_index] * max(0, cut - previous))
        previous = cut
    return tuple((state + [crane_count - 1] * task_count)[:task_count])


def _zones_from_state(
    model: CraneAllocationModel,
    state: tuple[int, ...],
) -> dict[int, tuple[EventTask, ...]]:
    tasks = tuple(sorted(positive_tasks(model), key=lambda t: (t.position, t.task_id)))
    cranes = tuple(model.crane_set)
    zones: dict[int, tuple[EventTask, ...]] = {crane: () for crane in cranes}
    for task, crane_index in zip(tasks, state):
        crane = cranes[min(crane_index, len(cranes) - 1)]
        zones[crane] = (*zones[crane], task)
    return zones


def _respects_ordered_zone_safety(
    model: CraneAllocationModel,
    zones: dict[int, tuple[EventTask, ...]],
) -> bool:
    cranes = tuple(model.crane_set)
    for i, left_crane in enumerate(cranes):
        for right_crane in cranes[i + 1 :]:
            for left in zones.get(left_crane, ()):
                for right in zones.get(right_crane, ()):
                    if left.position + model.safe_distance > right.position + 1e-7:
                        return False
    return True


def _simulate_rate_aware(
    model: CraneAllocationModel,
    zones: dict[int, tuple[EventTask, ...]],
    rates: dict[int, float],
    *,
    forced_unfinished: tuple[EventTask, ...] = (),
) -> tuple[float, float, float, int, tuple[ScheduledEventTask, ...]]:
    """Simulate an ordered-zone assignment under crane-specific rates.

    Duration is computed directly as ``completed / r_k`` so the realized
    schedule is, by construction, consistent with the assigned crane's rate
    (no duration violations). Returns
    ``(objective, sum_departure, unfinished_teu, duration_violations, scheduled)``.
    """
    ships = ship_by_name(model)
    initial_positions = get_initial_positions(model)
    scheduled: list[ScheduledEventTask] = []
    unfinished_teu_by_ship: dict[str, float] = {ship.name: 0.0 for ship in model.ships}
    completed_by_ship: dict[str, float] = {ship.name: 0.0 for ship in model.ships}
    violations = 0

    for task in forced_unfinished:
        unfinished_teu_by_ship[task.ship_name] += task.container_count

    for crane in model.crane_set:
        rate = max(rates.get(crane, NOMINAL_RATE), 1e-9)
        current_time = 0.0
        current_position = initial_positions[crane]
        for task in zones.get(crane, ()):  # already in spatial order
            ship = ships[task.ship_name]
            latest = ship.latest_departure_time
            assert latest is not None
            travel = abs(task.position - current_position) / model.crane_travel_speed
            start_time = max(current_time + travel, ship.arrival_time)
            available = max(0.0, latest - start_time)
            max_containers = available * rate
            completed = min(task.container_count, max_containers)
            duration = completed / rate
            finish_time = start_time + duration
            if completed > 1e-9:
                scheduled.append(
                    ScheduledEventTask(
                        task=task,
                        crane=crane,
                        start=start_time,
                        finish=finish_time,
                        completed_containers=completed,
                        work_duration=duration,
                    )
                )
                # realized-rate consistency check (always passes by construction)
                if finish_time > start_time + completed / rate + 1e-6:
                    violations += 1
            completed_by_ship[task.ship_name] += completed
            unfinished_teu_by_ship[task.ship_name] += max(0.0, task.container_count - completed)
            current_time = finish_time
            current_position = task.position

    departures: dict[str, float] = {}
    for ship in model.ships:
        latest = ship.latest_departure_time
        assert latest is not None
        if unfinished_teu_by_ship[ship.name] > 1e-6:
            departures[ship.name] = latest
        else:
            ship_finishes = [s.finish for s in scheduled if s.task.ship_name == ship.name]
            finish = max(ship_finishes, default=ship.arrival_time + ship.minimum_berth_time)
            departures[ship.name] = min(latest, max(ship.arrival_time + ship.minimum_berth_time, finish))

    unfinished_teu = sum(unfinished_teu_by_ship.values())
    objective = _objective(model, departures, unfinished_teu)
    return objective, sum(departures.values()), unfinished_teu, violations, tuple(scheduled)


def _initial_cut_sets(n: int, k: int) -> list[tuple[int, ...]]:
    equal_count = tuple(round(n * i / k) for i in range(1, k))
    return [equal_count]


def solve_rate_aware(
    model: CraneAllocationModel,
    rates: dict[int, float],
    *,
    seed: int = 0,
    budget_s: float = 1.0,
    iterations: int | None = None,
) -> tuple[float, float, float, int]:
    """Plan an ordered-zone schedule that is aware of crane-specific rates.

    A cut-point local search minimizes the rate-aware realized objective. The
    returned schedule is validated under the same rates, so it passes realized
    -rate validation by construction. Returns
    ``(objective, sum_departure, unfinished_teu, duration_violations)``.
    """
    rng = random.Random(4242 + seed)
    started = time.perf_counter()
    tasks = tuple(sorted(positive_tasks(model), key=lambda t: (t.position, t.task_id)))
    n = len(tasks)
    k = len(model.crane_set)
    if k <= 1:
        zones = _zones_from_state(model, tuple(0 for _ in range(n)))
        obj, dep, unf, viol, _ = _simulate_rate_aware(model, zones, rates)
        return obj, dep, unf, viol

    def evaluate(cuts: tuple[int, ...]):
        state = _ordered_state_from_cuts(n, k, cuts)
        zones = _zones_from_state(model, state)
        if not _respects_ordered_zone_safety(model, zones):
            return None
        return _simulate_rate_aware(model, zones, rates)

    best_cuts = _initial_cut_sets(n, k)[0]
    best_eval = evaluate(best_cuts)
    if best_eval is None:
        best_eval = (float("inf"), 0.0, float("inf"), 0, ())
    best_obj = best_eval[0]
    cuts = list(best_cuts)
    step = max(1, n // (2 * k))
    iteration = 0
    while (
        iteration < iterations
        if iterations is not None
        else time.perf_counter() - started < budget_s
    ):
        iteration += 1
        trial = cuts[:]
        idx = rng.randrange(len(trial))
        trial[idx] = max(0, min(n, trial[idx] + rng.randint(-step, step)))
        trial.sort()
        candidate = evaluate(tuple(trial))
        if candidate is not None and candidate[0] < best_obj:
            best_obj = candidate[0]
            best_eval = candidate
            cuts = trial
    return best_eval[0], best_eval[1], best_eval[2], best_eval[3]


# --------------------------------------------------------------------------- #
# Step 3: rate-aware heterogeneous main experiment                            #
# --------------------------------------------------------------------------- #
def _canonical_I8() -> CraneAllocationModel:
    from experiments._benchmark_cases import build_case

    return build_case(
        name="medium_dense_3x20",
        ship_count=3,
        holds_per_ship=20,
        cranes=5,
        quay_length=80,
        horizon=36,
        max_stay=18,
        arrival_gap=1.0,
    )


def _clone_without_crane(model: CraneAllocationModel, removed_crane: int) -> CraneAllocationModel:
    old = list(model.crane_set)
    keep = [c for c in old if c != removed_crane]
    remap = {old_c: idx + 1 for idx, old_c in enumerate(keep)}
    initial = {remap[c]: model.initial_crane_positions[c] for c in keep}
    productivities = (
        None
        if model.crane_productivities is None
        else {remap[c]: model.crane_productivity[c] for c in keep}
    )
    return replace(
        model,
        cranes=len(keep),
        initial_crane_positions=initial,
        crane_productivities=productivities,
    )


def _baseline_assignment(model: CraneAllocationModel) -> dict[int, int]:
    """Map task_id -> crane index (1-based) from the pre-disruption Beam plan."""
    plan = solve_beam_search(model, parameters=FAST_BEAM_PARAMS)
    return {item.task.task_id: item.crane for item in plan.tasks}


def _continue_plan(
    residual: CraneAllocationModel,
    assignment: dict[int, int],
) -> tuple[float, float, float, int]:
    """Continue the pre-disruption assignment on residual resources.

    Tasks assigned to a crane that is no longer available are dropped to
    unfinished (no rebalancing); the remaining cranes keep their tasks. This is
    the naive 'do nothing smart' baseline.
    """
    available = set(residual.crane_set)
    tasks = {t.task_id: t for t in positive_tasks(residual)}
    zones: dict[int, list[EventTask]] = {c: [] for c in residual.crane_set}
    forced: list[EventTask] = []
    for task_id, task in tasks.items():
        crane = assignment.get(task_id)
        if crane in available:
            zones[crane].append(task)
        else:
            forced.append(task)
    ordered = {c: tuple(sorted(v, key=lambda t: (t.position, t.task_id))) for c, v in zones.items()}
    rates = {c: NOMINAL_RATE for c in residual.crane_set}
    obj, dep, unf, viol, _ = _simulate_rate_aware(
        residual, ordered, rates, forced_unfinished=tuple(forced)
    )
    return obj, dep, unf, viol


def _simple_repair(residual: CraneAllocationModel) -> tuple[float, float, float, int]:
    """Workload-balanced ordered-zone dispatch repair on the residual model."""
    tasks = tuple(sorted(positive_tasks(residual), key=lambda t: (t.position, t.task_id)))
    n = len(tasks)
    k = len(residual.crane_set)
    work = [t.container_count for t in tasks]
    total = sum(work) or 1.0
    cuts: list[int] = []
    acc = 0.0
    target = 1
    for idx, value in enumerate(work, start=1):
        acc += value
        if target < k and acc >= total * target / k:
            cuts.append(idx)
            target += 1
    state = _ordered_state_from_cuts(n, k, tuple(cuts[: k - 1]))
    zones = _zones_from_state(residual, state)
    rates = {c: NOMINAL_RATE for c in residual.crane_set}
    obj, dep, unf, viol, _ = _simulate_rate_aware(residual, zones, rates)
    return obj, dep, unf, viol
