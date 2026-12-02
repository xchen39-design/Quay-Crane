"""Deterministic paired-instance generation and summary statistics."""
from __future__ import annotations
import math
import random
import statistics
from dataclasses import replace
from quay_crane.model.problem import CraneAllocationModel, Ship
from quay_crane.model.tasks import positive_tasks

EXPERIMENT_SEED = 20260725
INSTANCE_COUNT = 24
DISRUPTION_TYPES = ("crane_failure", "severe_slow_crane", "progress_delay", "weather_stop", "typhoon_risk")
BOOTSTRAP_REPLICATES = 10_000
def _build_random_instance(instance_index: int) -> CraneAllocationModel:
    """Build one deterministic seeded benchmark instance.

    The 24 instances comprise eight small, eight medium, and eight large cases.
    All random draws are reproducible from ``EXPERIMENT_SEED``.
    """

    rng = random.Random(EXPERIMENT_SEED + instance_index)
    size_class = instance_index // 8
    if size_class == 0:
        ship_count = rng.randint(2, 3)
        holds_per_ship = rng.randint(8, 10)
        cranes = rng.randint(3, 4)
        max_stay = rng.uniform(7.0, 9.0)
    elif size_class == 1:
        ship_count = rng.randint(3, 4)
        holds_per_ship = rng.randint(10, 12)
        cranes = rng.randint(4, 5)
        max_stay = rng.uniform(8.5, 11.0)
    else:
        ship_count = rng.randint(4, 5)
        holds_per_ship = rng.randint(12, 14)
        cranes = rng.randint(5, 6)
        max_stay = rng.uniform(10.0, 13.0)

    arrival_gap = rng.uniform(0.5, 1.25)
    safe_distance = 1.0
    position_gap = rng.uniform(1.25, 1.75)
    total_tasks = ship_count * holds_per_ship
    quay_length = 1.0 + position_gap * (total_tasks + 2)
    horizon = (ship_count - 1) * arrival_gap + max_stay + 6.0
    productivity = 30.0

    ships: list[Ship] = []
    positions: dict[tuple[str, int], float] = {}
    position = 1.0
    for ship_index in range(ship_count):
        containers = tuple(rng.randint(10, 24) for _ in range(holds_per_ship))
        name = f"V{ship_index + 1}"
        ships.append(
            Ship(
                name=name,
                hold_work=tuple(value / productivity for value in containers),
                cost=1.0,
                arrival_time=ship_index * arrival_gap,
                max_berth_time=max_stay,
                hold_container_counts=containers,
            )
        )
        for hold_index in range(1, holds_per_ship + 1):
            positions[(name, hold_index)] = position
            position += position_gap

    initial_positions = {
        crane: min(
            quay_length,
            1.0
            + (crane - 1) * (quay_length - 1.0) / max(cranes - 1, 1),
        )
        for crane in range(1, cranes + 1)
    }
    return CraneAllocationModel.from_ships(
        ships=tuple(ships),
        cranes=cranes,
        horizon=horizon,
        hold_positions=positions,
        quay_length=quay_length,
        initial_crane_positions=initial_positions,
        safe_distance=safe_distance,
        crane_travel_speed=rng.uniform(16.0, 24.0),
        objective_time_coefficient=100.0,
        objective_penalty_coefficient=10_000.0,
    )


def _remove_crane(
    model: CraneAllocationModel,
    removed_crane: int,
) -> tuple[CraneAllocationModel, dict[int, int]]:
    """Remove a crane and return the old-to-new crane-index mapping."""

    old_cranes = tuple(model.crane_set)
    kept = tuple(crane for crane in old_cranes if crane != removed_crane)
    if not kept:
        raise ValueError("at least one crane must remain")
    remap = {old_crane: new_index + 1 for new_index, old_crane in enumerate(kept)}
    initial_positions = {
        remap[old_crane]: model.initial_crane_positions[old_crane]
        for old_crane in kept
    }
    productivities = (
        None
        if model.crane_productivities is None
        else {remap[old_crane]: model.crane_productivity[old_crane] for old_crane in kept}
    )
    residual = replace(
        model,
        cranes=len(kept),
        initial_crane_positions=initial_positions,
        crane_productivities=productivities,
    )
    return residual, remap


def _shift_arrivals(
    model: CraneAllocationModel,
    shift_hours: float,
    *,
    stay_factor: float = 1.0,
) -> CraneAllocationModel:
    ships = tuple(
        replace(
            ship,
            arrival_time=ship.arrival_time + shift_hours,
            max_berth_time=max(1.0, (ship.max_berth_time or model.horizon) * stay_factor),
        )
        for ship in model.ships
    )
    latest = max(ship.latest_departure_time or 0.0 for ship in ships)
    return replace(model, ships=ships, horizon=max(model.horizon + shift_hours, latest + 1.0))


def _shrink_service_windows(
    model: CraneAllocationModel,
    stay_factor: float,
) -> CraneAllocationModel:
    ships = tuple(
        replace(
            ship,
            max_berth_time=max(1.0, (ship.max_berth_time or model.horizon) * stay_factor),
        )
        for ship in model.ships
    )
    return replace(model, ships=ships)


def _disruption_models(
    instance_index: int,
    base: CraneAllocationModel,
) -> tuple[tuple[str, CraneAllocationModel, dict[int, int]], ...]:
    """Return five residual models and assignment-index mappings."""

    rng = random.Random(EXPERIMENT_SEED + 10_000 + instance_index)
    cranes = tuple(base.crane_set)
    failed = rng.choice(cranes)
    slow_candidates = tuple(crane for crane in cranes if crane != failed)
    # This batch treats severe degradation as a shutdown decision. Gradual
    # productivity loss is evaluated separately by the rate-aware experiment.
    severe_slow = rng.choice(slow_candidates or cranes)
    failure_model, failure_remap = _remove_crane(base, failed)
    slow_model, slow_remap = _remove_crane(base, severe_slow)
    identity = {crane: crane for crane in cranes}

    progress_factor = rng.uniform(0.72, 0.85)
    weather_shift = rng.uniform(1.5, 2.5)
    typhoon_shift = rng.uniform(2.5, 4.0)
    typhoon_factor = rng.uniform(0.72, 0.82)

    return (
        ("crane_failure", failure_model, failure_remap),
        ("severe_slow_crane", slow_model, slow_remap),
        ("progress_delay", _shrink_service_windows(base, progress_factor), identity),
        ("weather_stop", _shift_arrivals(base, weather_shift), identity),
        (
            "typhoon_risk",
            _shift_arrivals(base, typhoon_shift, stay_factor=typhoon_factor),
            identity,
        ),
    )


def _beam_initial_state(
    model: CraneAllocationModel,
    beam_result,
) -> tuple[int, ...]:
    tasks = tuple(sorted(positive_tasks(model), key=lambda task: (task.position, task.task_id)))
    cranes = tuple(model.crane_set)
    crane_to_index = {crane: index for index, crane in enumerate(cranes)}
    task_to_crane = {
        scheduled.task.task_id: scheduled.crane
        for scheduled in beam_result.tasks
    }
    fallback = tuple(
        min(len(cranes) - 1, index * len(cranes) // len(tasks))
        for index in range(len(tasks))
    )
    return tuple(
        crane_to_index.get(task_to_crane.get(task.task_id), fallback[index])
        for index, task in enumerate(tasks)
    )


def _bootstrap_median_ci(
    rows: list[dict[str, object]],
    *,
    seed: int,
    value_key: str = "cost_saving_pct_vs_repair",
) -> tuple[float, float]:
    """Cluster-bootstrap the median by benchmark instance."""

    rng = random.Random(seed)
    instance_ids = sorted({str(row["instance"]) for row in rows})
    by_instance = {
        instance_id: [
            float(row[value_key])
            for row in rows
            if row["instance"] == instance_id
        ]
        for instance_id in instance_ids
    }
    boot = []
    for _ in range(BOOTSTRAP_REPLICATES):
        sampled_instances = [rng.choice(instance_ids) for _ in instance_ids]
        sample = [
            value
            for instance_id in sampled_instances
            for value in by_instance[instance_id]
        ]
        boot.append(statistics.median(sample))
    boot.sort()
    lower = boot[int(0.025 * (len(boot) - 1))]
    upper = boot[int(0.975 * (len(boot) - 1))]
    return lower, upper


def _exact_two_sided_sign_test(values: list[float], tolerance: float = 1e-7) -> float:
    """Exact paired sign test after removing differences within ``tolerance``."""

    wins = sum(value > tolerance for value in values)
    losses = sum(value < -tolerance for value in values)
    trials = wins + losses
    if trials == 0:
        return 1.0
    tail = sum(math.comb(trials, k) for k in range(min(wins, losses) + 1))
    return min(1.0, 2.0 * tail / (2**trials))

