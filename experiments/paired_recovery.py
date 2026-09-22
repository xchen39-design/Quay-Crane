"""Paired operational and economic benefit experiments."""

from __future__ import annotations

import csv
import math
import random
import statistics
import time
from dataclasses import replace
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

from quay_crane.solvers.beam import BeamSearchParameters, solve_beam_search
from quay_crane.model.problem import CraneAllocationModel, Ship
from quay_crane.solvers.annealing import (
    SimulatedAnnealingParameters,
    solve_simulated_annealing,
)
from quay_crane.validation import validate_event_solution
from quay_crane.model.tasks import positive_tasks
from experiments._recovery_methods import (
    _continue_plan,
    _simple_repair,
    NOMINAL_RATE,
    solve_rate_aware,
)


EXPERIMENT_SEED = 20260725
INSTANCE_COUNT = 24
DISRUPTION_TYPES = (
    "crane_failure",
    "severe_slow_crane",
    "progress_delay",
    "weather_stop",
    "typhoon_risk",
)
RESULT_DIR = ROOT / "runs" / "paired_recovery"
RAW_PATH = RESULT_DIR / "economic_benefit_batch.csv"
SUMMARY_PATH = RESULT_DIR / "economic_benefit_summary.csv"

BEAM_PARAMETERS = BeamSearchParameters(
    beam_width=20,
    keep_per_level=20,
    candidate_cranes_per_task=None,
    objective_lookahead_weight=0.25,
    ordered_zone_seed_limit=6,
)
FAST_BEAM_PARAMETERS = BeamSearchParameters(
    beam_width=10,
    keep_per_level=10,
    candidate_cranes_per_task=None,
    objective_lookahead_weight=0.25,
    ordered_zone_seed_limit=0,
)
SA_STEPS = 500
SA_RESTARTS = 2
BOOTSTRAP_REPLICATES = 10_000


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"no rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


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


def _mapped_continue_plan(
    residual: CraneAllocationModel,
    baseline_assignment: dict[int, int],
    old_to_new_crane: dict[int, int],
) -> tuple[float, float, float, int]:
    """Continue the baseline allocation after mapping surviving crane IDs."""

    remapped_assignment = {
        task_id: old_to_new_crane[old_crane]
        for task_id, old_crane in baseline_assignment.items()
        if old_crane in old_to_new_crane
    }
    return _continue_plan(residual, remapped_assignment)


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


def _beam_parameters_for(model: CraneAllocationModel) -> BeamSearchParameters:
    task_count = sum(ship.hold_count for ship in model.ships)
    if task_count > 50 and model.cranes < 6:
        return FAST_BEAM_PARAMETERS
    return BEAM_PARAMETERS


def _adaptive_beam_recovery(model: CraneAllocationModel):
    """Select Beam effort using only predefined state and Beam outcomes."""

    started = time.perf_counter()
    parameters = _beam_parameters_for(model)
    beam = solve_beam_search(model, parameters=parameters)
    task_count = sum(ship.hold_count for ship in model.ships)
    unfinished = sum(task.container_count for task in beam.unscheduled_tasks)
    if (
        task_count < 70
        or model.cranes < 5
        or parameters.ordered_zone_seed_limit > 0
        or unfinished <= 1e-7
    ):
        return replace(beam, runtime_seconds=time.perf_counter() - started)

    seeded = solve_beam_search(
        model,
        parameters=BeamSearchParameters(
            beam_width=parameters.beam_width,
            keep_per_level=parameters.keep_per_level,
            candidate_cranes_per_task=parameters.candidate_cranes_per_task,
            allow_skip=parameters.allow_skip,
            objective_lookahead_weight=parameters.objective_lookahead_weight,
            ordered_zone_seed_limit=1,
        ),
    )
    if (
        seeded.objective_value is not None
        and not any(
            message.startswith("FAIL")
            for message in validate_event_solution(model, seeded, tolerance=1e-5)
        )
        and (
            beam.objective_value is None
            or seeded.objective_value < beam.objective_value
        )
    ):
        return replace(seeded, runtime_seconds=time.perf_counter() - started)
    return replace(beam, runtime_seconds=time.perf_counter() - started)


def _hybrid_recovery(
    model: CraneAllocationModel,
    *,
    random_seed: int,
) -> tuple[float, float, float, float, int]:
    """Run beam search followed by beam-initialized SA and keep the better result."""

    started = time.perf_counter()
    beam = _adaptive_beam_recovery(model)
    beam_state = _beam_initial_state(model, beam)
    sa = solve_simulated_annealing(
        model,
        parameters=SimulatedAnnealingParameters(
            steps=SA_STEPS,
            restarts=SA_RESTARTS,
            initial_temperature=1_000.0,
            final_temperature=0.5,
            random_seed=random_seed,
            max_orientation_enumeration_cranes=5,
            initial_states=(beam_state,),
        ),
    )
    candidates = [
        result
        for result in (beam, sa)
        if result.objective_value is not None
        and not any(
            message.startswith("FAIL")
            for message in validate_event_solution(model, result, tolerance=1e-5)
        )
    ]
    if not candidates:
        raise RuntimeError("hybrid recovery produced no validation-passing candidate")
    best = min(candidates, key=lambda result: float(result.objective_value))
    unfinished = sum(task.container_count for task in best.unscheduled_tasks)
    departure_sum = sum(best.departure_times.values())
    validation_failures = sum(
        message.startswith("FAIL")
        for message in validate_event_solution(model, best, tolerance=1e-5)
    )
    return (
        float(best.objective_value),
        departure_sum,
        unfinished,
        time.perf_counter() - started,
        validation_failures,
    )


def _operating_cost(
    model: CraneAllocationModel,
    objective: float,
) -> float:
    """Return the economically normalized value of the original objective."""

    arrival_offset = model.objective_time_coefficient * sum(
        ship.arrival_time for ship in model.ships
    )
    return objective - arrival_offset


def _travel_deadline_repair(
    model: CraneAllocationModel,
) -> tuple[float, float, float, int, float]:
    """Travel/deadline-aware multistart local-repair baseline.

    The rule searches ordered-zone cut points from five fixed seeds. Every
    candidate is simulated with initial travel, arrivals, hard departures,
    partial completion, and the paper objective. Fixed iteration counts make
    the baseline reproducible; it does not use Beam states or annealing.
    """

    started = time.perf_counter()
    rates = {crane: NOMINAL_RATE for crane in model.crane_set}
    candidates = [
        solve_rate_aware(
            model,
            rates,
            seed=seed,
            iterations=2_000,
        )
        for seed in range(5)
    ]
    objective, departure_sum, unfinished, validation_failures = min(
        candidates,
        key=lambda item: item[0],
    )
    return (
        float(objective),
        departure_sum,
        unfinished,
        validation_failures,
        time.perf_counter() - started,
    )


def run_experiment() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    scenario_index = 0
    for instance_index in range(INSTANCE_COUNT):
        base = _build_random_instance(instance_index)
        baseline = solve_beam_search(base, parameters=_beam_parameters_for(base))
        baseline_assignment = {
            item.task.task_id: item.crane
            for item in baseline.tasks
        }
        instance_id = f"E{instance_index + 1:02d}"
        size_class = ("small", "medium", "large")[instance_index // 8]

        for disruption, residual, old_to_new in _disruption_models(instance_index, base):
            continue_obj, continue_dep, continue_unf, continue_viol = _mapped_continue_plan(
                residual,
                baseline_assignment,
                old_to_new,
            )
            repair_obj, repair_dep, repair_unf, repair_viol = _simple_repair(residual)
            (
                local_obj,
                local_dep,
                local_unf,
                local_viol,
                local_runtime,
            ) = _travel_deadline_repair(residual)
            hybrid_obj, hybrid_dep, hybrid_unf, hybrid_runtime, hybrid_fail = _hybrid_recovery(
                residual,
                random_seed=EXPERIMENT_SEED + scenario_index,
            )

            continue_cost = _operating_cost(residual, continue_obj)
            repair_cost = _operating_cost(residual, repair_obj)
            local_cost = _operating_cost(residual, local_obj)
            hybrid_cost = _operating_cost(residual, hybrid_obj)
            avoided_cost = repair_cost - hybrid_cost
            saving_pct = 100.0 * avoided_cost / repair_cost if repair_cost > 1e-9 else 0.0
            avoided_cost_vs_local = local_cost - hybrid_cost
            saving_pct_vs_local = (
                100.0 * avoided_cost_vs_local / local_cost if local_cost > 1e-9 else 0.0
            )
            arrival_sum = sum(ship.arrival_time for ship in residual.ships)

            rows.append(
                {
                    "instance": instance_id,
                    "size_class": size_class,
                    "disruption": disruption,
                    "ships": len(residual.ships),
                    "cranes": residual.cranes,
                    "holds": sum(ship.hold_count for ship in residual.ships),
                    "continue_cost": continue_cost,
                    "continue_service_h": continue_dep - arrival_sum,
                    "continue_unfinished_teu": continue_unf,
                    "continue_violations": continue_viol,
                    "simple_repair_cost": repair_cost,
                    "simple_repair_service_h": repair_dep - arrival_sum,
                    "simple_repair_unfinished_teu": repair_unf,
                    "simple_repair_violations": repair_viol,
                    "travel_deadline_repair_cost": local_cost,
                    "travel_deadline_repair_service_h": local_dep - arrival_sum,
                    "travel_deadline_repair_unfinished_teu": local_unf,
                    "travel_deadline_repair_violations": local_viol,
                    "travel_deadline_repair_runtime_s": local_runtime,
                    "hybrid_cost": hybrid_cost,
                    "hybrid_service_h": hybrid_dep - arrival_sum,
                    "hybrid_unfinished_teu": hybrid_unf,
                    "hybrid_runtime_s": hybrid_runtime,
                    "hybrid_validation_failures": hybrid_fail,
                    "avoided_cost_vs_repair": avoided_cost,
                    "cost_saving_pct_vs_repair": saving_pct,
                    "service_h_saved_vs_repair": repair_dep - hybrid_dep,
                    "unfinished_teu_avoided_vs_repair": repair_unf - hybrid_unf,
                    "avoided_cost_vs_local_repair": avoided_cost_vs_local,
                    "cost_saving_pct_vs_local_repair": saving_pct_vs_local,
                    "service_h_saved_vs_local_repair": local_dep - hybrid_dep,
                    "unfinished_teu_avoided_vs_local_repair": local_unf - hybrid_unf,
                }
            )
            scenario_index += 1
            print(
                f"{instance_id} {disruption}: "
                f"saving_vs_local={saving_pct_vs_local:.2f}% "
                f"runtime={hybrid_runtime:.3f}s",
                flush=True,
            )

    _write_csv(RAW_PATH, rows)
    return rows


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


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups = [*DISRUPTION_TYPES, "all"]
    summary: list[dict[str, object]] = []
    for group_index, disruption in enumerate(groups):
        items = rows if disruption == "all" else [
            row for row in rows if row["disruption"] == disruption
        ]
        savings_pct = [float(row["cost_saving_pct_vs_repair"]) for row in items]
        avoided_cost = [float(row["avoided_cost_vs_repair"]) for row in items]
        service_saved = [float(row["service_h_saved_vs_repair"]) for row in items]
        unfinished_avoided = [
            float(row["unfinished_teu_avoided_vs_repair"])
            for row in items
        ]
        runtimes = [float(row["hybrid_runtime_s"]) for row in items]
        ci_low, ci_high = _bootstrap_median_ci(
            items,
            seed=EXPERIMENT_SEED + 50_000 + group_index,
        )
        local_savings_pct = [
            float(row["cost_saving_pct_vs_local_repair"])
            for row in items
        ]
        local_avoided_cost = [
            float(row["avoided_cost_vs_local_repair"])
            for row in items
        ]
        local_service_saved = [
            float(row["service_h_saved_vs_local_repair"])
            for row in items
        ]
        local_unfinished_avoided = [
            float(row["unfinished_teu_avoided_vs_local_repair"])
            for row in items
        ]
        local_ci_low, local_ci_high = _bootstrap_median_ci(
            items,
            seed=EXPERIMENT_SEED + 60_000 + group_index,
            value_key="cost_saving_pct_vs_local_repair",
        )
        sign_test_values = local_avoided_cost
        if disruption == "all":
            by_instance: dict[str, float] = {}
            for item in items:
                instance = str(item["instance"])
                by_instance[instance] = by_instance.get(instance, 0.0) + float(
                    item["avoided_cost_vs_local_repair"]
                )
            sign_test_values = list(by_instance.values())
        summary.append(
            {
                "disruption": disruption,
                "n": len(items),
                "median_cost_saving_pct": statistics.median(savings_pct),
                "ci95_low_pct": ci_low,
                "ci95_high_pct": ci_high,
                "mean_avoided_cost": statistics.mean(avoided_cost),
                "mean_service_h_saved": statistics.mean(service_saved),
                "mean_unfinished_teu_avoided": statistics.mean(unfinished_avoided),
                "win_rate_pct": 100.0 * sum(value > 1e-7 for value in avoided_cost) / len(items),
                "tie_rate_pct": 100.0 * sum(abs(value) <= 1e-7 for value in avoided_cost) / len(items),
                "mean_runtime_s": statistics.mean(runtimes),
                "max_runtime_s": max(runtimes),
                "validation_failures": sum(
                    int(row["hybrid_validation_failures"])
                    for row in items
                ),
                "median_cost_saving_vs_local_pct": statistics.median(local_savings_pct),
                "local_ci95_low_pct": local_ci_low,
                "local_ci95_high_pct": local_ci_high,
                "mean_avoided_cost_vs_local": statistics.mean(local_avoided_cost),
                "mean_service_h_saved_vs_local": statistics.mean(local_service_saved),
                "sd_service_h_saved_vs_local": statistics.stdev(local_service_saved),
                "mean_unfinished_teu_avoided_vs_local": statistics.mean(
                    local_unfinished_avoided
                ),
                "sd_unfinished_teu_avoided_vs_local": statistics.stdev(
                    local_unfinished_avoided
                ),
                "wins_vs_local": sum(value > 1e-7 for value in local_avoided_cost),
                "ties_vs_local": sum(abs(value) <= 1e-7 for value in local_avoided_cost),
                "losses_vs_local": sum(value < -1e-7 for value in local_avoided_cost),
                "sign_test_p_vs_local": _exact_two_sided_sign_test(sign_test_values),
                "mean_local_runtime_s": statistics.mean(
                    float(row["travel_deadline_repair_runtime_s"])
                    for row in items
                ),
            }
        )
    _write_csv(SUMMARY_PATH, summary)
    return summary


def main() -> int:
    rows = run_experiment()
    summarize(rows)
    print(f"Wrote {RAW_PATH}")
    print(f"Wrote {SUMMARY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
