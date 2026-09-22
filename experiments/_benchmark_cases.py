"""Beam Search scalability and difficult-instance stress tests."""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path

from quay_crane.solvers.beam import (
    BeamSearchParameters,
    default_parameter_grid,
    solve_beam_search,
    tune_beam_search,
)
from quay_crane.model.problem import CraneAllocationModel, Ship
from quay_crane.solvers.exact import solve_continuous_event_model, validate_event_solution
from quay_crane.model.solution import ScheduleResult


OUTPUT_PATH = Path("runs/support/beam_stress.csv")


@dataclass(frozen=True)
class StressCase:
    name: str
    model: CraneAllocationModel
    compare_gurobi: bool
    gurobi_time_limit: float = 8.0
    tune_beam: bool = True


def build_case(
    *,
    name: str,
    ship_count: int,
    holds_per_ship: int,
    cranes: int,
    quay_length: int,
    horizon: float,
    max_stay: float,
    arrival_gap: float = 1.0,
    productivity: float = 30.0,
    container_base: int = 8,
    container_span: int = 14,
    crane_travel_speed: float = 24.0,
    safe_distance: float = 1.0,
    position_gap: float = 1.0,
    minimum_berth_time: float = 0.0,
) -> CraneAllocationModel:
    ships: list[Ship] = []
    positions: dict[tuple[str, int], float] = {}
    position = 1.0
    for ship_index in range(ship_count):
        containers = tuple(
            container_base + ((ship_index * 7 + hold_index * 5) % container_span)
            for hold_index in range(holds_per_ship)
        )
        hold_work = tuple(container / productivity for container in containers)
        ship = Ship(
            f"V{ship_index + 1}",
            hold_work,
            cost=1.0,
            minimum_berth_time=minimum_berth_time,
            arrival_time=ship_index * arrival_gap,
            max_berth_time=max_stay,
            hold_container_counts=containers,
        )
        ships.append(ship)
        for hold_index in range(1, holds_per_ship + 1):
            positions[(ship.name, hold_index)] = min(float(quay_length), position)
            position += position_gap

    initial_positions = {
        crane: 1 + (crane - 1) * (quay_length - 1) / max(cranes - 1, 1)
        for crane in range(1, cranes + 1)
    }
    return CraneAllocationModel.from_ships(
        ships=tuple(ships),
        cranes=cranes,
        horizon=horizon,
        hold_positions=positions,
        quay_length=float(quay_length),
        initial_crane_positions=initial_positions,
        safe_distance=safe_distance,
        crane_travel_speed=crane_travel_speed,
        objective_time_coefficient=100.0,
        objective_penalty_coefficient=10_000.0,
    )


def stress_cases() -> tuple[StressCase, ...]:
    return (
        StressCase(
            "tiny_exact_baseline",
            build_case(
                name="tiny_exact_baseline",
                ship_count=1,
                holds_per_ship=4,
                cranes=2,
                quay_length=12,
                horizon=10,
                max_stay=6,
            ),
            compare_gurobi=True,
            gurobi_time_limit=5.0,
        ),
        StressCase(
            "small_staggered_arrivals",
            build_case(
                name="small_staggered_arrivals",
                ship_count=3,
                holds_per_ship=6,
                cranes=3,
                quay_length=30,
                horizon=18,
                max_stay=7,
                arrival_gap=2.0,
            ),
            compare_gurobi=True,
            gurobi_time_limit=8.0,
        ),
        StressCase(
            "tight_but_feasible",
            build_case(
                name="tight_but_feasible",
                ship_count=2,
                holds_per_ship=8,
                cranes=4,
                quay_length=36,
                horizon=12,
                max_stay=4.5,
                arrival_gap=1.0,
                container_base=5,
                container_span=8,
            ),
            compare_gurobi=True,
            gurobi_time_limit=10.0,
        ),
        StressCase(
            "forced_unfinished_penalty",
            build_case(
                name="forced_unfinished_penalty",
                ship_count=2,
                holds_per_ship=10,
                cranes=2,
                quay_length=40,
                horizon=8,
                max_stay=3.0,
                arrival_gap=0.5,
                container_base=25,
                container_span=20,
            ),
            compare_gurobi=True,
            gurobi_time_limit=10.0,
        ),
        StressCase(
            "slow_crane_travel",
            build_case(
                name="slow_crane_travel",
                ship_count=2,
                holds_per_ship=10,
                cranes=3,
                quay_length=60,
                horizon=18,
                max_stay=8,
                crane_travel_speed=4.0,
                position_gap=3.0,
            ),
            compare_gurobi=True,
            gurobi_time_limit=12.0,
        ),
        StressCase(
            "large_safe_distance_feasible",
            build_case(
                name="large_safe_distance_feasible",
                ship_count=2,
                holds_per_ship=12,
                cranes=4,
                quay_length=160,
                horizon=20,
                max_stay=9,
                safe_distance=5.0,
                position_gap=6.0,
            ),
            compare_gurobi=True,
            gurobi_time_limit=12.0,
        ),
        StressCase(
            "medium_dense_3x20",
            build_case(
                name="medium_dense_3x20",
                ship_count=3,
                holds_per_ship=20,
                cranes=5,
                quay_length=80,
                horizon=36,
                max_stay=18,
                arrival_gap=1.0,
            ),
            compare_gurobi=False,
        ),
        StressCase(
            "large_extreme_5x35",
            build_case(
                name="large_extreme_5x35",
                ship_count=5,
                holds_per_ship=35,
                cranes=7,
                quay_length=220,
                horizon=80,
                max_stay=28,
                arrival_gap=1.5,
                position_gap=1.2,
            ),
            compare_gurobi=False,
            tune_beam=False,
        ),
        StressCase(
            "penalty_dominant_extreme",
            build_case(
                name="penalty_dominant_extreme",
                ship_count=4,
                holds_per_ship=25,
                cranes=3,
                quay_length=120,
                horizon=30,
                max_stay=5,
                arrival_gap=0.25,
                container_base=35,
                container_span=25,
            ),
            compare_gurobi=False,
            tune_beam=False,
        ),
    )


def validation_failures(model: CraneAllocationModel, result: ScheduleResult) -> list[str]:
    return [
        message
        for message in validate_event_solution(model, result, tolerance=1e-5)
        if message.startswith("FAIL")
    ]


def result_row(
    case: StressCase,
    solver: str,
    result: ScheduleResult,
    failures: list[str],
    params: BeamSearchParameters | None = None,
    reference: ScheduleResult | None = None,
) -> dict[str, object]:
    gap_to_reference = ""
    if (
        reference is not None
        and reference.objective_value is not None
        and result.objective_value is not None
        and abs(reference.objective_value) > 1e-12
    ):
        gap_to_reference = (result.objective_value - reference.objective_value) / abs(reference.objective_value)
    return {
        "case": case.name,
        "solver": solver,
        "status": result.status,
        "objective": result.objective_value,
        "bound": result.objective_bound,
        "mip_gap": result.mip_gap,
        "runtime_seconds": result.runtime_seconds,
        "unfinished_containers": sum(task.container_count for task in result.unscheduled_tasks),
        "scheduled_tasks": len(result.tasks),
        "unscheduled_tasks": len(result.unscheduled_tasks),
        "validation_failures": " | ".join(failures),
        "beam_width": "" if params is None else params.beam_width,
        "beam_lookahead": "" if params is None else params.objective_lookahead_weight,
        "beam_ordered_zone_seed_limit": "" if params is None else params.ordered_zone_seed_limit,
        "gap_to_gurobi_incumbent": gap_to_reference,
    }


def run_stress_tests() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for case in stress_cases():
        print(f"\nCASE {case.name}")
        if case.tune_beam:
            print("  tuning beam search...")
            beam_params, beam_result = tune_beam_search(case.model, default_parameter_grid())
        else:
            print("  running fixed beam search...")
            beam_params = BeamSearchParameters(
                beam_width=20,
                keep_per_level=20,
                candidate_cranes_per_task=None,
                objective_lookahead_weight=0.25,
                ordered_zone_seed_limit=6,
            )
            beam_result = solve_beam_search(case.model, parameters=beam_params)
        beam_failures = validation_failures(case.model, beam_result)
        print(
            "  beam "
            f"obj={beam_result.objective_value:.4f} "
            f"runtime={beam_result.runtime_seconds:.4f}s "
            f"unfinished={sum(task.container_count for task in beam_result.unscheduled_tasks):.2f} "
            f"failures={len(beam_failures)}"
        )

        gurobi_result: ScheduleResult | None = None
        if case.compare_gurobi:
            print("  running Gurobi reference...")
            started = time.perf_counter()
            gurobi_result = solve_continuous_event_model(
                case.model,
                time_limit_seconds=case.gurobi_time_limit,
                mip_gap=0,
                output_flag=0,
                warm_start=True,
                stagnation_time_seconds=None,
            )
            elapsed = time.perf_counter() - started
            gurobi_failures = validation_failures(case.model, gurobi_result)
            print(
                "  gurobi "
                f"status={gurobi_result.status} obj={gurobi_result.objective_value:.4f} "
                f"gap={gurobi_result.mip_gap} runtime={elapsed:.4f}s "
                f"failures={len(gurobi_failures)}"
            )
            rows.append(result_row(case, "gurobi", gurobi_result, gurobi_failures))

        rows.append(result_row(case, "beam_search", beam_result, beam_failures, beam_params, gurobi_result))
    return rows


def write_rows(rows: list[dict[str, object]], path: Path = OUTPUT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    rows = run_stress_tests()
    write_rows(rows)
    print(f"\nWrote {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
