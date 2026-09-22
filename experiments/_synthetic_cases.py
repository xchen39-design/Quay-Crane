"""Focused exact-versus-Beam benchmark."""

from __future__ import annotations

import csv
import time
from pathlib import Path

from quay_crane.solvers.beam import (
    BeamSearchParameters,
    default_parameter_grid,
    solve_beam_search,
    tune_beam_search,
)
from quay_crane.model.problem import CraneAllocationModel, Ship
from quay_crane.model.config import load_instance_from_config
from quay_crane.solvers.exact import solve_continuous_event_model, validate_event_solution
from quay_crane.model.solution import ScheduleResult


OUTPUT_PATH = Path("runs/support/exact_vs_beam.csv")


def build_synthetic_case(
    *,
    name: str,
    ship_count: int,
    holds_per_ship: int,
    cranes: int,
    quay_length: int,
    horizon: float,
    max_stay: float,
) -> CraneAllocationModel:
    ships: list[Ship] = []
    positions: dict[tuple[str, int], float] = {}
    position = 1
    for ship_index in range(ship_count):
        containers = tuple(8 + ((ship_index * 7 + hold_index * 5) % 14) for hold_index in range(holds_per_ship))
        hold_work = tuple(container / 30 for container in containers)
        ship = Ship(
            f"V{ship_index + 1}",
            hold_work,
            cost=1.0,
            arrival_time=float(ship_index),
            max_berth_time=max_stay,
            hold_container_counts=containers,
        )
        ships.append(ship)
        for hold_index in range(1, holds_per_ship + 1):
            positions[(ship.name, hold_index)] = float(position)
            position += 1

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
        safe_distance=1.0,
        crane_travel_speed=24.0,
        objective_time_coefficient=100.0,
        objective_penalty_coefficient=10_000.0,
    )


def case_suite() -> tuple[tuple[str, CraneAllocationModel, float], ...]:
    medium = load_instance_from_config(Path("configs/benchmarks/medium_instance.json")).model
    return (
        (
            "small_2x6",
            build_synthetic_case(
                name="small_2x6",
                ship_count=2,
                holds_per_ship=6,
                cranes=3,
                quay_length=20,
                horizon=16,
                max_stay=8,
            ),
            10.0,
        ),
        ("medium_benchmark", medium, 20.0),
        (
            "large_3x27",
            build_synthetic_case(
                name="large_3x27",
                ship_count=3,
                holds_per_ship=27,
                cranes=6,
                quay_length=100,
                horizon=48,
                max_stay=24,
            ),
            30.0,
        ),
    )


def result_row(
    *,
    case_name: str,
    solver: str,
    result: ScheduleResult,
    validation_failures: list[str],
    best_params: BeamSearchParameters | None = None,
    gurobi_reference: ScheduleResult | None = None,
) -> dict[str, object]:
    unfinished = sum(task.container_count for task in result.unscheduled_tasks)
    objective_gap_to_gurobi = None
    if (
        gurobi_reference is not None
        and gurobi_reference.objective_value is not None
        and result.objective_value is not None
        and abs(gurobi_reference.objective_value) > 1e-12
    ):
        objective_gap_to_gurobi = (
            (result.objective_value - gurobi_reference.objective_value)
            / abs(gurobi_reference.objective_value)
        )
    return {
        "case": case_name,
        "solver": solver,
        "status": result.status,
        "objective": result.objective_value,
        "bound": result.objective_bound,
        "mip_gap": result.mip_gap,
        "runtime_seconds": result.runtime_seconds,
        "node_count": result.node_count,
        "unfinished_containers": unfinished,
        "departures": "; ".join(f"{name}={value:.4f}" for name, value in result.departure_times.items()),
        "validation_failures": " | ".join(validation_failures),
        "beam_width": None if best_params is None else best_params.beam_width,
        "beam_candidate_cranes": None if best_params is None else best_params.candidate_cranes_per_task,
        "beam_lookahead": None if best_params is None else best_params.objective_lookahead_weight,
        "beam_ordered_zone_seed_limit": None if best_params is None else best_params.ordered_zone_seed_limit,
        "objective_gap_to_gurobi": objective_gap_to_gurobi,
    }


def run_comparison() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for case_name, model, gurobi_time_limit in case_suite():
        print(f"\nCASE {case_name}")
        print("  tuning beam search...")
        beam_params, beam_result = tune_beam_search(model, default_parameter_grid())
        beam_failures = [
            message for message in validate_event_solution(model, beam_result) if message.startswith("FAIL")
        ]
        print(
            "  beam "
            f"obj={beam_result.objective_value:.4f} runtime={beam_result.runtime_seconds:.4f}s "
            f"unfinished={sum(task.container_count for task in beam_result.unscheduled_tasks):.1f} "
            f"params={beam_params}"
        )

        print("  running Gurobi...")
        start = time.perf_counter()
        gurobi_result = solve_continuous_event_model(
            model,
            time_limit_seconds=gurobi_time_limit,
            mip_gap=0,
            output_flag=0,
            warm_start=True,
            stagnation_time_seconds=None,
        )
        gurobi_elapsed = time.perf_counter() - start
        gurobi_failures = [
            message for message in validate_event_solution(model, gurobi_result) if message.startswith("FAIL")
        ]
        print(
            "  gurobi "
            f"status={gurobi_result.status} obj={gurobi_result.objective_value:.4f} "
            f"bound={gurobi_result.objective_bound:.4f} gap={gurobi_result.mip_gap} "
            f"runtime={gurobi_elapsed:.4f}s"
        )

        rows.append(
            result_row(
                case_name=case_name,
                solver="beam_search",
                result=beam_result,
                validation_failures=beam_failures,
                best_params=beam_params,
                gurobi_reference=gurobi_result,
            )
        )
        rows.append(
            result_row(
                case_name=case_name,
                solver="gurobi",
                result=gurobi_result,
                validation_failures=gurobi_failures,
            )
        )
    return rows


def write_rows(rows: list[dict[str, object]], path: Path = OUTPUT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    rows = run_comparison()
    write_rows(rows)
    print(f"\nWrote {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
