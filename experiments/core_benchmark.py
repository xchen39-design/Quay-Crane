"""Main exact, Beam Search, and Simulated Annealing benchmark."""

from __future__ import annotations

import csv
import os
import time
from pathlib import Path

# Safety switch for the two large/extreme instances (I11 penalty_dominant, I12 extreme_5x35).
# These build very large MILP models and may consume their full time budget or strain memory.
# Default: attempt them. To skip exact Gurobi on these two (heuristics still run), launch with:
#     SKIP_EXTREME_GUROBI=1 python3 -m experiments.core_benchmark
ATTEMPT_EXTREME_GUROBI = os.environ.get("SKIP_EXTREME_GUROBI", "0") != "1"

from quay_crane.solvers.beam import (
    BeamSearchParameters,
    solve_beam_search,
)
from experiments._synthetic_cases import build_synthetic_case
from quay_crane.model.config import load_instance_from_config
from quay_crane.solvers.annealing import (
    SimulatedAnnealingParameters,
    solve_simulated_annealing,
)
from quay_crane.solvers.exact import solve_continuous_event_model
from quay_crane.validation import validate_event_solution
from quay_crane.model.solution import ScheduleResult
from experiments._benchmark_cases import StressCase, build_case


OUTPUT_PATH = Path("runs/core_benchmark/solver_comparison.csv")


def comparison_cases() -> tuple[StressCase, ...]:
    medium = load_instance_from_config(Path("configs/benchmarks/medium_instance.json")).model
    cases = (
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
            tune_beam=False,
        ),
        StressCase(
            "small_exact_2x6",
            build_synthetic_case(
                name="small_exact_2x6",
                ship_count=2,
                holds_per_ship=6,
                cranes=3,
                quay_length=20,
                horizon=16,
                max_stay=8,
            ),
            compare_gurobi=True,
            gurobi_time_limit=1800.0,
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
            tune_beam=False,
        ),
        StressCase(
            "staggered_arrivals_3x6",
            build_case(
                name="staggered_arrivals_3x6",
                ship_count=3,
                holds_per_ship=6,
                cranes=3,
                quay_length=30,
                horizon=18,
                max_stay=7,
                arrival_gap=2.0,
            ),
            compare_gurobi=True,
            gurobi_time_limit=1800.0,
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
            gurobi_time_limit=1800.0,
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
            gurobi_time_limit=1800.0,
        ),
        StressCase(
            "large_safe_distance",
            build_case(
                name="large_safe_distance",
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
            gurobi_time_limit=1800.0,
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
            compare_gurobi=True,
            gurobi_time_limit=1800.0,
        ),
        StressCase("medium_benchmark", medium, compare_gurobi=True, gurobi_time_limit=1800.0),
        StressCase(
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
            compare_gurobi=True,
            gurobi_time_limit=1800.0,
        ),
        StressCase(
            "extreme_5x35_beam_sa_only",
            build_case(
                name="extreme_5x35_beam_sa_only",
                ship_count=5,
                holds_per_ship=35,
                cranes=7,
                quay_length=220,
                horizon=80,
                max_stay=28,
                arrival_gap=1.5,
                position_gap=1.2,
            ),
            compare_gurobi=ATTEMPT_EXTREME_GUROBI,
            gurobi_time_limit=3600.0,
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
            compare_gurobi=ATTEMPT_EXTREME_GUROBI,
            gurobi_time_limit=3600.0,
            tune_beam=False,
        ),
    )
    order = (
        "tiny_exact_baseline",
        "small_exact_2x6",
        "tight_but_feasible",
        "staggered_arrivals_3x6",
        "forced_unfinished_penalty",
        "slow_crane_travel",
        "large_safe_distance",
        "medium_dense_3x20",
        "medium_benchmark",
        "large_3x27",
        "penalty_dominant_extreme",
        "extreme_5x35_beam_sa_only",
    )
    by_name = {case.name: case for case in cases}
    return tuple(by_name[name] for name in order)


def validation_failures(result: ScheduleResult, case: StressCase) -> list[str]:
    return [
        message
        for message in validate_event_solution(case.model, result, tolerance=1e-5)
        if message.startswith("FAIL")
    ]


def row(
    case: StressCase,
    solver: str,
    result: ScheduleResult,
    failures: list[str],
    reference: ScheduleResult | None = None,
    params: object | None = None,
) -> dict[str, object]:
    gap_to_gurobi = ""
    if (
        reference is not None
        and reference.objective_value is not None
        and result.objective_value is not None
        and abs(reference.objective_value) > 1e-12
    ):
        gap_to_gurobi = (result.objective_value - reference.objective_value) / abs(reference.objective_value)
    return {
        "case": case.name,
        "solver": solver,
        "status": result.status,
        "objective": result.objective_value,
        "bound": result.objective_bound,
        "mip_gap": result.mip_gap,
        "runtime_seconds": result.runtime_seconds,
        "unfinished_containers": sum(task.container_count for task in result.unscheduled_tasks),
        "validation_failures": " | ".join(failures),
        "gap_to_gurobi_incumbent": gap_to_gurobi,
        "parameters": "" if params is None else repr(params),
    }


def run_comparison() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    cases = comparison_cases()
    total = len(cases)
    for index, case in enumerate(cases, start=1):
        mark = len(rows)  # roll-back point if this case fails
        task_count = sum(ship.hold_count for ship in case.model.ships)
        print(
            f"\n[{time.strftime('%H:%M:%S')}] CASE {index}/{total} {case.name} (tasks={task_count})",
            flush=True,
        )
        try:
            _run_single_case(case, task_count, rows)
        except Exception as exc:  # keep the overnight batch alive on any failure
            del rows[mark:]  # drop partial rows so saved CSV only has complete cases
            print(
                f"  !! CASE {case.name} FAILED ({type(exc).__name__}: {exc}); "
                f"skipping and continuing.",
                flush=True,
            )
        # Incremental save: after every case, so a later crash never loses earlier work.
        if rows:
            write_rows(rows)
            print(f"  [saved {len(rows)} rows -> {OUTPUT_PATH}]", flush=True)
    return rows


def _run_single_case(case: StressCase, task_count: int, rows: list[dict[str, object]]) -> None:
    gurobi_result: ScheduleResult | None = None
    if case.compare_gurobi:
        print("  running Gurobi...", flush=True)
        started = time.perf_counter()
        try:
            raw = solve_continuous_event_model(
                case.model,
                time_limit_seconds=case.gurobi_time_limit,
                mip_gap=0,
                output_flag=0,
                warm_start=True,
                stagnation_time_seconds=None,
                log_path=Path(f"runs/core_benchmark/gurobi_logs/{case.name}.log"),
            )
            gurobi_result = ScheduleResult(
                status=raw.status,
                objective_value=raw.objective_value,
                objective_bound=raw.objective_bound,
                mip_gap=raw.mip_gap,
                runtime_seconds=time.perf_counter() - started,
                node_count=raw.node_count,
                departure_times=raw.departure_times,
                tasks=raw.tasks,
                unscheduled_tasks=raw.unscheduled_tasks,
                termination_reason=raw.termination_reason,
            )
            failures = validation_failures(gurobi_result, case)
            print(
                f"  gurobi obj={gurobi_result.objective_value:.4f} "
                f"time={gurobi_result.runtime_seconds:.4f}s failures={len(failures)}",
                flush=True,
            )
            rows.append(row(case, "gurobi", gurobi_result, failures))
        except Exception as exc:  # Gurobi-only failure (e.g. memory on huge models)
            gurobi_result = None
            print(
                f"  !! Gurobi FAILED on {case.name} ({type(exc).__name__}: {exc}); "
                f"continuing with heuristics only.",
                flush=True,
            )

    print("  running beam search...", flush=True)
    beam_params = BeamSearchParameters(
        beam_width=20,
        keep_per_level=20,
        candidate_cranes_per_task=None,
        objective_lookahead_weight=0.25,
        ordered_zone_seed_limit=6,
    )
    beam_result = solve_beam_search(case.model, parameters=beam_params)
    failures = validation_failures(beam_result, case)
    print(
        f"  beam obj={beam_result.objective_value:.4f} "
        f"time={beam_result.runtime_seconds:.4f}s failures={len(failures)}"
        ,
        flush=True,
    )
    rows.append(row(case, "beam_search", beam_result, failures, gurobi_result, beam_params))

    print("  running simulated annealing...", flush=True)
    if task_count <= 30:
        sa_params = SimulatedAnnealingParameters(
            steps=500,
            restarts=3,
            initial_temperature=500.0,
            final_temperature=1.0,
            random_seed=42,
            max_orientation_enumeration_cranes=5,
        )
    elif task_count <= 90:
        sa_params = SimulatedAnnealingParameters(
            steps=800,
            restarts=2,
            initial_temperature=1_000.0,
            final_temperature=0.5,
            max_orientation_enumeration_cranes=4,
        )
    else:
        sa_params = SimulatedAnnealingParameters(
            steps=250,
            restarts=1,
            initial_temperature=1_000.0,
            final_temperature=0.5,
            max_orientation_enumeration_cranes=3,
        )
    sa_result = solve_simulated_annealing(case.model, parameters=sa_params)
    failures = validation_failures(sa_result, case)
    objective_text = "None" if sa_result.objective_value is None else f"{sa_result.objective_value:.4f}"
    print(
        f"  sa obj={objective_text} time={sa_result.runtime_seconds:.4f}s failures={len(failures)}",
        flush=True,
    )
    rows.append(row(case, "simulated_annealing", sa_result, failures, gurobi_result, sa_params))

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
