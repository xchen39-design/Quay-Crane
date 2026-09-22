from __future__ import annotations

from quay_crane.solvers.exact import solve_continuous_event_model, validate_event_solution
from quay_crane.model.problem import CraneAllocationModel, Ship


def build_case(alpha: float, beta: float) -> CraneAllocationModel:
    return CraneAllocationModel.from_ships(
        ships=(
            Ship(
                "V1",
                (1.0,),
                cost=1.0,
                arrival_time=0.0,
                max_berth_time=0.5,
                hold_container_counts=(10,),
            ),
        ),
        cranes=1,
        horizon=2.0,
        hold_positions={("V1", 1): 1.0},
        quay_length=10.0,
        initial_crane_positions={1: 1.0},
        crane_travel_speed=10.0,
        objective_time_coefficient=alpha,
        objective_penalty_coefficient=beta,
    )


def main() -> int:
    for alpha, beta in ((1.0, 10.0), (10.0, 100.0), (100.0, 10_000.0), (100.0, 50_000.0)):
        model = build_case(alpha, beta)
        result = solve_continuous_event_model(
            model,
            output_flag=0,
            warm_start=True,
            stagnation_time_seconds=None,
        )
        completed = sum(task.completed_containers for task in result.tasks)
        unfinished = sum(task.container_count for task in result.unscheduled_tasks)
        departure = result.departure_times.get("V1")
        print(
            f"alpha={alpha:.2f}, beta={beta:.2f}, "
            f"objective={result.objective_value:.4f}, departure={departure:.4f}, "
            f"completed={completed:.4f}, unfinished={unfinished:.4f}"
        )
        failures = [message for message in validate_event_solution(model, result) if message.startswith("FAIL")]
        if failures:
            raise RuntimeError("; ".join(failures))

    for alpha, beta in ((0.0, 10_000.0), (100.0, 0.0)):
        try:
            build_case(alpha, beta)
        except ValueError as exc:
            print(f"degenerate coefficient check: {exc}")
        else:
            raise RuntimeError("degenerate alpha/beta pair was accepted")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
