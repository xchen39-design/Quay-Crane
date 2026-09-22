from __future__ import annotations

from quay_crane.solvers.exact import solve_continuous_event_model, validate_event_solution
from quay_crane.model.problem import CraneAllocationModel, Ship


def solve(model: CraneAllocationModel):
    result = solve_continuous_event_model(
        model,
        output_flag=0,
        warm_start=True,
        stagnation_time_seconds=None,
    )
    failures = [message for message in validate_event_solution(model, result) if message.startswith("FAIL")]
    if failures:
        raise AssertionError("; ".join(failures))
    return result


def test_max_stay_overrides_legacy_scheduled_departure() -> None:
    model = CraneAllocationModel.from_ships(
        ships=(
            Ship(
                "V1",
                (1.0,),
                cost=1.0,
                arrival_time=0.0,
                scheduled_departure_time=0.5,
                max_berth_time=2.0,
                hold_container_counts=(10,),
            ),
        ),
        cranes=1,
        horizon=2.0,
        hold_positions={("V1", 1): 1.0},
        quay_length=10.0,
        initial_crane_positions={1: 1.0},
    )
    result = solve(model)
    assert abs(result.departure_times["V1"] - 1.0) <= 1e-6
    assert sum(task.completed_containers for task in result.tasks) == 10.0
    print("PASS Gurobi uses max stay, not legacy scheduled departure")


def test_next_arrival_is_not_previous_ship_deadline() -> None:
    model = CraneAllocationModel.from_ships(
        ships=(
            Ship("V1", (1.5,), cost=1.0, arrival_time=0.0, max_berth_time=2.0, hold_container_counts=(15,)),
            Ship("V2", (0.5,), cost=1.0, arrival_time=1.0, max_berth_time=2.0, hold_container_counts=(5,)),
        ),
        cranes=1,
        horizon=3.0,
        hold_positions={("V1", 1): 1.0, ("V2", 1): 10.0},
        quay_length=20.0,
        initial_crane_positions={1: 1.0},
    )
    result = solve(model)
    assert result.departure_times["V1"] > 1.0 + 1e-6
    print("PASS Gurobi does not use next arrival as previous ship deadline")


def test_objective_matches_model_formula_with_partial_completion() -> None:
    model = CraneAllocationModel.from_ships(
        ships=(
            Ship("V1", (1.0,), cost=1.0, arrival_time=0.0, max_berth_time=0.5, hold_container_counts=(10,)),
        ),
        cranes=1,
        horizon=1.0,
        hold_positions={("V1", 1): 1.0},
        quay_length=10.0,
        initial_crane_positions={1: 1.0},
        objective_time_coefficient=100.0,
        objective_penalty_coefficient=10_000.0,
    )
    result = solve(model)
    unfinished = sum(task.container_count for task in result.unscheduled_tasks)
    expected = 100.0 * result.departure_times["V1"] + 10_000.0 * unfinished
    assert abs(result.objective_value - expected) <= 1e-6
    assert abs(unfinished - 5.0) <= 1e-6
    print("PASS Gurobi objective matches model formula with partial completion")


def main() -> int:
    test_max_stay_overrides_legacy_scheduled_departure()
    test_next_arrival_is_not_previous_ship_deadline()
    test_objective_matches_model_formula_with_partial_completion()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
