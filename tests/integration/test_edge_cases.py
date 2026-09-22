from __future__ import annotations

from collections.abc import Callable

from quay_crane.solvers.exact import solve_continuous_event_model, validate_event_solution
from quay_crane.model.problem import CraneAllocationModel, Ship


def expect_value_error(label: str, builder: Callable[[], object], text: str) -> None:
    try:
        builder()
    except ValueError as exc:
        message = str(exc)
        if text not in message:
            raise AssertionError(f"{label}: expected {text!r} in {message!r}") from exc
        print(f"PASS {label}: {message}")
        return
    raise AssertionError(f"{label}: expected ValueError")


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


def one_ship_model(
    *,
    hold_work: tuple[float, ...],
    containers: tuple[int, ...],
    max_berth_time: float,
    initial_position: float = 1.0,
    hold_positions: tuple[float, ...] | None = None,
    travel_speed: float = 10.0,
    alpha: float = 100.0,
    beta: float = 10_000.0,
    crane_productivities: dict[int, float] | None = None,
) -> CraneAllocationModel:
    positions = hold_positions or tuple(float(index) for index in range(1, len(containers) + 1))
    return CraneAllocationModel.from_ships(
        ships=(
            Ship(
                "V1",
                hold_work,
                cost=1.0,
                arrival_time=0.0,
                max_berth_time=max_berth_time,
                hold_container_counts=containers,
            ),
        ),
        cranes=1,
        horizon=3.0,
        hold_positions={("V1", index): position for index, position in enumerate(positions, start=1)},
        quay_length=20.0,
        initial_crane_positions={1: initial_position},
        crane_travel_speed=travel_speed,
        objective_time_coefficient=alpha,
        objective_penalty_coefficient=beta,
        crane_productivities=crane_productivities,
    )


def test_model_input_guards() -> None:
    expect_value_error(
        "missing max stay",
        lambda: CraneAllocationModel.from_ships(
            ships=(Ship("V1", (1.0,), cost=1.0, arrival_time=0.0, hold_container_counts=(10,)),),
            cranes=1,
            horizon=2.0,
            hold_positions={("V1", 1): 1.0},
            quay_length=10.0,
            initial_crane_positions={1: 1.0},
        ),
        "max_berth_time",
    )
    expect_value_error(
        "bad alpha",
        lambda: one_ship_model(hold_work=(1.0,), containers=(10,), max_berth_time=1.0, alpha=0.0, beta=10_000.0),
        "positive",
    )
    expect_value_error(
        "position outside quay",
        lambda: CraneAllocationModel.from_ships(
            ships=(Ship("V1", (1.0,), cost=1.0, arrival_time=0.0, max_berth_time=1.0, hold_container_counts=(10,)),),
            cranes=1,
            horizon=2.0,
            hold_positions={("V1", 1): 11.0},
            quay_length=10.0,
            initial_crane_positions={1: 1.0},
        ),
        "hold positions",
    )
    expect_value_error(
        "initial safe distance",
        lambda: CraneAllocationModel.from_ships(
            ships=(Ship("V1", (1.0,), cost=1.0, arrival_time=0.0, max_berth_time=1.0, hold_container_counts=(10,)),),
            cranes=2,
            horizon=2.0,
            hold_positions={("V1", 1): 1.0},
            quay_length=10.0,
            initial_crane_positions={1: 1.0, 2: 1.5},
            safe_distance=1.0,
        ),
        "safe distance",
    )
def test_short_window_partial_completion() -> None:
    model = one_ship_model(hold_work=(1.0,), containers=(10,), max_berth_time=0.5)
    result = solve(model)
    completed = sum(task.completed_containers for task in result.tasks)
    unfinished = sum(task.container_count for task in result.unscheduled_tasks)
    assert abs(result.departure_times["V1"] - 0.5) <= 1e-6
    assert abs(completed - 5.0) <= 1e-6
    assert abs(unfinished - 5.0) <= 1e-6
    assert abs(result.objective_value - 50050.0) <= 1e-6
    print("PASS short window partial completion")


def test_exact_model_uses_assigned_crane_rate() -> None:
    model = one_ship_model(
        hold_work=(1.0,),
        containers=(10,),
        max_berth_time=1.0,
        crane_productivities={1: 5.0},
    )
    result = solve(model)
    assert abs(sum(task.completed_containers for task in result.tasks) - 5.0) <= 1e-6
    assert abs(result.tasks[0].work_duration - 1.0) <= 1e-6
    assert abs(sum(task.container_count for task in result.unscheduled_tasks) - 5.0) <= 1e-6


def test_complete_early_departure() -> None:
    model = one_ship_model(hold_work=(0.5,), containers=(10,), max_berth_time=2.0)
    result = solve(model)
    completed = sum(task.completed_containers for task in result.tasks)
    unfinished = sum(task.container_count for task in result.unscheduled_tasks)
    assert abs(result.departure_times["V1"] - 0.5) <= 1e-6
    assert abs(completed - 10.0) <= 1e-6
    assert abs(unfinished) <= 1e-6
    assert abs(result.objective_value - 50.0) <= 1e-6
    print("PASS complete early departure")


def test_travel_time_blocks_work() -> None:
    model = one_ship_model(
        hold_work=(1.0,),
        containers=(10,),
        max_berth_time=0.5,
        initial_position=10.0,
        hold_positions=(1.0,),
        travel_speed=1.0,
    )
    result = solve(model)
    completed = sum(task.completed_containers for task in result.tasks)
    unfinished = sum(task.container_count for task in result.unscheduled_tasks)
    assert abs(result.departure_times["V1"] - 0.5) <= 1e-6
    assert abs(completed) <= 1e-6
    assert abs(unfinished - 10.0) <= 1e-6
    print("PASS travel time blocks work")


def test_zero_container_hold_is_ignored() -> None:
    model = one_ship_model(hold_work=(0.0, 0.5), containers=(0, 5), max_berth_time=1.0)
    result = solve(model)
    completed = sum(task.completed_containers for task in result.tasks)
    unfinished = sum(task.container_count for task in result.unscheduled_tasks)
    assert abs(result.departure_times["V1"] - 0.6) <= 1e-6
    assert abs(completed - 5.0) <= 1e-6
    assert abs(unfinished) <= 1e-6
    print("PASS zero container hold is ignored")


def main() -> int:
    test_model_input_guards()
    test_short_window_partial_completion()
    test_complete_early_departure()
    test_travel_time_blocks_work()
    test_zero_container_hold_is_ignored()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
