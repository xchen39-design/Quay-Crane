from __future__ import annotations

from collections.abc import Callable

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


def build_base_model(**overrides: object) -> CraneAllocationModel:
    data = {
        "ships": (
            Ship(
                "V1",
                (1.0, 0.5),
                cost=1.0,
                arrival_time=2.0,
                max_berth_time=3.0,
                hold_container_counts=(10, 5),
            ),
        ),
        "cranes": 2,
        "horizon": 8.0,
        "hold_positions": {("V1", 1): 2.0, ("V1", 2): 4.0},
        "quay_length": 10.0,
        "initial_crane_positions": {1: 1.0, 2: 6.0},
        "safe_distance": 1.0,
        "crane_travel_speed": 2.0,
    }
    data.update(overrides)
    return CraneAllocationModel.from_ships(**data)


def test_latest_departure_is_arrival_plus_max_stay() -> None:
    ship = Ship(
        "V1",
        (1.0,),
        cost=1.0,
        arrival_time=4.0,
        scheduled_departure_time=4.5,
        max_berth_time=3.0,
        hold_container_counts=(10,),
    )
    assert ship.latest_departure_time == 7.0
    print("PASS latest departure uses arrival plus max stay")


def test_summary_matches_current_logic() -> None:
    model = build_base_model()
    summary = model.summary()
    assert summary["parameters"]["L_i"] == {"V1": 5.0}
    assert summary["sets"]["service_time"] == {"V1": "[2.0, 5.0]"}
    assert summary["parameters"]["alpha"] == 100.0
    assert summary["parameters"]["beta"] == 10_000.0
    assert "unfinished-container penalty cost" in summary["objective"]
    assert "Ship arrival/max-stay schedule is treated as a fixed external input" in " ".join(summary["constraints"])
    print("PASS summary matches max-stay and penalty objective logic")


def test_overlapping_positions_are_not_an_extra_deadline() -> None:
    model = CraneAllocationModel.from_ships(
        ships=(
            Ship("V1", (0.5,), cost=1.0, arrival_time=0.0, max_berth_time=3.0, hold_container_counts=(5,)),
            Ship("V2", (0.5,), cost=1.0, arrival_time=1.0, max_berth_time=3.0, hold_container_counts=(5,)),
        ),
        cranes=1,
        horizon=5.0,
        hold_positions={("V1", 1): 1.0, ("V2", 1): 1.0},
        quay_length=10.0,
        initial_crane_positions={1: 1.0},
    )
    assert model.latest_departure_time == {"V1": 3.0, "V2": 4.0}
    print("PASS overlapping positions do not create a model-only arrival deadline")


def test_input_guards() -> None:
    expect_value_error(
        "missing max stay",
        lambda: build_base_model(
            ships=(Ship("V1", (1.0,), cost=1.0, arrival_time=0.0, hold_container_counts=(10,)),),
            hold_positions={("V1", 1): 1.0},
            initial_crane_positions={1: 1.0, 2: 6.0},
        ),
        "max_berth_time",
    )
    expect_value_error(
        "zero beta",
        lambda: build_base_model(objective_time_coefficient=100.0, objective_penalty_coefficient=0.0),
        "positive",
    )
    expect_value_error(
        "position outside quay",
        lambda: build_base_model(hold_positions={("V1", 1): 2.0, ("V1", 2): 11.0}),
        "hold positions",
    )
    expect_value_error(
        "initial safe distance",
        lambda: build_base_model(initial_crane_positions={1: 1.0, 2: 1.5}),
        "safe distance",
    )


def main() -> int:
    test_latest_departure_is_arrival_plus_max_stay()
    test_summary_matches_current_logic()
    test_overlapping_positions_are_not_an_extra_deadline()
    test_input_guards()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
