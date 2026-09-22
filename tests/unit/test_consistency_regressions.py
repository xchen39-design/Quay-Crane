from __future__ import annotations

import random
from dataclasses import replace

import experiments.paired_recovery as paired
from experiments._benchmark_cases import build_case
from quay_crane.model.problem import CraneAllocationModel, Ship
from quay_crane.model.solution import ScheduleResult, ScheduledEventTask
from quay_crane.model.tasks import positive_tasks
from quay_crane.recovery.workflow import DigitalTwinDecision, build_residual_config
from quay_crane.solvers.annealing import (
    SimulatedAnnealingParameters,
    _seed_states,
    _state_has_ordered_safety,
)
from quay_crane.solvers.beam import (
    BeamSearchParameters,
    _simulate_zone_orders,
    solve_beam_search,
)
from quay_crane.validation import validate_event_solution


def _small_model(*, rates: dict[int, float] | None = None) -> CraneAllocationModel:
    return build_case(
        name="regression",
        ship_count=1,
        holds_per_ship=4,
        cranes=2,
        quay_length=10,
        horizon=6,
        max_stay=4,
        productivity=10,
    ) if rates is None else replace(
        build_case(
            name="regression",
            ship_count=1,
            holds_per_ship=4,
            cranes=2,
            quay_length=10,
            horizon=6,
            max_stay=4,
            productivity=10,
        ),
        crane_productivities=rates,
    )


def test_sa_every_restart_seed_is_feasible_and_monotone() -> None:
    model = _small_model()
    tasks = tuple(sorted(positive_tasks(model), key=lambda task: (task.position, task.task_id)))
    params = SimulatedAnnealingParameters(
        steps=5,
        restarts=6,
        initial_states=((1, 0, 1, 0),),  # deliberately reversed/nonmonotone input
    )
    seeds = _seed_states(model, tasks, model.cranes, params, random.Random(7))

    assert seeds
    assert all(tuple(sorted(seed)) == seed for seed in seeds)
    assert all(_state_has_ordered_safety(model, tasks, seed) for seed in seeds)


def test_beam_is_deterministic() -> None:
    model = _small_model()
    params = BeamSearchParameters(
        beam_width=8,
        keep_per_level=8,
        objective_lookahead_weight=0.25,
        ordered_zone_seed_limit=2,
    )
    first = solve_beam_search(model, parameters=params)
    second = solve_beam_search(model, parameters=params)

    signature = lambda result: (
        result.objective_value,
        result.departure_times,
        tuple((item.task.hold, item.crane, item.start, item.finish) for item in result.tasks),
    )
    assert signature(first) == signature(second)


def test_assigned_crane_rate_controls_duration_and_partial_completion() -> None:
    model = _small_model(rates={1: 5.0, 2: 20.0})
    task = positive_tasks(model)[0]
    slow = _simulate_zone_orders(model, {1: (task,), 2: ()}, skipped=(), runtime_seconds=0.0)
    fast = _simulate_zone_orders(model, {1: (), 2: (task,)}, skipped=(), runtime_seconds=0.0)

    assert slow.tasks[0].work_duration == slow.tasks[0].completed_containers / 5.0
    assert fast.tasks[0].work_duration == fast.tasks[0].completed_containers / 20.0
    assert fast.tasks[0].work_duration < slow.tasks[0].work_duration


def test_proposed_beam_effort_never_calls_local_comparator(monkeypatch) -> None:
    model = build_case(
        name="comparator_independence",
        ship_count=5,
        holds_per_ship=15,
        cranes=5,
        quay_length=120,
        horizon=40,
        max_stay=16,
    )
    task = positive_tasks(model)[0]
    dummy = ScheduleResult(
        status="BEAM_FEASIBLE",
        objective_value=10_000.0,
        objective_bound=None,
        mip_gap=None,
        runtime_seconds=0.0,
        node_count=1.0,
        departure_times={ship.name: ship.latest_departure_time for ship in model.ships},
        tasks=(),
        unscheduled_tasks=(task,),
    )
    calls: list[int] = []

    def fake_beam(_model, *, parameters):
        calls.append(parameters.ordered_zone_seed_limit)
        return dummy

    monkeypatch.setattr(paired, "solve_beam_search", fake_beam)
    monkeypatch.setattr(
        paired,
        "_travel_deadline_repair",
        lambda _model: (_ for _ in ()).throw(AssertionError("comparator was consulted")),
    )

    paired._adaptive_beam_recovery(model)
    assert calls == [0, 1]


def test_residual_state_uses_absolute_times_and_preserves_terminal_residual() -> None:
    base = {
        "name": "rolling",
        "horizon": 8,
        "cranes": 1,
        "quay_length": 5,
        "safe_distance": 0,
        "crane_travel_speed": 10,
        "crane_productivity": 10,
        "initial_crane_positions": {"1": 1},
        "ships": [{
            "name": "V1",
            "arrival_time": 0,
            "minimum_berth_time": 0,
            "max_berth_time": 8,
            "hold_container_counts": [10],
            "hold_positions": [1],
        }],
    }
    prior = {
        "tasks": [{
            "crane": 1,
            "ship": "V1",
            "hold": 1,
            "start": 0.0,
            "finish": 1.0,
            "absolute_start": 1.0,
            "absolute_finish": 2.0,
            "position": 1.0,
            "completed_containers": 6.0,
        }],
        "unscheduled_tasks": [{"ship": "V1", "hold": 1, "remaining_containers": 4.0}],
    }

    def residual_at(event_time: float) -> int:
        decision = DigitalTwinDecision(
            reaction="rerun_with_available_cranes",
            reason="test",
            event_time=event_time,
            affected_crane=None,
            available_cranes=(1,),
        )
        residual = build_residual_config(
            base_config=base,
            result_payload=prior,
            decision=decision,
            disruption={"type": "test", "time": event_time},
        )
        return residual["ships"][0]["hold_container_counts"][0]

    assert residual_at(1.5) == 7
    assert residual_at(2.5) == 4


def test_validator_rejects_rate_initial_travel_and_workload_errors() -> None:
    model = _small_model(rates={1: 5.0, 2: 20.0})
    task = positive_tasks(model)[-1]
    invalid = ScheduleResult(
        status="TEST",
        objective_value=0.0,
        objective_bound=None,
        mip_gap=None,
        runtime_seconds=0.0,
        node_count=0.0,
        departure_times={"V1": 1.0},
        tasks=(ScheduledEventTask(
            task=task,
            crane=1,
            start=0.0,
            finish=0.1,
            completed_containers=task.container_count,
            work_duration=0.1,
        ),),
        unscheduled_tasks=(),
    )
    failures = [message for message in validate_event_solution(model, invalid) if message.startswith("FAIL")]

    assert any("workload conservation" in message for message in failures)
    assert any("processing/start/finish" in message for message in failures)
    assert any("initial travel" in message for message in failures)
    assert any("objective mismatch" in message for message in failures)
