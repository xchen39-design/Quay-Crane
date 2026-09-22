from __future__ import annotations

from experiments.paired_recovery import (
    _adaptive_beam_recovery,
    _beam_parameters_for,
    _build_random_instance,
    _disruption_models,
    _travel_deadline_repair,
)
from experiments._recovery_methods import _simple_repair


def test_travel_deadline_repair_dominates_workload_seed() -> None:
    model = _build_random_instance(0)
    simple_obj, _, _, simple_violations = _simple_repair(model)
    local_obj, _, _, local_violations, runtime = _travel_deadline_repair(model)

    assert local_obj <= simple_obj + 1e-7
    assert simple_violations == 0
    assert local_violations == 0
    assert runtime >= 0.0


def test_travel_deadline_repair_is_deterministic_in_objective() -> None:
    model = _build_random_instance(1)
    first = _travel_deadline_repair(model)
    second = _travel_deadline_repair(model)

    assert first[:4] == second[:4]


def test_large_fast_recovery_keeps_a_zone_seed() -> None:
    base = _build_random_instance(20)
    residual = next(
        model
        for disruption, model, _ in _disruption_models(20, base)
        if disruption == "typhoon_risk"
    )
    parameters = _beam_parameters_for(residual)
    result = _adaptive_beam_recovery(residual)

    assert parameters.ordered_zone_seed_limit == 0
    assert sum(task.container_count for task in result.unscheduled_tasks) <= 1e-7


def test_medium_large_fast_recovery_avoids_expensive_seed_enumeration() -> None:
    base = _build_random_instance(18)
    residual = next(
        model
        for disruption, model, _ in _disruption_models(18, base)
        if disruption == "crane_failure"
    )

    assert sum(ship.hold_count for ship in residual.ships) == 65
    assert _beam_parameters_for(residual).ordered_zone_seed_limit == 0
