from dataclasses import replace

from experiments.heterogeneous_productivity import (
    remove_crane_with_rates, solve_matched_rates, validate_observed_rates,
)
from experiments._recovery_methods import _canonical_I8


def test_removal_preserves_surviving_physical_rates_and_positions():
    model = _canonical_I8()
    rates = {k: 20.0 + k for k in model.crane_set}
    reduced, mapped = remove_crane_with_rates(model, rates, 3)
    assert mapped == {1: 21.0, 2: 22.0, 3: 24.0, 4: 25.0}
    assert reduced.initial_crane_positions[3] == model.initial_crane_positions[4]


def test_record_check_rejects_incorrect_observed_rate():
    model = _canonical_I8()
    rates = {k: 30.0 for k in model.crane_set}
    result = solve_matched_rates(model, rates, proposals=30)
    assert not validate_observed_rates(model, result, rates)
    changed = dict(rates)
    changed[result.tasks[0].crane] = 15.0
    assert "FAIL: observed-rate duration" in validate_observed_rates(model, result, changed)


def test_record_check_rejects_missing_work_and_duplicate_assignment():
    model = _canonical_I8()
    rates = {k: 30.0 for k in model.crane_set}
    result = solve_matched_rates(model, rates, proposals=30)
    missing = replace(result, tasks=result.tasks[1:])
    duplicate = replace(result, tasks=result.tasks + (result.tasks[0],))
    assert "FAIL: workload conservation" in validate_observed_rates(model, missing, rates)
    assert "FAIL: multiple assignments to one hold" in validate_observed_rates(model, duplicate, rates)
