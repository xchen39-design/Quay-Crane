"""Matched crane-retention diagnostic for the September 2026 review.

Both policies receive the same physical rate realization and 2,000 proposals.
Removing a crane changes neither the rates nor positions of surviving cranes.
The result validator checks the returned records independently of simulation.
Run: python3 -m experiments.heterogeneous_productivity
"""

from __future__ import annotations

import csv
import json
import math
import random
import time
from dataclasses import replace
from pathlib import Path

from experiments._recovery_methods import (
    FAST_BEAM_PARAMS,
    NOMINAL_RATE,
    _canonical_I8,
    _clone_without_crane,
    _ordered_state_from_cuts,
    _respects_ordered_zone_safety,
    _simulate_rate_aware,
    _zones_from_state,
)
from quay_crane.model.problem import CraneAllocationModel
from quay_crane.model.solution import ScheduleResult
from quay_crane.model.tasks import initial_positions, positive_tasks, ship_by_name
from quay_crane.solvers.beam import solve_beam_search
from quay_crane.validation import validate_event_solution


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs" / "heterogeneous_productivity"
PROPOSALS = 2_000


def remove_crane_with_rates(model, rates, removed):
    """Preserve physical crane identity when the model renumbers survivors."""
    survivors = [crane for crane in model.crane_set if crane != removed]
    reduced = _clone_without_crane(model, removed)
    return reduced, {i + 1: rates[crane] for i, crane in enumerate(survivors)}


def validate_observed_rates(model, result, rates, tolerance=1e-5):
    """Common checks plus independent rate, reach, and workload accounting."""
    rate_model = replace(model, crane_productivities=dict(rates))
    failures = [s for s in validate_event_solution(rate_model, result, tolerance=tolerance)
                if s.startswith("FAIL")]
    inputs = {task.hold: task for task in positive_tasks(model)}
    ships = ship_by_name(model)
    starts = initial_positions(model)
    processed = {hold: 0.0 for hold in inputs}
    remaining = {hold: 0.0 for hold in inputs}
    seen = set()
    for item in result.tasks:
        if item.task.hold in seen:
            failures.append("FAIL: multiple assignments to one hold")
        seen.add(item.task.hold)
        if item.task.hold not in inputs or item.crane not in starts:
            failures.append("FAIL: unknown task or crane")
            continue
        rate = rates.get(item.crane, 0.0)
        values = (item.start, item.finish, item.completed_containers, rate)
        if not all(math.isfinite(value) for value in values) or rate <= 0:
            failures.append("FAIL: invalid rate or schedule value")
            continue
        if abs(item.finish - item.start - item.completed_containers / rate) > tolerance:
            failures.append("FAIL: observed-rate duration")
        earliest = max(ships[item.task.ship_name].arrival_time,
                       abs(item.task.position - starts[item.crane]) / model.crane_travel_speed)
        if item.start < earliest - tolerance:
            failures.append("FAIL: arrival or initial crane reach")
        if item.completed_containers <= 0 or item.completed_containers > inputs[item.task.hold].container_count + tolerance:
            failures.append("FAIL: processed quantity bounds")
        processed[item.task.hold] += item.completed_containers
    for task in result.unscheduled_tasks:
        if task.hold not in inputs or task.container_count < -tolerance:
            failures.append("FAIL: invalid unfinished workload")
        else:
            remaining[task.hold] += task.container_count
    for hold, task in inputs.items():
        if abs(processed[hold] + remaining[hold] - task.container_count) > tolerance:
            failures.append("FAIL: workload conservation")
    if set(result.departure_times) != set(ships):
        failures.append("FAIL: incomplete vessel departure coverage")
    return tuple(failures)


def solve_matched_rates(model, rates, seed=0, proposals=PROPOSALS):
    """Cut-point search with fixed proposal budget and returned task records."""
    started = time.perf_counter()
    tasks = sorted(positive_tasks(model), key=lambda task: (task.position, task.task_id))
    n, k = len(tasks), len(model.crane_set)
    if not k or set(rates) != set(model.crane_set) or any(r <= 0 for r in rates.values()):
        raise ValueError("Available cranes require complete positive rate inputs")

    def evaluate(cuts):
        zones = _zones_from_state(model, _ordered_state_from_cuts(n, k, cuts))
        if not _respects_ordered_zone_safety(model, zones):
            return None
        return _simulate_rate_aware(model, zones, rates)

    cuts = tuple(round(n * i / k) for i in range(1, k))
    best = evaluate(cuts)
    if best is None:
        # Empty zones are permitted: all tasks on one crane is a valid fallback.
        cuts = tuple(0 for _ in range(k - 1))
        best = evaluate(cuts)
    assert best is not None
    rng = random.Random(4242 + seed)
    step = max(1, n // (2 * k))
    for _ in range(proposals if k > 1 else 0):
        trial = list(cuts)
        index = rng.randrange(len(trial))
        trial[index] = max(0, min(n, trial[index] + rng.randint(-step, step)))
        trial.sort()
        candidate = evaluate(tuple(trial))
        if candidate is not None and candidate[0] < best[0]:
            best, cuts = candidate, tuple(trial)

    scheduled = best[4]
    completed = {item.task.hold: item.completed_containers for item in scheduled}
    unfinished = tuple(replace(task, container_count=task.container_count - completed.get(task.hold, 0.0))
                       for task in tasks if task.container_count - completed.get(task.hold, 0.0) > 1e-7)
    departures = {}
    for ship in model.ships:
        if any(task.ship_name == ship.name for task in unfinished):
            departures[ship.name] = ship.latest_departure_time
        else:
            departures[ship.name] = max([ship.arrival_time + ship.minimum_berth_time]
                                       + [item.finish for item in scheduled if item.task.ship_name == ship.name])
    result = ScheduleResult("HEURISTIC", best[0], None, None, time.perf_counter() - started,
                            None, departures, scheduled, unfinished)
    failures = validate_observed_rates(model, result, rates)
    if failures:
        raise ValueError(f"Returned schedule failed validation: {failures}")
    return result


def run():
    model = _canonical_I8()
    rows = []
    for severity in (0.1, 0.2, 0.3):
        for seed in range(5):
            rng = random.Random(1000 + seed + int(severity * 100))
            slow = rng.choice(list(model.crane_set))
            rates = {crane: NOMINAL_RATE * (1 + rng.uniform(-severity, severity))
                     for crane in model.crane_set}
            rates[slow] = NOMINAL_RATE * (1 - severity)
            removed, surviving_rates = remove_crane_with_rates(model, rates, slow)
            policies = (
                ("nominal_rate_plan", model, rates, solve_beam_search(model, parameters=FAST_BEAM_PARAMS)),
                ("remove_crane", removed, surviving_rates, solve_matched_rates(removed, surviving_rates, seed)),
                ("retain_crane", model, rates, solve_matched_rates(model, rates, seed)),
            )
            for policy, state, observed, result in policies:
                failures = validate_observed_rates(state, result, observed)
                offset = state.objective_time_coefficient * sum(ship.arrival_time for ship in state.ships)
                rows.append({
                    "instance": "I8", "severity": severity, "seed": seed,
                    "policy": policy, "removed_or_degraded_crane": slow,
                    "physical_rates_json": json.dumps(rates, sort_keys=True),
                    "policy_rates_json": json.dumps(observed, sort_keys=True),
                    "proposals": "" if policy == "nominal_rate_plan" else PROPOSALS,
                    "normalized_objective": "" if failures else result.objective_value - offset,
                    "summed_service_h": "" if failures else sum(result.departure_times.values()) - sum(s.arrival_time for s in state.ships),
                    "unfinished_teu": "" if failures else sum(t.container_count for t in result.unscheduled_tasks),
                    "valid": int(not failures), "validation_failure_count": len(failures),
                    "validation_messages_json": json.dumps(failures),
                    "runtime_s": result.runtime_seconds,
                })
            print(f"I8 severity={severity:.1f} seed={seed}: checked three policies", flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "matched_productivity.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    run()
