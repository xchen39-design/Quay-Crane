"""Canonical publication methods; all returned schedules use the common validator."""
from dataclasses import replace
import time

from quay_crane.model.solution import ScheduleResult
from quay_crane.model.tasks import positive_tasks
from quay_crane.solvers.beam import BeamSearchParameters, solve_beam_search
from quay_crane.solvers.annealing import SimulatedAnnealingParameters, solve_simulated_annealing
from quay_crane.validation import validate_event_solution
from experiments.paired_recovery import _beam_initial_state
from experiments.heterogeneous_productivity import solve_matched_rates
from experiments._recovery_methods import _ordered_state_from_cuts, _zones_from_state, _simulate_rate_aware

VERSION = "canonical-2026-09-21-v1"
BEAM = BeamSearchParameters(beam_width=20, keep_per_level=20,
    objective_lookahead_weight=.25, ordered_zone_seed_limit=6)

def checked(model, result, *, relaxed=False):
    messages = validate_event_solution(model, result, tolerance=1e-5,
                                      enforce_ordered_zones=not relaxed)
    failures = [m for m in messages if m.startswith("FAIL")]
    if failures:
        raise ValueError("; ".join(failures))
    return result

def core_sa(model, seed=42):
    n = len(positive_tasks(model))
    steps, restarts, t0, tf, orientations = ((500, 3, 500., 1., 5) if n <= 30 else
        (800, 2, 1000., .5, 4) if n <= 90 else (250, 1, 1000., .5, 3))
    return SimulatedAnnealingParameters(steps=steps, restarts=restarts,
        initial_temperature=t0, final_temperature=tf, random_seed=seed,
        max_orientation_enumeration_cranes=orientations)

def hybrid(model, seed):
    start = time.perf_counter()
    beam_params = BeamSearchParameters(beam_width=13, keep_per_level=13,
        objective_lookahead_weight=.25, ordered_zone_seed_limit=12)
    beam = checked(model, solve_beam_search(model, parameters=beam_params))
    params = SimulatedAnnealingParameters(steps=800, restarts=1,
        initial_temperature=1000., final_temperature=.5, random_seed=seed,
        max_orientation_enumeration_cranes=6,
        initial_states=(_beam_initial_state(model, beam),))
    sa = solve_simulated_annealing(model, parameters=params)
    sa_valid = sa.objective_value is not None and not any(
        message.startswith('FAIL') for message in validate_event_solution(model, sa, tolerance=1e-5)
    )
    best = sa if sa_valid and sa.objective_value + 1e-7 < beam.objective_value else beam
    return replace(best, runtime_seconds=time.perf_counter()-start)

def local_repair(model, proposals=2000):
    start = time.perf_counter()
    results = [solve_matched_rates(model, model.crane_productivity, seed=s,
                                   proposals=proposals) for s in range(5)]
    best = checked(model, min(results, key=lambda r: r.objective_value))
    return replace(best, runtime_seconds=time.perf_counter()-start)

def simple_repair(model):
    start = time.perf_counter()
    tasks = sorted(positive_tasks(model), key=lambda t: (t.position, t.task_id))
    total = sum(t.container_count for t in tasks)
    cuts, acc, target = [], 0., 1
    for index, task in enumerate(tasks, 1):
        acc += task.container_count
        if target < model.cranes and acc >= total * target / model.cranes:
            cuts.append(index)
            target += 1
    state = _ordered_state_from_cuts(len(tasks), model.cranes, tuple(cuts))
    zones = _zones_from_state(model, state)
    objective, _, _, _, scheduled = _simulate_rate_aware(model, zones, model.crane_productivity)
    done = {s.task.hold: s.completed_containers for s in scheduled}
    residual = tuple(replace(t, container_count=t.container_count-done.get(t.hold, 0.))
        for t in tasks if t.container_count-done.get(t.hold, 0.) > 1e-7)
    departures = {s.name: s.latest_departure_time if any(t.ship_name == s.name for t in residual)
        else max([s.arrival_time+s.minimum_berth_time] + [t.finish for t in scheduled if t.task.ship_name == s.name])
        for s in model.ships}
    result = ScheduleResult("SIMPLE_REPAIR", objective, None, None, 0., None,
                            departures, scheduled, residual)
    checked(model, result)
    return replace(result, runtime_seconds=time.perf_counter()-start)
