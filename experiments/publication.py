"""Single artifact pipeline for all publication experiments.

JSONL records contain model inputs and complete final schedules, not CSV snapshots.
Each method is measured from entry through common validation. Writes are excluded.
"""
from __future__ import annotations
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import importlib.metadata
import json
import platform
import random
import subprocess
import sys
import time

from quay_crane.model.problem import CraneAllocationModel, Ship
from quay_crane.model.solution import EventTask, ScheduledEventTask, ScheduleResult
from quay_crane.model.tasks import positive_tasks
from quay_crane.solvers.beam import solve_beam_search
from quay_crane.solvers.annealing import SimulatedAnnealingParameters, solve_simulated_annealing
from quay_crane.solvers.exact import solve_continuous_event_model
from quay_crane.validation import validate_event_solution
from experiments.core_benchmark import comparison_cases
from experiments.paired_recovery import EXPERIMENT_SEED, _build_random_instance, _disruption_models, _beam_initial_state
from experiments.heterogeneous_productivity import remove_crane_with_rates, solve_matched_rates
from experiments.protocol import VERSION, BEAM, core_sa, hybrid, local_repair, simple_repair

FAMILIES = ("core", "paired", "restriction", "heterogeneous", "beam-ablation",
            "objective-sensitivity", "sa-robustness", "rolling", "local-budget")

def encode_model(model):
    data = asdict(model)
    for key in ("hold_positions", "delta_upper_bounds"):
        data[key] = None if data[key] is None else [[list(k), v] for k,v in data[key].items()]
    return data

def decode_model(data):
    data = dict(data)
    data["ships"] = tuple(Ship(**{**s, "hold_work": tuple(s["hold_work"]),
        "hold_container_counts": None if s["hold_container_counts"] is None else tuple(s["hold_container_counts"])}) for s in data["ships"])
    for key in ("hold_positions", "delta_upper_bounds"):
        data[key] = None if data[key] is None else {tuple(k): v for k,v in data[key]}
    for key in ("initial_crane_positions", "crane_productivities"):
        data[key] = None if data[key] is None else {int(k): v for k,v in data[key].items()}
    return CraneAllocationModel(**data)

def decode_result(data):
    def task(t):
        return EventTask(**{**t, "hold": tuple(t["hold"])})
    data = dict(data)
    data["tasks"] = tuple(ScheduledEventTask(**{**s, "task": task(s["task"])}) for s in data["tasks"])
    data["unscheduled_tasks"] = tuple(task(t) for t in data["unscheduled_tasks"])
    return ScheduleResult(**data)

def utc():
    return datetime.now(timezone.utc).isoformat()

def source_digest():
    digest = hashlib.sha256()
    for root in (Path("src"), Path("experiments"), Path("configs")):
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix in (".py", ".json"):
                digest.update(str(p).encode()); digest.update(p.read_bytes())
    digest.update(Path("tools/reproduce.py").read_bytes())
    return digest.hexdigest()

def provenance():
    commit = subprocess.run(["git", "rev-parse", "HEAD"], text=True, capture_output=True)
    versions = {}
    for name in ("gurobipy", "matplotlib", "scipy", "pytest"):
        try: versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name] = None
    import gurobipy
    return dict(protocol=VERSION, git_commit=commit.stdout.strip() if commit.returncode == 0 else None,
        git_status=subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout,
        source_sha256=source_digest(), python=sys.version, dependencies=versions,
        gurobi_version=gurobipy.gurobi.version(), platform=platform.platform(),
        processor=platform.processor(), runtime="entry through validation; excludes artifact writing")

class Recorder:
    def __init__(self, family, output):
        self.family, self.directory = family, output / family
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "raw.jsonl"
        self.manifest_path = self.directory / "manifest.json"
        self.meta = provenance()
        self.meta.update(family=family, start_time=utc(), end_time=None, status="running", validation_status="pending")
        self.existing = {}
        if self.path.exists():
            old = json.loads(self.manifest_path.read_text())
            if old["source_sha256"] != self.meta["source_sha256"]:
                raise ValueError(f"Source changed: use a fresh --output directory instead of {output}")
            for line in self.path.read_text().splitlines():
                record = json.loads(line)
                self.existing[record["id"]] = record
            self.meta["start_time"] = old["start_time"]
        self.save()

    def save(self):
        self.manifest_path.write_text(json.dumps(self.meta, indent=2)+"\n")

    def run(self, key, model, method, config, solve, *, relaxed=False, diagnostic=False, extra=None):
        if key in self.existing:
            record = self.existing[key]
            if record["model"] != json.loads(json.dumps(encode_model(model))):
                raise ValueError(f"Resume model mismatch for {key}")
            return decode_result(record["result"])
        print(f"{self.family}: {key}", flush=True)
        started_at, start = utc(), time.perf_counter()
        result = solve()
        validation = validate_event_solution(model, result, tolerance=1e-5, enforce_ordered_zones=not relaxed)
        elapsed = time.perf_counter()-start
        result = replace(result, runtime_seconds=elapsed)
        failures = [m for m in validation if m.startswith("FAIL")]
        record = dict(id=key, method=method, config=config, model=encode_model(model),
            result=asdict(result), validation=list(validation), valid=not failures,
            relaxed=relaxed, diagnostic=diagnostic, start_time=started_at, end_time=utc(),
            extra=extra or {})
        with self.path.open("a") as stream:
            stream.write(json.dumps(record, default=str, allow_nan=False)+"\n")
        self.existing[key] = record
        if failures and not diagnostic:
            raise ValueError(f"{key}: {failures}")
        return result

    def finish(self):
        if source_digest() != self.meta["source_sha256"]:
            raise ValueError("Source changed during execution; regenerate in a fresh output directory")
        failures = [r["id"] for r in self.existing.values() if not r["valid"] and not r["diagnostic"]]
        self.meta.update(end_time=utc(), status="complete" if not failures else "failed",
                         validation_status="passed" if not failures else "failed",
                         records=len(self.existing), invalid_records=failures)
        self.meta["configurations"] = {k:r["config"] for k,r in self.existing.items()}
        self.meta["raw_sha256"] = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.save()

def run_core(rec):
    for i, case in enumerate(comparison_cases(), 1):
        m = case.model
        cfg = dict(time_limit_seconds=case.gurobi_time_limit, mip_gap=0., output_flag=0,
                   warm_start=True, stagnation_time_seconds=None, threads=1)
        rec.run(f"I{i}/exact", m, "exact", cfg, lambda: solve_continuous_event_model(m, **cfg))
        rec.run(f"I{i}/beam", m, "beam", asdict(BEAM), lambda: solve_beam_search(m, parameters=BEAM))
        sa = core_sa(m)
        rec.run(f"I{i}/sa", m, "sa", asdict(sa), lambda: solve_simulated_annealing(m, parameters=sa))

def paired_models():
    for i in range(24):
        for name, model, _ in _disruption_models(i, _build_random_instance(i)):
            yield f"E{i+1:02d}/{name}", model

def run_paired(rec):
    for index, (key, model) in enumerate(paired_models()):
        seed = EXPERIMENT_SEED+index
        rec.run(key+"/hybrid", model, "hybrid", dict(seed=seed, beam_width=13,
            zone_seeds=12, steps=800, restarts=1), lambda: hybrid(model, seed))
        rec.run(key+"/local", model, "local", dict(seeds=list(range(4242,4247)), proposals=2000), lambda: local_repair(model))
        rec.run(key+"/simple", model, "simple", dict(partition="first workload crossings"), lambda: simple_repair(model))

def run_restriction(rec):
    for i, case in enumerate(comparison_cases()[:7], 1):
        for mode in ("zone", "relaxed"):
            cfg = dict(enforce_ordered_crane_zones=mode=="zone", time_limit_seconds=300.,
                       mip_gap=0., output_flag=0, stagnation_time_seconds=None, threads=1)
            rec.run(f"I{i}/{mode}", case.model, mode, cfg,
                    lambda: solve_continuous_event_model(case.model, **cfg), relaxed=mode=="relaxed")

def run_heterogeneous(rec):
    model = comparison_cases()[7].model
    for severity in (.1,.2,.3):
        for seed in range(5):
            realization_seed = 1000+seed+int(severity*100)
            rng = random.Random(realization_seed)
            slow = rng.choice(list(model.crane_set))
            rates = {c: 30*(1+rng.uniform(-severity,severity)) for c in model.crane_set}
            rates[slow] = 30*(1-severity)
            removed, surviving = remove_crane_with_rates(model, rates, slow)
            for policy, state, observed in (("retain",model,rates),("remove",removed,surviving),("nominal",model,rates)):
                physical = replace(state, crane_productivities=observed)
                cfg = dict(severity=severity, seed=seed, realization_seed=realization_seed,
                           degraded_physical_crane=slow, physical_rates=rates, rates=observed, proposals=2000)
                if policy=="nominal":
                    params = replace(BEAM, beam_width=12, keep_per_level=12, ordered_zone_seed_limit=0)
                    solve = lambda: solve_beam_search(model, parameters=params)
                    cfg["beam"] = asdict(params)
                else:
                    solve = lambda: solve_matched_rates(physical, observed, seed)
                rec.run(f"I8/{severity}/{seed}/{policy}", physical, policy, cfg, solve, diagnostic=policy=="nominal")

def run_ablation(rec):
    for index in (3,8,10):
        model = comparison_cases()[index-1].model
        variants = {"base": BEAM, "no-seeds": replace(BEAM, ordered_zone_seed_limit=0),
                    "lookahead-0": replace(BEAM, objective_lookahead_weight=0.),
                    "lookahead-1": replace(BEAM, objective_lookahead_weight=1.)}
        if index in (8,10):
            variants.update({f"width-{w}": replace(BEAM, beam_width=w, keep_per_level=w) for w in (5,10,40,80)})
        for name, params in variants.items():
            rec.run(f"I{index}/{name}", model, "beam", asdict(params), lambda: solve_beam_search(model, parameters=params))

def run_sensitivity(rec):
    models = dict(paired_models())
    for h, ratio in enumerate((10,25,50,100,200)):
        s = 0
        for i in (1,11,21):
            for disruption in ("crane_failure","progress_delay","typhoon_risk"):
                model = replace(models[f"E{i:02d}/{disruption}"], objective_time_coefficient=100., objective_penalty_coefficient=100.*ratio)
                seed = EXPERIMENT_SEED+70000+100*h+s
                key = f"{ratio}/E{i:02d}/{disruption}"
                rec.run(key+"/hybrid", model, "hybrid", dict(seed=seed, ratio=ratio,
                    beam_width=13, zone_seeds=12, steps=800, restarts=1), lambda: hybrid(model, seed))
                rec.run(key+"/local", model, "local", dict(seeds=list(range(4242,4247)), proposals=2000, ratio=ratio), lambda: local_repair(model))
                s += 1

def run_robustness(rec):
    for i, case in enumerate(comparison_cases(),1):
        model = case.model
        beam = rec.run(f"I{i}/beam", model, "beam", asdict(BEAM), lambda: solve_beam_search(model, parameters=BEAM))
        seeds = range(30 if i<=8 else 21 if i==9 else 20)
        for seed in seeds:
            for mode in ("sa-only","beam-initialized"):
                params = SimulatedAnnealingParameters(steps=1500,restarts=1,initial_temperature=1000.,
                    final_temperature=.5,random_seed=seed,max_orientation_enumeration_cranes=6 if len(positive_tasks(model))<=90 else 3,
                    initial_states=(_beam_initial_state(model,beam),) if mode=="beam-initialized" else None)
                rec.run(f"I{i}/{seed}/{mode}",model,mode,asdict(params),lambda: solve_simulated_annealing(model,parameters=params))

def run_budget(rec):
    for key, model in paired_models():
        for budget in (2000,6000):
            rec.run(f"{key}/{budget}",model,"local",dict(proposals=budget,seeds=list(range(4242,4247))),lambda: local_repair(model,budget))

def run_rolling(rec):
    """New deterministic 48-hour trace; task quantities remain tied to physical holds.

    At each epoch the prior schedule is consumed once using elapsed absolute time.
    Partial work is frozen as completed quantity; only its residual is replanned.
    A failed crane remains unavailable until an explicit restoration event.
    """
    trace = json.loads(Path("configs/rolling_trace.json").read_text())
    base = comparison_cases()[trace["base_instance"]-1].model
    ts, qs = trace["time_scale"], trace["quantity_scale"]
    model = replace(base,horizon=base.horizon*ts,crane_travel_speed=base.crane_travel_speed/ts,
        crane_productivities={c:30/ts for c in base.crane_set},
        ships=tuple(replace(s,arrival_time=s.arrival_time*ts,max_berth_time=s.max_berth_time*ts,
            hold_work=tuple(w*ts*qs for w in s.hold_work),
            hold_container_counts=tuple(q*qs for q in s.hold_container_counts)) for s in base.ships))
    initial = model
    physical = list(model.crane_set)
    positions = dict(model.initial_crane_positions)
    rates = dict(model.crane_productivity)
    remaining = {t.hold: t.container_count for t in positive_tasks(model)}
    executed = {hold: 0. for hold in remaining}
    previous = rec.run("initial",model,"beam",asdict(BEAM),lambda:solve_beam_search(model,parameters=BEAM))
    origin = 0.
    for index,event in enumerate(trace["events"]):
        epoch = event["time"]
        elapsed = epoch-origin
        for c in model.crane_set:
            p = physical[c-1]
            local_pos = model.initial_crane_positions[c]
            ready = 0.
            for item in sorted((x for x in previous.tasks if x.crane==c),key=lambda x:x.start):
                travel = abs(item.task.position-local_pos)/model.crane_travel_speed
                if elapsed < ready+travel:
                    fraction = max(0.,elapsed-ready)/travel if travel else 1.
                    local_pos += (item.task.position-local_pos)*fraction
                    break
                local_pos = item.task.position
                if elapsed > item.start:
                    quantity = min(item.completed_containers,max(0.,elapsed-item.start)*model.crane_productivity[c])
                    remaining[item.task.hold] -= quantity
                    executed[item.task.hold] += quantity
                ready = item.finish
                if elapsed < item.finish: break
            positions[p] = local_pos
        # Physical availability is persistent; only explicit restore reintroduces a crane.
        available = set(physical)
        for c in event.get("remove",[]): available.discard(c)
        for c in event.get("restore",[]): available.add(c)
        rates.update({int(c):r for c,r in event.get("rates",{}).items()})
        physical = sorted(available)
        # Idle/failed cranes are parked by the model's idle-parking assumption.
        # Restored crane positions are explicit observations in the trace.
        positions.update({int(c):p for c,p in event.get("positions",{}).items()})
        ships = []
        active = []
        for ship in initial.ships:
            if ship.latest_departure_time <= epoch:
                continue  # residual is terminal unfinished work, retained in accounting below
            counts = tuple(max(0.,remaining[(ship.name,j)]) for j in range(1,ship.hold_count+1))
            arrival = max(0.,ship.arrival_time-epoch)+event.get("closure_hours",0.)
            latest = ship.latest_departure_time-epoch
            if arrival >= latest: raise ValueError("Closure exhausts a remaining vessel window")
            ships.append(replace(ship,hold_container_counts=counts,hold_work=tuple(q/(30/ts) for q in counts),
                arrival_time=arrival,max_berth_time=latest-arrival,scheduled_departure_time=None))
            active.append(ship.name)
        if not ships:
            raise ValueError("Trace contains a decision after all vessel windows close")
        hold_positions = {h:p for h,p in initial.hold_positions.items() if h[0] in active}
        model = replace(initial,ships=tuple(ships),cranes=len(physical),horizon=initial.horizon-epoch,
            hold_positions=hold_positions,initial_crane_positions={i+1:positions[p] for i,p in enumerate(physical)},
            crane_productivities={i+1:rates[p] for i,p in enumerate(physical)})
        accounting = [dict(ship=h[0],hold=h[1],executed=executed[h],remaining=max(0.,remaining[h])) for h in remaining]
        previous = rec.run(f"epoch-{index+1}",model,"hybrid",dict(seed=trace["seed"]+index,event=event,physical_cranes=physical),
            lambda:hybrid(model,trace["seed"]+index),extra=dict(absolute_time=epoch,workload_accounting=accounting))
        origin = epoch

RUNNERS = dict(zip(FAMILIES,(run_core,run_paired,run_restriction,run_heterogeneous,run_ablation,
                            run_sensitivity,run_robustness,run_rolling,run_budget)))

def run_family(family,output):
    rec = Recorder(family,output)
    try:
        RUNNERS[family](rec)
        rec.finish()
    except BaseException as exc:
        rec.meta.update(end_time=utc(),status="failed",error=repr(exc),validation_status="incomplete")
        rec.save()
        raise
