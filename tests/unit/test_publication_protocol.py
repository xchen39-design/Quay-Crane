import json
import random
from dataclasses import replace

from experiments.core_benchmark import comparison_cases
from experiments.protocol import BEAM, checked, simple_repair, local_repair
from experiments.publication import encode_model, decode_model, decode_result
from quay_crane.solvers import beam, annealing, exact
from quay_crane.model.tasks import positive_tasks
from quay_crane.validation import validate_event_solution

def test_saved_schedule_and_model_round_trip():
    from dataclasses import asdict
    model=comparison_cases()[0].model
    result=beam.solve_beam_search(model,parameters=BEAM)
    restored=decode_model(json.loads(json.dumps(encode_model(model))))
    output=decode_result(json.loads(json.dumps(asdict(result))))
    checked(restored,output)
    assert output.objective_value==result.objective_value

def test_orientation_polish_recomputes_partial_residuals():
    model=comparison_cases()[0].model
    result=beam.solve_beam_search(model,parameters=BEAM)
    first=result.tasks[0].task
    stale=replace(first,container_count=first.container_count/2,
                  processing_time=first.processing_time/2)
    state=beam._BeamState(crane_times=(),crane_positions=(),last_crane_index=0,
        scheduled=result.tasks,unfinished=(*result.unscheduled_tasks,stale))
    polished=beam._polish_zone_orientations(model,state,0.)
    checked(model,polished)

def test_complete_beam_timer_includes_discarded_tail_work(monkeypatch):
    model=comparison_cases()[0].model
    clock=[0.]
    monkeypatch.setattr(beam.time,"perf_counter",lambda:clock[0])
    original=beam._improve_by_tail_fill
    def slow(*args):
        result=original(*args)
        clock[0]+=10
        return result
    monkeypatch.setattr(beam,"_improve_by_tail_fill",slow)
    result=beam.solve_beam_search(model,parameters=BEAM)
    assert result.runtime_seconds==clock[0] and clock[0]>=10

def test_seed_policy_and_final_feasibility_repeat():
    model=comparison_cases()[0].model
    tasks=positive_tasks(model)
    params=annealing.SimulatedAnnealingParameters(steps=20,restarts=3,random_seed=42,
        initial_states=((1,1,0,0),))
    a=annealing._seed_states(model,tasks,model.cranes,params,random.Random(42))
    b=annealing._seed_states(model,tasks,model.cranes,params,random.Random(42))
    assert a==b and len(a)==len(set(a))
    assert all(annealing._state_has_ordered_safety(model,tasks,s) for s in a)
    first=checked(model,annealing.solve_simulated_annealing(model,parameters=params))
    second=checked(model,annealing.solve_simulated_annealing(model,parameters=params))
    assert first.objective_value==second.objective_value

def test_relaxation_never_calls_ordered_completion_bound(monkeypatch):
    def forbidden(*a,**kw): raise AssertionError("ordered completion bound in relaxation")
    monkeypatch.setattr(exact,"_single_ship_ordered_zone_departure_lower_bound",forbidden)
    m,_=exact.build_continuous_event_gurobi_model(comparison_cases()[0].model,
        enforce_ordered_crane_zones=False,warm_start=False,use_objective_dominance_fixing=False,output_flag=0)
    m.update()
    assert not any(c.ConstrName.startswith(("monotone_ordered","same_safe_cluster","upper_ship_suffix","ship_level_no_crossing")) for c in m.getConstrs())
    m.dispose()

def test_repair_outputs_use_common_validation():
    model=comparison_cases()[0].model
    checked(model,simple_repair(model))
    checked(model,local_repair(model,proposals=5))

def test_validator_rejects_nan_and_forged_metadata():
    model=comparison_cases()[0].model
    result=beam.solve_beam_search(model,parameters=BEAM)
    assert any(m.startswith("FAIL") for m in validate_event_solution(model,replace(result,objective_value=float("nan"))))
    first=result.tasks[0]
    forged=replace(first,task=replace(first.task,position=first.task.position+10))
    assert any("metadata" in m for m in validate_event_solution(model,replace(result,tasks=(forged,*result.tasks[1:]))))

def test_table_panels_preserve_machine_readable_values(tmp_path):
    from experiments.publication_analysis import write_table
    rows=[dict(instance="I1",**{f"metric_{i}":i+.125 for i in range(12)})]
    write_table(tmp_path,"core",rows,"main-comparison")
    assert json.loads((tmp_path/"core.json").read_text())==rows
    tex=(tmp_path/"core.tex").read_text()
    assert tex.count(r"\begin{table}")==3
    assert tex.count(r"\label{tab:main-comparison}")==1
    for value in rows[0].values(): assert str(value) in tex

def test_core_table_marks_only_missing_exact_rows_deferred():
    from experiments.publication_analysis import core
    from experiments.publication import encode_model
    from dataclasses import asdict
    model=comparison_cases()[0].model
    result=beam.solve_beam_search(model,parameters=BEAM)
    rows=[]
    for i in range(1,13):
        for method in ("beam","sa"):
            rows.append(dict(id=f"I{i}/{method}",model=encode_model(model),result=asdict(result)))
    table=core(rows)
    assert len(table)==12
    assert all(row["status"]=="DEFERRED" and row["exact_obj"] is None for row in table)
    assert all(row["beam_obj"] is not None and row["sa_obj"] is not None for row in table)


def test_hybrid_uses_current_workflow_parameters(monkeypatch):
    from quay_crane.model.solution import ScheduleResult
    import experiments.protocol as protocol
    from experiments.core_benchmark import comparison_cases
    model = comparison_cases()[0].model
    seen = {}
    def fake_beam(model, *, parameters):
        seen['beam'] = parameters
        return ScheduleResult("BEAM_FEASIBLE",10.0,None,None,0.0,None,{},(),())
    def fake_sa(model, *, parameters):
        seen['sa'] = parameters
        return ScheduleResult("SA_NO_SOLUTION",None,None,None,0.0,None,{},(),())
    monkeypatch.setattr(protocol, 'solve_beam_search', fake_beam)
    monkeypatch.setattr(protocol, 'solve_simulated_annealing', fake_sa)
    monkeypatch.setattr(protocol, 'checked', lambda model, result, **kwargs: result)
    monkeypatch.setattr(protocol, '_beam_initial_state', lambda model, result: ())
    monkeypatch.setattr(protocol, 'validate_event_solution', lambda *args, **kwargs: ('FAIL: no solution',))
    result = protocol.hybrid(model, 42)
    assert result.objective_value == 10.0
    assert seen['beam'].beam_width == 13
    assert seen['beam'].ordered_zone_seed_limit == 12
    assert seen['sa'].steps == 800
    assert seen['sa'].restarts == 1
