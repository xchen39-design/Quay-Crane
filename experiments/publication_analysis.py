"""Revalidate raw schedules, calculate statistics, and emit manuscript fragments."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics

from quay_crane.validation import validate_event_solution
from experiments.publication import FAMILIES, decode_model, decode_result
from experiments.paired_recovery import _bootstrap_median_ci, _exact_two_sided_sign_test, EXPERIMENT_SEED, DISRUPTION_TYPES

EXPECTED = dict(zip(FAMILIES,(36,360,14,45,20,90,654,10,240)))
LABELS = dict(zip(FAMILIES,("main-comparison","economic-benefit-batch","restriction-bound",
    "rate-aware-hetero","beam-ablation","objective-weight-sensitivity","sa-robustness",
    "rolling","local-budget-sensitivity")))

def esc(value):
    return str(value).replace("\\",r"\textbackslash{}").replace("_",r"\_").replace("%",r"\%").replace("&",r"\&")

def fmt(value):
    if value is None: return "---"
    if isinstance(value,float): return f"{value:.6g}"
    return str(value)

def write_table(directory,name,rows,label):
    if not rows: raise ValueError(f"Empty table {name}")
    columns = list(rows[0])
    with (directory/f"{name}.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    (directory/f"{name}.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    # Keep every machine-readable value, but avoid shrinking wide tables into
    # unreadable text. Repeat identity columns in successive narrow panels.
    identity=columns[:2] if name=="paired" else columns[:1]
    values=columns[len(identity):]
    capacity=6-len(identity)
    panels=[identity+values[i:i+capacity] for i in range(0,len(values),capacity)]
    def cell(value):
        return r"\shortstack[l]{"+r"\\".join(esc(part) for part in fmt(value).split("_"))+"}"
    lines=[]
    for index,panel in enumerate(panels):
        suffix=f"-part-{index+1}" if index else ""
        title=esc(name)+(" results" if len(panels)==1 else f" results, part {index+1} of {len(panels)}")
        lines += [r"\begin{table}[H]\centering\footnotesize",r"\caption{Canonical "+title+r".}\label{tab:"+label+suffix+"}",
            r"\fitwidth{\begin{tabular}{"+"l"*len(panel)+"}",r"\toprule",
            " & ".join(cell(c) for c in panel)+r" \\",r"\midrule"]
        lines += [" & ".join(cell(row[c]) for c in panel)+r" \\" for row in rows]
        lines += [r"\bottomrule\end{tabular}}\end{table}"]
    (directory/f"{name}.tex").write_text("\n".join(lines)+"\n")

def metrics(record):
    m,r=decode_model(record["model"]),decode_result(record["result"])
    service=sum(r.departure_times.values())-sum(s.arrival_time for s in m.ships)
    residual=sum(t.container_count for t in r.unscheduled_tasks)
    return dict(objective=r.objective_value,normalized=r.objective_value-m.objective_time_coefficient*sum(s.arrival_time for s in m.ships),
        service=service,unfinished=residual,time=r.runtime_seconds,
        completion=100*(1-residual/sum(t.container_count for t in __import__('quay_crane.model.tasks',fromlist=['positive_tasks']).positive_tasks(m))) if any(s.hold_container_counts and sum(s.hold_container_counts)>0 for s in m.ships) else 100.)

def core(rows):
    records={r["id"]:r for r in rows};out=[]
    for i in range(1,13):
        e=records.get(f"I{i}/exact");b=records[f"I{i}/beam"];s=records[f"I{i}/sa"]
        bm,sm=map(metrics,(b,s));em=metrics(e) if e else None
        out.append(dict(instance=f"I{i}",completion_pct=bm["completion"],exact_obj=em["objective"] if em else None,
            exact_time=em["time"] if em else None,bound=e["result"]["objective_bound"] if e else None,
            mip_gap=e["result"]["mip_gap"] if e else None,status=e["result"]["status"] if e else "DEFERRED",
            beam_obj=bm["objective"],beam_time=bm["time"],
            delta_pct=100*(bm["objective"]-em["objective"])/em["objective"] if em else None,
            sa_obj=sm["objective"],sa_time=sm["time"]))
    return out

def paired(rows):
    records={r["id"]:r for r in rows};pairs=[]
    for key in sorted(k for k in records if k.endswith("/hybrid")):
        prefix=key.rsplit("/",1)[0];h=metrics(records[key])
        for comparator in ("local","simple"):
            b=metrics(records[prefix+"/"+comparator])
            pairs.append(dict(instance=prefix.split("/")[0],disruption=prefix.split("/")[1],comparator=comparator,
                saving=100*(b["normalized"]-h["normalized"])/b["normalized"],cost=b["normalized"]-h["normalized"],
                hours=b["service"]-h["service"],teu=b["unfinished"]-h["unfinished"],hybrid_seconds=h["time"],comparator_seconds=b["time"]))
    output=[]
    for comparator in ("local","simple"):
        for g,disruption in enumerate((*DISRUPTION_TYPES,"all")):
            group=[r for r in pairs if r["comparator"]==comparator and (disruption=="all" or r["disruption"]==disruption)]
            lo,hi=_bootstrap_median_ci(group,seed=EXPERIMENT_SEED+(60000 if comparator=="local" else 50000)+g,value_key="saving")
            costs=[r["cost"] for r in group]
            signs=costs
            if disruption=="all":
                cluster=defaultdict(float)
                for r in group: cluster[r["instance"]]+=r["cost"]
                signs=list(cluster.values())
            output.append(dict(comparator=comparator,disruption=disruption,n=len(group),median_pct=statistics.median(r["saving"] for r in group),
                ci_low=lo,ci_high=hi,mean_cost=statistics.mean(costs),mean_hours=statistics.mean(r["hours"] for r in group),
                sd_hours=statistics.stdev(r["hours"] for r in group),mean_teu=statistics.mean(r["teu"] for r in group),
                wins=sum(x>1e-7 for x in costs),ties=sum(abs(x)<=1e-7 for x in costs),losses=sum(x < -1e-7 for x in costs),
                sign_p=_exact_two_sided_sign_test(signs),hybrid_seconds=statistics.mean(r["hybrid_seconds"] for r in group),
                comparator_seconds=statistics.mean(r["comparator_seconds"] for r in group)))
    return output

def restriction(rows):
    records={r["id"]:r for r in rows};out=[]
    for i in range(1,8):
        z,r=(records[f"I{i}/{mode}"]["result"] for mode in ("zone","relaxed"))
        bound=r["objective_value"] if r["status"]=="OPTIMAL" else r["objective_bound"]
        out.append(dict(instance=f"I{i}",zone=z["objective_value"],relaxation_bound=bound,
            upper_gap_pct=100*(z["objective_value"]-bound)/bound if bound and bound>0 else None,
            zone_status=z["status"],relaxation_status=r["status"]))
    return out

def heterogeneous(rows):
    out=[]
    for delta in (.1,.2,.3):
        group=[r for r in rows if r["config"]["severity"]==delta]
        row=dict(severity=delta)
        for mode in ("remove","retain"):
            data=[metrics(r) for r in group if r["method"]==mode]
            row[mode+"_normalized"]=statistics.mean(x["normalized"] for x in data)
            row[mode+"_service"]=statistics.mean(x["service"] for x in data)
        row["retention_saving_pct"]=100*(row["remove_normalized"]-row["retain_normalized"])/row["remove_normalized"]
        row["nominal_failures"]=sum(not r["valid"] for r in group if r["diagnostic"])
        out.append(row)
    return out

def sensitivity(rows):
    records={r["id"]:r for r in rows};out=[]
    for ratio in (10,25,50,100,200):
        keys=[k for k in records if k.startswith(str(ratio)+"/") and k.endswith("/hybrid")]
        h=[metrics(records[k]) for k in keys];b=[metrics(records[k.rsplit("/",1)[0]+"/local"]) for k in keys]
        costs=[y["normalized"]-x["normalized"] for x,y in zip(h,b)]
        out.append(dict(ratio=ratio,n=len(h),service=statistics.mean(x["service"] for x in h),unfinished=statistics.mean(x["unfinished"] for x in h),
            hours_saved=statistics.mean(y["service"]-x["service"] for x,y in zip(h,b)),
            median_saving_pct=statistics.median(100*c/y["normalized"] for c,y in zip(costs,b)),
            complete=sum(x["unfinished"]<=1e-7 for x in h),wins=sum(c>1e-7 for c in costs),ties=sum(abs(c)<=1e-7 for c in costs),losses=sum(c < -1e-7 for c in costs)))
    return out

def robustness(rows):
    from scipy.stats import friedmanchisquare, rankdata
    records={r["id"]:r for r in rows};out=[];matrix=[]
    for i in range(1,13):
        beam=metrics(records[f"I{i}/beam"])["objective"]
        a=[r for r in rows if r["id"].startswith(f"I{i}/") and r["method"]=="sa-only"]
        b=[r for r in rows if r["id"].startswith(f"I{i}/") and r["method"]=="beam-initialized"]
        av={r["config"]["random_seed"]:metrics(r)["objective"] for r in a}
        bv={r["config"]["random_seed"]:metrics(r)["objective"] for r in b}
        means=[beam,statistics.mean(av.values()),statistics.mean(bv.values())];matrix.append(means)
        out.append(dict(instance=f"I{i}",seeds=len(a),beam=beam,sa_mean=means[1],sa_sd=statistics.stdev(av.values()),
            initialized_mean=means[2],initialized_sd=statistics.stdev(bv.values()),paired_sign_p=_exact_two_sided_sign_test([av[s]-bv[s] for s in av])))
    chi,p=friedmanchisquare(*zip(*matrix))
    ranks=[rankdata(row).tolist() for row in matrix]
    return out,dict(friedman_chi2=float(chi),p=float(p),average_ranks=[statistics.mean(r[j] for r in ranks) for j in range(3)],
        aggregation="within-instance mean over declared seeds; 12 instances; tied average ranks",within_instance_test="two-sided exact paired sign test; 1e-7 ties; unadjusted descriptive")

def budget(rows):
    records={r["id"]:r for r in rows};out=[]
    for proposals in (2000,6000):
        subset=[r for r in rows if r["config"]["proposals"]==proposals]
        changes=sum(abs(metrics(r)["objective"]-metrics(records[r["id"].rsplit("/",1)[0]+"/2000"])["objective"])>1e-7 for r in subset)
        out.append(dict(proposals=proposals,starts=5,n=len(subset),seconds=statistics.mean(metrics(r)["time"] for r in subset),changed_objectives=changes))
    return out

def analyze(output):
    directory=output/"generated";directory.mkdir(parents=True,exist_ok=True)
    matrix=[];validation=[];updates=[]
    for family in FAMILIES:
        folder=output/family
        status="PENDING";difference="complete run not available"
        if (folder/"manifest.json").exists():
            manifest=json.loads((folder/"manifest.json").read_text())
            rows=[json.loads(line) for line in (folder/"raw.jsonl").read_text().splitlines()] if (folder/"raw.jsonl").exists() else []
            core_deferred=(family=="core" and manifest["status"]=="deferred"
                and len(rows)==28 and len(manifest.get("deferred_records",[]))==8)
            if (manifest["status"]=="complete" and len(rows)==EXPECTED[family]) or core_deferred:
                for record in rows:
                    messages=validate_event_solution(decode_model(record["model"]),decode_result(record["result"]),tolerance=1e-5,enforce_ordered_zones=not record["relaxed"])
                    valid=not any(m.startswith("FAIL") for m in messages)
                    if valid != record["valid"] or (not valid and not record["diagnostic"]):
                        raise ValueError(f"Revalidation mismatch: {family}/{record['id']}")
                if family=="core": table=core(rows)
                elif family=="paired": table=paired(rows)
                elif family=="restriction": table=restriction(rows)
                elif family=="heterogeneous": table=heterogeneous(rows)
                elif family=="objective-sensitivity": table=sensitivity(rows)
                elif family=="sa-robustness":
                    table,stats=robustness(rows);(directory/"robustness-statistics.json").write_text(json.dumps(stats,indent=2)+"\n")
                elif family=="local-budget": table=budget(rows)
                elif family=="rolling":
                    table=[dict(decision=r["id"],absolute_time=r["extra"].get("absolute_time",0),**metrics(r)) for r in rows]
                    initial={t.hold:t.container_count for t in __import__('quay_crane.model.tasks',fromlist=['positive_tasks']).positive_tasks(decode_model(rows[0]["model"]))}
                    last={h:0. for h in initial}
                    for r in rows[1:]:
                        for a in r["extra"]["workload_accounting"]:
                            hold=(a["ship"],a["hold"])
                            if a["executed"]+1e-7<last[hold] or abs(a["executed"]+a["remaining"]-initial[hold])>1e-5:
                                raise ValueError("Rolling conservation failed")
                            last[hold]=a["executed"]
                else: table=[dict(case=r["id"],**metrics(r)) for r in rows]
                write_table(directory,family,table,LABELS[family])
                validation.append(dict(analysis=family,returned=sum(not r["diagnostic"] and not r["relaxed"] for r in rows),failures=0,
                    relaxed_checks=sum(r["relaxed"] for r in rows),diagnostic_checks=sum(r["diagnostic"] for r in rows),diagnostic_failures=sum(r["diagnostic"] and not r["valid"] for r in rows)))
                status="DEFERRED" if core_deferred else "GENERATED"
                difference=("eight fresh Core MILP executions pending; fresh Beam/SA and I1-I4 MILP rows validated"
                            if core_deferred else "final manuscript comparison pending")
                updates.append(dict(section_table="tab:"+LABELS[family],canonical=table,reason="canonical validated raw records; manuscript distributed separately"))
        matrix.append(dict(experiment=family,command=f"python tools/reproduce.py --{family}",input="versioned deterministic generators/configs",output=str(folder),expected_table="tab:"+LABELS[family],reproduced=status,difference=difference))
    if validation: write_table(directory,"validation",validation,"feasibility")
    (directory/"reproduction-matrix.json").write_text(json.dumps(matrix,indent=2)+"\n")
    (directory/"manuscript-update-table.json").write_text(json.dumps(updates,indent=2)+"\n")
    all_complete=all(r["reproduced"]=="GENERATED" for r in matrix)
    independent_complete=all(r["reproduced"] in ("GENERATED","DEFERRED") for r in matrix)
    (directory/"gate.json").write_text(json.dumps(dict(status="NOT YET FULLY REPRODUCIBLE",
        all_experiments_complete=all_complete,independent_work_complete=independent_complete,
        deferred_items=["core/I%d/exact"%i for i in range(5,13)] if independent_complete and not all_complete else [],
        clean_clone_verified=False,manuscript_comparison=False),indent=2)+"\n")
    print(f"Analysis: {sum(r['reproduced']=='GENERATED' for r in matrix)}/{len(FAMILIES)} families generated; acceptance gate remains pending.",flush=True)

def manuscript(output, *, publish=False):
    """Copy generated fragments only after all families pass; compare exact files.

    Publishing is a mechanical generated-artifact operation, never manual numbers.
    Clean-clone verification is a separate required provenance check.
    """
    import shutil
    directory=output/"generated"
    gate=json.loads((directory/"gate.json").read_text())
    if not (gate["all_experiments_complete"] or gate.get("independent_work_complete")):
        raise ValueError("Cannot publish/verify manuscript: incomplete experiment families")
    target=Path("manuscript/generated")
    if publish: target.mkdir(parents=True,exist_ok=True)
    comparisons=[]
    for family in (*FAMILIES,"validation"):
        for suffix in ("tex","json","csv"):
            src=directory/f"{family}.{suffix}";dst=target/src.name
            if publish: shutil.copyfile(src,dst)
            comparisons.append(dict(file=src.name,agrees=dst.exists() and src.read_bytes()==dst.read_bytes()))
    matrix=json.loads((directory/"reproduction-matrix.json").read_text())
    for row in matrix:
        agrees=all(c["agrees"] for c in comparisons if c["file"].startswith(row["experiment"]+"."))
        if row["reproduced"]=="DEFERRED":
            row["difference"]="generated partial table agrees; eight fresh Core MILP rows remain deferred" if agrees else "fragment differs or absent"
        else:
            row["reproduced"]="PASS" if agrees else "FAIL"
            row["difference"]="none at generated precision" if agrees else "fragment differs or absent"
    (directory/"reproduction-matrix.json").write_text(json.dumps(matrix,indent=2)+"\n")
    gate["manuscript_comparison"]=all(c["agrees"] for c in comparisons)
    (directory/"manuscript-comparison.json").write_text(json.dumps(comparisons,indent=2)+"\n")
    (directory/"gate.json").write_text(json.dumps(gate,indent=2)+"\n")
    if not gate["manuscript_comparison"]: raise ValueError("Manuscript fragments differ")
