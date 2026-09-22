"""Read-only verification of completed raw records and optional numerical references.

No optimizer is invoked and no tables, manifests, or manuscript files are written.
References are optional external generated JSON tables, never experiment inputs.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments import publication_analysis as analysis
from experiments.publication import FAMILIES, decode_model, decode_result
from quay_crane.model.tasks import positive_tasks
from quay_crane.validation import validate_event_solution


def compare(actual, expected, location="root"):
    if isinstance(actual, dict):
        if not isinstance(expected, dict) or actual.keys() != expected.keys():
            raise ValueError(f"Reference keys differ: {location}")
        for key in actual:
            compare(actual[key], expected[key], f"{location}/{key}")
    elif isinstance(actual, list):
        if not isinstance(expected, list) or len(actual) != len(expected):
            raise ValueError(f"Reference length differs: {location}")
        for index, (a, b) in enumerate(zip(actual, expected)):
            compare(a, b, f"{location}/{index}")
    elif isinstance(actual, (float, int)) and not isinstance(actual, bool):
        if not isinstance(expected, (float, int)) or not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-7):
            raise ValueError(f"Numerical mismatch: {location}: {actual} != {expected}")
    elif actual != expected:
        raise ValueError(f"Reference mismatch: {location}: {actual} != {expected}")


def verify(output, reference=None):
    counts = []
    tables = {}
    functions = {"core": analysis.core, "paired": analysis.paired,
                 "restriction": analysis.restriction, "heterogeneous": analysis.heterogeneous,
                 "objective-sensitivity": analysis.sensitivity, "local-budget": analysis.budget}
    for family in FAMILIES:
        folder = output / family
        manifest = json.loads((folder / "manifest.json").read_text())
        raw = (folder / "raw.jsonl").read_bytes()
        rows = [json.loads(line) for line in raw.splitlines()]
        if (manifest["status"] != "complete" or manifest.get("deferred_records")
                or len(rows) != analysis.EXPECTED[family]
                or len({r["id"] for r in rows}) != len(rows)
                or manifest.get("records") != len(rows)
                or manifest.get("invalid_records")):
            raise ValueError(f"Incomplete, deferred, invalid, or duplicate records: {family}")
        if hashlib.sha256(raw).hexdigest() != manifest["raw_sha256"]:
            raise ValueError(f"Raw checksum mismatch: {family}")
        for row in rows:
            messages = validate_event_solution(decode_model(row["model"]), decode_result(row["result"]),
                tolerance=1e-5, enforce_ordered_zones=not row["relaxed"])
            valid = not any(m.startswith("FAIL") for m in messages)
            if valid != row["valid"] or (not valid and not row["diagnostic"]):
                raise ValueError(f"Schedule validation failed: {family}/{row['id']}")
        counts.append(dict(analysis=family,
            returned=sum(not r["diagnostic"] and not r["relaxed"] for r in rows), failures=0,
            relaxed_checks=sum(r["relaxed"] for r in rows),
            diagnostic_checks=sum(r["diagnostic"] for r in rows),
            diagnostic_failures=sum(r["diagnostic"] and not r["valid"] for r in rows)))
        if family in functions:
            table = functions[family](rows)
        elif family == "sa-robustness":
            table, stats = analysis.robustness(rows)
            compare(stats, json.loads((output / "generated/robustness-statistics.json").read_text()), "robustness-statistics")
        elif family == "rolling":
            table = [dict(decision=r["id"], absolute_time=r["extra"].get("absolute_time", 0),
                          **analysis.metrics(r)) for r in rows]
            initial = {t.hold: t.container_count for t in positive_tasks(decode_model(rows[0]["model"]))}
            last = dict.fromkeys(initial, 0.)
            for row in rows[1:]:
                for entry in row["extra"]["workload_accounting"]:
                    hold = (entry["ship"], entry["hold"])
                    if (entry["executed"] + 1e-7 < last[hold]
                            or abs(entry["executed"] + entry["remaining"] - initial[hold]) > 1e-5):
                        raise ValueError("Rolling conservation failed")
                    last[hold] = entry["executed"]
        else:
            table = [dict(case=r["id"], **analysis.metrics(r)) for r in rows]
        tables[family] = table
    tables["validation"] = counts
    for family, table in tables.items():
        compare(table, json.loads((output / "generated" / f"{family}.json").read_text()), family)
        if reference:
            compare(table, json.loads((reference / f"{family}.json").read_text()), f"manuscript/{family}")
    return dict(status="PASS", families=len(FAMILIES), deferred_cases=[], counts=counts,
                numerical_absolute_tolerance=1e-7, validation_tolerance=1e-5,
                generated_results_match=True, manuscript_values_match=True if reference else "NOT CHECKED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/canonical"))
    parser.add_argument("--reference", type=Path, help="Optional directory of external manuscript JSON tables")
    args = parser.parse_args()
    print(json.dumps(verify(args.output, args.reference), indent=2))
