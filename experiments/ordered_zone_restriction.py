"""Canonical ordered-zone versus interference-relaxation experiment.

This runner intentionally solves only I1--I7 and writes fresh output beneath
``runs/``.  The relaxed solve removes both monotone-zone and safe-cluster
constraints; it is a lower-bound relaxation, not an unrestricted physical
quay-crane model.
"""

from __future__ import annotations

import csv
from pathlib import Path

from experiments.core_benchmark import comparison_cases
from quay_crane.solvers.exact import solve_continuous_event_model


OUTPUT_PATH = Path("runs/ordered_zone_restriction/restriction_bound.csv")
TIME_LIMIT_SECONDS = 300.0


def run_experiment() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index, case in enumerate(comparison_cases()[:7], start=1):
        zone = solve_continuous_event_model(
            case.model,
            enforce_ordered_crane_zones=True,
            time_limit_seconds=TIME_LIMIT_SECONDS,
            mip_gap=0.0,
            output_flag=0,
            stagnation_time_seconds=None,
        )
        relaxed = solve_continuous_event_model(
            case.model,
            enforce_ordered_crane_zones=False,
            time_limit_seconds=TIME_LIMIT_SECONDS,
            mip_gap=0.0,
            output_flag=0,
            stagnation_time_seconds=None,
        )
        relaxed_lower_bound = (
            relaxed.objective_value
            if relaxed.status == "OPTIMAL"
            else relaxed.objective_bound
        )
        gap = None
        if (
            zone.objective_value is not None
            and relaxed_lower_bound is not None
            and relaxed_lower_bound > 0
        ):
            gap = (zone.objective_value - relaxed_lower_bound) / relaxed_lower_bound
        rows.append(
            {
                "instance": f"I{index}",
                "case": case.name,
                "zone_status": zone.status,
                "zone_objective": zone.objective_value,
                "zone_bound": zone.objective_bound,
                "relaxation_status": relaxed.status,
                "relaxation_objective": relaxed.objective_value,
                "relaxation_bound_used": relaxed_lower_bound,
                "lower_bound_gap": gap,
                "time_limit_seconds_each": TIME_LIMIT_SECONDS,
            }
        )
    return rows


def write_rows(rows: list[dict[str, object]], path: Path = OUTPUT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    rows = run_experiment()
    write_rows(rows)
    print(f"Wrote {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
