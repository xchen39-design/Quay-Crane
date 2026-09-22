"""Compact objective-weight sensitivity requested in the paper review.

The experiment uses three fixed benchmark instances (one capacity-bound small,
one medium, and one large), three disruption types, and five penalty-to-time
ratios. Both the strengthened
local-repair baseline and hybrid recovery see the identical residual state and
objective coefficients. The fixed 45-scenario design is intended as a visible
sensitivity check, not a replacement for the main 120-pair experiment.
"""

from __future__ import annotations

import csv
import statistics
from dataclasses import replace
from pathlib import Path

from experiments.paired_recovery import (
    EXPERIMENT_SEED,
    _build_random_instance,
    _disruption_models,
    _hybrid_recovery,
    _operating_cost,
    _travel_deadline_repair,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs" / "objective_sensitivity" / "weight_sensitivity.csv"
INSTANCE_INDICES = (0, 10, 20)
DISRUPTIONS = ("crane_failure", "progress_delay", "typhoon_risk")
RATIOS = (10, 25, 50, 100, 200)
ALPHA = 100.0


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run() -> list[dict[str, object]]:
    summary: list[dict[str, object]] = []
    for ratio_index, ratio in enumerate(RATIOS):
        pairs: list[dict[str, float]] = []
        scenario_index = 0
        for instance_index in INSTANCE_INDICES:
            base = _build_random_instance(instance_index)
            residuals = {
                name: model
                for name, model, _ in _disruption_models(instance_index, base)
                if name in DISRUPTIONS
            }
            for disruption in DISRUPTIONS:
                residual = replace(
                    residuals[disruption],
                    objective_time_coefficient=ALPHA,
                    objective_penalty_coefficient=ALPHA * ratio,
                )
                local_obj, local_dep, local_unf, local_fail, _ = _travel_deadline_repair(
                    residual
                )
                hybrid_obj, hybrid_dep, hybrid_unf, _, hybrid_fail = _hybrid_recovery(
                    residual,
                    random_seed=EXPERIMENT_SEED + 70_000 + 100 * ratio_index + scenario_index,
                )
                local_cost = _operating_cost(residual, local_obj)
                hybrid_cost = _operating_cost(residual, hybrid_obj)
                saving = (
                    100.0 * (local_cost - hybrid_cost) / local_cost
                    if local_cost > 1e-9
                    else 0.0
                )
                pairs.append(
                    {
                        "saving_pct": saving,
                        "service_h_saved": local_dep - hybrid_dep,
                        "teu_avoided": local_unf - hybrid_unf,
                        "hybrid_service_h": hybrid_dep
                        - sum(ship.arrival_time for ship in residual.ships),
                        "hybrid_unfinished_teu": hybrid_unf,
                        "avoided_cost": local_cost - hybrid_cost,
                        "validation_failures": float(local_fail + hybrid_fail),
                    }
                )
                scenario_index += 1
                print(
                    f"ratio={ratio:>3} instance=E{instance_index + 1:02d} "
                    f"{disruption}: saving={saving:.2f}%",
                    flush=True,
                )

        avoided = [row["avoided_cost"] for row in pairs]
        summary.append(
            {
                "beta_over_alpha": ratio,
                "pairs": len(pairs),
                "median_saving_vs_local_pct": statistics.median(
                    row["saving_pct"] for row in pairs
                ),
                "mean_service_h_saved": statistics.mean(
                    row["service_h_saved"] for row in pairs
                ),
                "mean_teu_avoided": statistics.mean(row["teu_avoided"] for row in pairs),
                "mean_hybrid_service_h": statistics.mean(
                    row["hybrid_service_h"] for row in pairs
                ),
                "mean_hybrid_unfinished_teu": statistics.mean(
                    row["hybrid_unfinished_teu"] for row in pairs
                ),
                "complete_case_rate_pct": 100.0
                * sum(row["hybrid_unfinished_teu"] <= 1e-7 for row in pairs)
                / len(pairs),
                "wins": sum(value > 1e-7 for value in avoided),
                "ties": sum(abs(value) <= 1e-7 for value in avoided),
                "losses": sum(value < -1e-7 for value in avoided),
                "validation_failures": int(
                    sum(row["validation_failures"] for row in pairs)
                ),
            }
        )

    _write(OUTPUT, summary)
    return summary


def main() -> int:
    rows = run()
    print(f"Wrote {OUTPUT}")
    print(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
