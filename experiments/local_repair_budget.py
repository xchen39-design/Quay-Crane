"""Independent fixed-budget check for the primary local-repair comparator."""

from __future__ import annotations

import csv
import time
from pathlib import Path

from experiments._recovery_methods import NOMINAL_RATE, solve_rate_aware
from experiments.paired_recovery import (
    INSTANCE_COUNT,
    _build_random_instance,
    _disruption_models,
)


OUTPUT_PATH = Path("runs/local_repair_budget/local_repair_budget.csv")
SEEDS = tuple(range(5))
BASE_PROPOSALS = 2_000
EXTENDED_PROPOSALS = 6_000


def _solve_budget(model, proposals: int) -> tuple[float, float]:
    rates = {crane: NOMINAL_RATE for crane in model.crane_set}
    started = time.perf_counter()
    candidates = [
        solve_rate_aware(model, rates, seed=seed, iterations=proposals)
        for seed in SEEDS
    ]
    return min(candidate[0] for candidate in candidates), time.perf_counter() - started


def run_experiment() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for instance_index in range(INSTANCE_COUNT):
        base = _build_random_instance(instance_index)
        for disruption, residual, _ in _disruption_models(instance_index, base):
            base_objective, base_runtime = _solve_budget(residual, BASE_PROPOSALS)
            extended_objective, extended_runtime = _solve_budget(residual, EXTENDED_PROPOSALS)
            rows.append(
                {
                    "instance": f"E{instance_index + 1:02d}",
                    "disruption": disruption,
                    "seeds": ",".join(str(seed) for seed in SEEDS),
                    "base_proposals_per_seed": BASE_PROPOSALS,
                    "extended_proposals_per_seed": EXTENDED_PROPOSALS,
                    "base_objective": base_objective,
                    "extended_objective": extended_objective,
                    "objective_changed": int(abs(base_objective - extended_objective) > 1e-7),
                    "base_runtime_s": base_runtime,
                    "extended_runtime_s": extended_runtime,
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
