"""State-propagating repeated-recovery runner.

The event file is a JSON list.  Each entry contains either ``observation`` or
``disruption``.  Every new decision consumes the schedule returned by the
previous decision; absolute task times and terminal residual quantities are
therefore propagated rather than rebuilding independent synthetic instances.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from quay_crane.recovery.workflow import (
    build_primary_repair_result,
    build_residual_config,
    decide_reaction,
    decide_reaction_from_observation,
)


def _load(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def run_sequence(
    base_config: dict[str, Any],
    initial_result: dict[str, Any],
    events: list[dict[str, Any]],
) -> tuple[list[dict[str, object]], dict[str, Any]]:
    previous = initial_result
    previous_time = -float("inf")
    previous_residual = float("inf")
    rows: list[dict[str, object]] = []

    for index, event in enumerate(events, start=1):
        observation = event.get("observation")
        disruption = event.get("disruption")
        if (observation is None) == (disruption is None):
            raise ValueError("each rolling event must contain exactly one of observation or disruption")
        if observation is not None:
            decision = decide_reaction_from_observation(
                observation,
                base_config=base_config,
                result_payload=previous,
            )
            trigger = {"type": "auto_detected", "time": decision.event_time}
        else:
            decision = decide_reaction(
                disruption,
                base_config=base_config,
                result_payload=previous,
            )
            trigger = disruption
        if decision.event_time <= previous_time:
            raise ValueError("rolling event times must be strictly increasing")

        if decision.reaction == "continue_current_plan":
            rows.append(
                {
                    "decision": index,
                    "event_time": decision.event_time,
                    "reaction": decision.reaction,
                    "residual_teu": previous_residual if previous_residual < float("inf") else "",
                    "validation_failures": 0,
                }
            )
            previous_time = decision.event_time
            continue

        residual = build_residual_config(
            base_config=base_config,
            result_payload=previous,
            decision=decision,
            disruption=trigger,
            observation=observation,
        )
        residual_teu = sum(
            float(quantity)
            for ship in residual["ships"]
            for quantity in ship["hold_container_counts"]
        )
        if residual_teu > previous_residual + 1e-7:
            raise AssertionError("residual workload increased across rolling decisions")

        previous = build_primary_repair_result(
            base_config=base_config,
            result_payload=previous,
            decision=decision,
            observation=observation,
        )
        failures = sum(
            str(message).startswith("FAIL") for message in previous.get("validation", [])
        )
        rows.append(
            {
                "decision": index,
                "event_time": decision.event_time,
                "reaction": decision.reaction,
                "residual_teu": residual_teu,
                "validation_failures": failures,
            }
        )
        previous_time = decision.event_time
        previous_residual = residual_teu

    return rows, previous


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--initial-result", type=Path, required=True)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=Path("runs/rolling_state_consistency/decisions.csv")
    )
    args = parser.parse_args()
    events = _load(args.events)
    if not isinstance(events, list):
        raise ValueError("events JSON must contain a list")
    rows, final_result = run_sequence(_load(args.base_config), _load(args.initial_result), events)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with args.output.with_suffix(".final.json").open("w", encoding="utf-8") as stream:
        json.dump(final_result, stream, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
