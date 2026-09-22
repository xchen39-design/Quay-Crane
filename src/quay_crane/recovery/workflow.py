"""Observation-driven digital-twin disruption recovery."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import tempfile
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ..solvers.annealing import SimulatedAnnealingParameters, solve_simulated_annealing
from ..solvers.beam import BeamSearchParameters, solve_beam_search
from ..model.config import load_instance_from_config
from ..solvers.exact import (
    plot_event_solution,
    solve_continuous_event_model,
)
from ..validation import validate_event_solution
from ..model.solution import ScheduleResult
from ..model.tasks import positive_tasks


Reaction = Literal[
    "continue_current_plan",
    "repair_with_beam_search",
    "rerun_without_cranes",
    "rerun_with_available_cranes",
]


FAILED_STATUSES = {"failed", "down", "offline", "stopped", "broken"}


@dataclass(frozen=True)
class CraneState:
    physical_crane: int
    available: bool
    position: float
    current_ship: str | None = None
    current_hold: int | None = None


@dataclass(frozen=True)
class DigitalTwinDecision:
    reaction: Reaction
    reason: str
    event_time: float
    affected_crane: int | None
    available_cranes: tuple[int, ...]
    detected_disruptions: tuple[dict[str, Any], ...] = ()
    active_disruptions: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class DecisionSettings:
    slow_speed_factor_threshold: float = 0.75
    lag_threshold_containers: float = 3.0
    rerun_threshold_remaining_hours: float = 1.0
    min_slow_work_hours_for_rerun: float = 0.25
    weighted_delay_loss_threshold: float = 1.0
    wind_speed_limit: float = 15.0
    wind_recovery_limit: float = 13.0
    soft_confirmation_observations: int = 2
    severe_delay_risk_hours: float = 1.0
    critical_delay_risk_hours: float = 2.0
    severe_weighted_delay_loss: float = 2.0
    greedy_change_penalty: float = 0.25
    greedy_travel_penalty: float = 0.05
    greedy_load_balance_penalty: float = 0.10
    greedy_order_violation_penalty: float = 1_000.0
    beam_width: int = 13
    beam_boundary_candidates: int = 12
    beam_time_limit_seconds: float = 5.0
    hybrid_sa_enabled: bool = True
    hybrid_sa_steps: int = 800
    hybrid_sa_restarts: int = 1
    hybrid_sa_seed: int = 42
    hybrid_sa_max_orientation_cranes: int = 6


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    return data


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def _tasks_by_hold(result_payload: dict[str, Any]) -> dict[tuple[str, int], dict[str, Any]]:
    tasks = result_payload.get("tasks", [])
    if not isinstance(tasks, list):
        raise ValueError("result JSON must contain a tasks list.")

    by_hold: dict[tuple[str, int], dict[str, Any]] = {}
    for raw_task in tasks:
        if not isinstance(raw_task, dict):
            continue
        ship = str(raw_task["ship"])
        hold = int(raw_task["hold"])
        by_hold[(ship, hold)] = raw_task
    return by_hold


def _residual_counts_by_hold(result_payload: dict[str, Any]) -> dict[tuple[str, int], float]:
    residual: dict[tuple[str, int], float] = {}
    for raw_task in result_payload.get("unscheduled_tasks", []):
        if not isinstance(raw_task, dict):
            continue
        key = (str(raw_task["ship"]), int(raw_task["hold"]))
        residual[key] = residual.get(key, 0.0) + float(
            raw_task.get("remaining_containers", raw_task.get("container_count", 0.0))
        )
    return residual


def _task_absolute_times(task: dict[str, Any]) -> tuple[float, float]:
    return (
        float(task.get("absolute_start", task["start"])),
        float(task.get("absolute_finish", task["finish"])),
    )


def _original_counts_by_hold(config: dict[str, Any]) -> dict[tuple[str, int], float]:
    counts: dict[tuple[str, int], float] = {}
    for raw_ship in config["ships"]:
        ship = str(raw_ship["name"])
        for hold_index, value in enumerate(raw_ship["hold_container_counts"], start=1):
            counts[(ship, hold_index)] = float(value)
    return counts


def _observed_remaining_counts(observation: dict[str, Any]) -> dict[tuple[str, int], float]:
    remaining: dict[tuple[str, int], float] = {}
    for raw_hold in observation.get("holds", []):
        if not isinstance(raw_hold, dict):
            continue
        if "remaining_containers" not in raw_hold:
            continue
        remaining[(str(raw_hold["ship"]), int(raw_hold["hold"]))] = max(
            0.0, float(raw_hold["remaining_containers"])
        )
    for raw_crane in observation.get("cranes", []):
        if not isinstance(raw_crane, dict):
            continue
        if not {"ship", "hold", "remaining_containers"} <= set(raw_crane):
            continue
        remaining[(str(raw_crane["ship"]), int(raw_crane["hold"]))] = max(
            0.0, float(raw_crane["remaining_containers"])
        )
    return remaining


def _remaining_container_count(
    *,
    original_count: float,
    task: dict[str, Any] | None,
    event_time: float,
    terminal_remaining: float = 0.0,
) -> float:
    if original_count <= 0:
        return 0
    if task is None:
        return max(0.0, terminal_remaining or original_count)

    start, finish = _task_absolute_times(task)
    planned_quantity = float(
        task.get("completed_containers", max(0.0, original_count - terminal_remaining))
    )
    if finish <= event_time:
        return max(0.0, terminal_remaining)
    if start >= event_time:
        return max(0.0, terminal_remaining + planned_quantity)

    duration = max(finish - start, 1e-9)
    completed_fraction = min(max((event_time - start) / duration, 0.0), 1.0)
    return max(0.0, terminal_remaining + planned_quantity * (1.0 - completed_fraction))


def _planned_task_at_time(
    *,
    result_payload: dict[str, Any],
    crane: int,
    current_time: float,
) -> dict[str, Any] | None:
    for task in result_payload.get("tasks", []):
        if not isinstance(task, dict) or int(task.get("crane", -1)) != crane:
            continue
        start, finish = _task_absolute_times(task)
        if start <= current_time <= finish:
            return task
    return None


def _estimate_crane_position(
    *,
    physical_crane: int,
    event_time: float,
    result_payload: dict[str, Any],
    base_config: dict[str, Any],
) -> tuple[float, str | None, int | None]:
    initial_positions = {
        int(key): float(value)
        for key, value in base_config["initial_crane_positions"].items()
    }
    position = initial_positions[physical_crane]
    current_ship: str | None = None
    current_hold: int | None = None

    crane_tasks = [
        task
        for task in result_payload.get("tasks", [])
        if isinstance(task, dict) and int(task.get("crane", -1)) == physical_crane
    ]
    for task in sorted(crane_tasks, key=lambda item: _task_absolute_times(item)[0]):
        start, finish = _task_absolute_times(task)
        if start <= event_time <= finish:
            return float(task["position"]), str(task["ship"]), int(task["hold"])
        if finish < event_time:
            position = float(task["position"])
    return position, current_ship, current_hold


def _observation_crane_map(observation: dict[str, Any]) -> dict[int, dict[str, Any]]:
    cranes = observation.get("cranes", [])
    if not isinstance(cranes, list):
        raise ValueError("observation.cranes must be a list.")
    return {
        int(raw_crane["crane"]): raw_crane
        for raw_crane in cranes
        if isinstance(raw_crane, dict) and "crane" in raw_crane
    }


def _decision_settings(source: dict[str, Any]) -> DecisionSettings:
    return DecisionSettings(
        slow_speed_factor_threshold=float(source.get("slow_speed_factor_threshold", 0.75)),
        lag_threshold_containers=float(source.get("lag_threshold_containers", 3.0)),
        rerun_threshold_remaining_hours=float(source.get("rerun_threshold_remaining_hours", 1.0)),
        min_slow_work_hours_for_rerun=float(source.get("min_slow_work_hours_for_rerun", 0.25)),
        weighted_delay_loss_threshold=float(source.get("weighted_delay_loss_threshold", 1.0)),
        wind_speed_limit=float(source.get("wind_speed_limit", 15.0)),
        wind_recovery_limit=float(source.get("wind_recovery_limit", 13.0)),
        soft_confirmation_observations=int(source.get("soft_confirmation_observations", 2)),
        severe_delay_risk_hours=float(source.get("severe_delay_risk_hours", 1.0)),
        critical_delay_risk_hours=float(source.get("critical_delay_risk_hours", 2.0)),
        severe_weighted_delay_loss=float(source.get("severe_weighted_delay_loss", 2.0)),
        greedy_change_penalty=float(source.get("greedy_change_penalty", 0.25)),
        greedy_travel_penalty=float(source.get("greedy_travel_penalty", 0.05)),
        greedy_load_balance_penalty=float(source.get("greedy_load_balance_penalty", 0.10)),
        greedy_order_violation_penalty=float(source.get("greedy_order_violation_penalty", 1_000.0)),
        beam_width=int(source.get("beam_width", 13)),
        beam_boundary_candidates=int(source.get("beam_boundary_candidates", 12)),
        beam_time_limit_seconds=float(source.get("beam_time_limit_seconds", 5.0)),
        hybrid_sa_enabled=bool(source.get("hybrid_sa_enabled", True)),
        hybrid_sa_steps=int(source.get("hybrid_sa_steps", 800)),
        hybrid_sa_restarts=int(source.get("hybrid_sa_restarts", 1)),
        hybrid_sa_seed=int(source.get("hybrid_sa_seed", 42)),
        hybrid_sa_max_orientation_cranes=int(source.get("hybrid_sa_max_orientation_cranes", 6)),
    )


def observe_crane_states(
    *,
    base_config: dict[str, Any],
    result_payload: dict[str, Any],
    event_time: float,
    failed_cranes: set[int] | None = None,
    observation: dict[str, Any] | None = None,
) -> tuple[CraneState, ...]:
    failed_cranes = failed_cranes or set()
    observed_cranes = _observation_crane_map(observation or {})
    states: list[CraneState] = []
    for physical_crane in range(1, int(base_config["cranes"]) + 1):
        observed = observed_cranes.get(physical_crane)
        if observed is not None:
            position = float(observed.get("position", base_config["initial_crane_positions"][str(physical_crane)]))
            current_ship = None if observed.get("ship") is None else str(observed.get("ship"))
            current_hold = None if observed.get("hold") is None else int(observed.get("hold"))
            status = str(observed.get("status", "working")).lower()
            is_available = physical_crane not in failed_cranes and status not in FAILED_STATUSES
        else:
            position, current_ship, current_hold = _estimate_crane_position(
                physical_crane=physical_crane,
                event_time=event_time,
                result_payload=result_payload,
                base_config=base_config,
            )
            is_available = physical_crane not in failed_cranes
        states.append(
            CraneState(
                physical_crane=physical_crane,
                available=is_available,
                position=position,
                current_ship=current_ship,
                current_hold=current_hold,
            )
        )
    return tuple(states)


def _disruption_key(disruption: dict[str, Any]) -> str:
    parts = [
        str(disruption.get("type", "")),
        str(disruption.get("subtype", "")),
        str(disruption.get("crane", "")),
        str(disruption.get("ship", "")),
        str(disruption.get("hold", "")),
    ]
    return "|".join(parts)


def _previous_active_disruptions(observation: dict[str, Any]) -> dict[str, dict[str, Any]]:
    active = observation.get("active_disruptions", [])
    if not isinstance(active, list):
        return {}
    previous: dict[str, dict[str, Any]] = {}
    for item in active:
        if not isinstance(item, dict):
            continue
        if item.get("status", "active") == "recovered":
            continue
        previous[_disruption_key(item)] = item
    return previous


def _previous_active_by_type(
    observation: dict[str, Any],
    disruption_type: str,
    subtype: str | None = None,
) -> dict[str, Any] | None:
    for item in _previous_active_disruptions(observation).values():
        if item.get("type") != disruption_type:
            continue
        if subtype is not None and item.get("subtype") != subtype:
            continue
        return item
    return None


def _with_disruption_lifecycle(
    detected: list[dict[str, Any]],
    *,
    observation: dict[str, Any],
    current_time: float,
) -> tuple[dict[str, Any], ...]:
    previous = _previous_active_disruptions(observation)
    current_keys: set[str] = set()
    updated: list[dict[str, Any]] = []

    for disruption in detected:
        key = _disruption_key(disruption)
        current_keys.add(key)
        previous_item = previous.get(key)
        detected_at = float(previous_item.get("detected_at", current_time)) if previous_item else current_time
        merged = {**(previous_item or {}), **disruption}
        evidence_count = int(previous_item.get("evidence_count", 0)) + 1 if previous_item else 1
        updated.append(
            {
                **merged,
                "status": "active",
                "lifecycle": "ongoing" if previous_item else "new",
                "detected_at": detected_at,
                "last_observed_at": current_time,
                "evidence_count": evidence_count,
            }
        )

    for key, previous_item in previous.items():
        if key in current_keys:
            continue
        updated.append(
            {
                **previous_item,
                "status": "recovered",
                "lifecycle": "recovered",
                "recovered_at": current_time,
                "last_observed_at": current_time,
                "detection_method": "state_transition",
                "evidence": "previously active disruption is no longer present in the current observation",
            }
        )

    return tuple(updated)


def _current_active_disruptions(disruptions: tuple[dict[str, Any], ...]) -> tuple[dict[str, Any], ...]:
    return tuple(
        disruption
        for disruption in disruptions
        if disruption.get("status", "active") != "recovered"
    )


def _mark_action_taken(
    disruptions: tuple[dict[str, Any], ...],
    event_time: float,
) -> tuple[dict[str, Any], ...]:
    return tuple(
        {
            **disruption,
            "action_taken_at": disruption.get("action_taken_at", event_time),
        }
        for disruption in disruptions
    )


def _ensure_manual_lifecycle(
    disruption: dict[str, Any],
    event_time: float,
) -> dict[str, Any]:
    if "lifecycle" in disruption and "status" in disruption:
        return disruption
    return {
        **disruption,
        "status": disruption.get("status", "active"),
        "lifecycle": disruption.get("lifecycle", "new"),
        "detected_at": disruption.get("detected_at", event_time),
        "last_observed_at": disruption.get("last_observed_at", event_time),
    }


def _weather_severity(
    wind_speed: float,
    wind_speed_limit: float,
    wind_recovery_limit: float,
) -> str:
    buffer_width = max(wind_speed_limit - wind_recovery_limit, 1e-9)
    if wind_speed >= wind_speed_limit + 2.0 * buffer_width:
        return "critical"
    if wind_speed >= wind_speed_limit + buffer_width:
        return "severe"
    if wind_speed >= wind_speed_limit:
        return "moderate"
    return "minor"


def _progress_severity(
    delay_risk_hours: float,
    weighted_delay_loss: float,
    settings: DecisionSettings,
) -> str:
    if delay_risk_hours >= settings.critical_delay_risk_hours:
        return "critical"
    if (
        delay_risk_hours >= settings.severe_delay_risk_hours
        or weighted_delay_loss >= settings.severe_weighted_delay_loss
    ):
        return "severe"
    if (
        delay_risk_hours >= settings.rerun_threshold_remaining_hours
        or weighted_delay_loss >= settings.weighted_delay_loss_threshold
    ):
        return "moderate"
    return "minor"


def detect_disruptions(
    observation: dict[str, Any],
    *,
    base_config: dict[str, Any],
    result_payload: dict[str, Any],
    slow_speed_factor_threshold: float = 0.75,
    lag_threshold_containers: float = 3.0,
) -> tuple[dict[str, Any], ...]:
    current_time = float(observation["time"])
    expected_productivity = float(base_config["crane_productivity"])
    detected: list[dict[str, Any]] = []
    settings = _decision_settings(observation)

    weather = observation.get("weather", {})
    if not isinstance(weather, dict):
        weather = {}
    wind_speed = observation.get("wind_speed", weather.get("wind_speed"))
    previous_high_wind = _previous_active_by_type(
        observation,
        "weather_disruption",
        "high_wind",
    )
    if wind_speed is not None:
        wind_value = float(wind_speed)
        high_wind_active = (
            wind_value >= settings.wind_speed_limit
            or (
                previous_high_wind is not None
                and wind_value > settings.wind_recovery_limit
            )
        )
    else:
        wind_value = None
        high_wind_active = False
    if wind_value is not None and high_wind_active:
        wind_severity = _weather_severity(
            wind_value,
            settings.wind_speed_limit,
            settings.wind_recovery_limit,
        )
        if previous_high_wind is not None and wind_value < settings.wind_speed_limit:
            wind_severity = str(previous_high_wind.get("severity", wind_severity))
        detected.append(
            {
                "type": "weather_disruption",
                "subtype": "high_wind",
                "time": current_time,
                "wind_speed": wind_value,
                "threshold": settings.wind_speed_limit,
                "recovery_threshold": settings.wind_recovery_limit,
                "detection_method": "direct_threshold",
                "severity": wind_severity,
                "evidence": (
                    f"observed wind speed {wind_value:.2f}; active high-wind "
                    f"state starts at {settings.wind_speed_limit:.2f} and "
                    f"recovers at {settings.wind_recovery_limit:.2f}"
                ),
            }
        )
    typhoon_warning = observation.get("typhoon_warning", weather.get("typhoon_warning", False))
    if bool(typhoon_warning):
        detected.append(
            {
                "type": "weather_disruption",
                "subtype": "typhoon_risk",
                "time": current_time,
                "detection_method": "direct_threshold",
                "severity": "critical",
                "evidence": "typhoon warning is active in the real-time observation",
            }
        )

    for observed in _observation_crane_map(observation).values():
        crane = int(observed["crane"])
        status = str(observed.get("status", "working")).lower()
        if status in FAILED_STATUSES:
            detected.append(
                {
                    "type": "crane_failure",
                    "time": current_time,
                    "crane": crane,
                    "detection_method": "direct_threshold",
                    "severity": "critical",
                    "evidence": f"observed status is {status}",
                }
            )
            continue

        speed_factor = observed.get("speed_factor")
        if speed_factor is None and observed.get("actual_productivity") is not None:
            speed_factor = float(observed["actual_productivity"]) / max(expected_productivity, 1e-9)
        if speed_factor is not None and float(speed_factor) < slow_speed_factor_threshold:
            detected.append(
                {
                    "type": "slow_crane",
                    "time": current_time,
                    "crane": crane,
                    "speed_factor": float(speed_factor),
                    "detection_method": "direct_threshold",
                    "severity": (
                        "critical"
                        if float(speed_factor) <= 0.25
                        else "severe"
                        if float(speed_factor) <= 0.5
                        else "moderate"
                    ),
                    "evidence": (
                        f"observed speed factor {float(speed_factor):.2f} is below "
                        f"{slow_speed_factor_threshold:.2f}"
                    ),
                }
            )
            continue

        planned_task = _planned_task_at_time(
            result_payload=result_payload,
            crane=crane,
            current_time=current_time,
        )
        if planned_task is None or "remaining_containers" not in observed:
            continue
        original_count = float(
            _original_counts_by_hold(base_config)[
                (str(planned_task["ship"]), int(planned_task["hold"]))
            ]
        )
        planned_remaining = _remaining_container_count(
            original_count=original_count,
            task=planned_task,
            event_time=current_time,
        )
        observed_remaining = float(observed["remaining_containers"])
        lag = observed_remaining - planned_remaining
        if lag >= lag_threshold_containers:
            detected.append(
                {
                    "type": "task_progress_delay",
                    "time": current_time,
                    "crane": crane,
                    "ship": str(planned_task["ship"]),
                    "hold": int(planned_task["hold"]),
                    "speed_factor": max(0.1, planned_remaining / max(observed_remaining, 1e-9)),
                    "planned_remaining_containers": planned_remaining,
                    "observed_remaining_containers": observed_remaining,
                    "lag_containers": lag,
                    "detection_method": "plan_observation_comparison",
                    "evidence": (
                        f"observed remaining containers exceed planned remaining by {lag:.1f}"
                    ),
                }
            )
        elif -lag >= lag_threshold_containers:
            detected.append(
                {
                    "type": "task_progress_ahead",
                    "time": current_time,
                    "crane": crane,
                    "ship": str(planned_task["ship"]),
                    "hold": int(planned_task["hold"]),
                    "planned_remaining_containers": planned_remaining,
                    "observed_remaining_containers": observed_remaining,
                    "ahead_containers": -lag,
                    "detection_method": "plan_observation_comparison",
                    "evidence": (
                        f"observed remaining containers are below planned remaining by {-lag:.1f}"
                    ),
                }
            )

    return _with_disruption_lifecycle(
        detected,
        observation=observation,
        current_time=current_time,
    )


def _slow_crane_assessments(
    disruptions: tuple[dict[str, Any], ...],
    *,
    base_config: dict[str, Any],
    result_payload: dict[str, Any],
    event_time: float,
    settings: DecisionSettings,
) -> tuple[dict[str, Any], ...]:
    assessments: list[dict[str, Any]] = []
    for disruption in disruptions:
        if disruption["type"] not in {"slow_crane", "task_progress_delay"}:
            continue
        crane = int(disruption["crane"])
        speed_factor = max(float(disruption.get("speed_factor", 1.0)), 1e-9)
        remaining_work = _remaining_assigned_work(
            result_payload=result_payload,
            event_time=event_time,
            crane=crane,
        )
        delay_risk = remaining_work * (1.0 / speed_factor - 1.0)
        ship_name = disruption.get("ship")
        if ship_name is None:
            planned_task = _planned_task_at_time(
                result_payload=result_payload,
                crane=crane,
                current_time=event_time,
            )
            ship_name = None if planned_task is None else str(planned_task["ship"])
        ship_cost = _ship_cost(base_config, None if ship_name is None else str(ship_name))
        weighted_delay_loss = delay_risk * ship_cost
        severity = _progress_severity(delay_risk, weighted_delay_loss, settings)
        confidence = min(1.0, max(0.0, (settings.slow_speed_factor_threshold - speed_factor) / settings.slow_speed_factor_threshold))
        assessments.append(
            {
                **disruption,
                "remaining_work_hours": remaining_work,
                "delay_risk_hours": delay_risk,
                "weighted_delay_loss": weighted_delay_loss,
                "severity": severity,
                "risk_score": weighted_delay_loss * (0.5 + confidence),
            }
        )
    return tuple(sorted(assessments, key=lambda item: item["risk_score"], reverse=True))


def _ship_cost(base_config: dict[str, Any], ship_name: str | None) -> float:
    if ship_name is None:
        return 1.0
    for raw_ship in base_config.get("ships", []):
        if isinstance(raw_ship, dict) and str(raw_ship.get("name")) == ship_name:
            return float(raw_ship.get("cost", 1.0))
    return 1.0


def _is_confirmed_soft_disruption(
    disruption: dict[str, Any],
    settings: DecisionSettings,
) -> bool:
    if disruption.get("severity") == "critical":
        return True
    return int(disruption.get("evidence_count", 1)) >= settings.soft_confirmation_observations


def _decide_from_disruptions(
    disruptions: tuple[dict[str, Any], ...],
    *,
    event_time: float,
    base_config: dict[str, Any],
    result_payload: dict[str, Any],
    settings: DecisionSettings,
) -> DigitalTwinDecision:
    all_cranes = tuple(range(1, int(base_config["cranes"]) + 1))
    active_disruptions = _current_active_disruptions(disruptions)
    if disruptions and not active_disruptions:
        recovered = disruptions[0]
        return DigitalTwinDecision(
            reaction="continue_current_plan",
            reason=(
                f"Detected recovery of {recovered.get('type', 'disruption')}; "
                "continue monitoring and keep the current schedule unless a new impact appears."
            ),
            event_time=event_time,
            affected_crane=None if recovered.get("crane") is None else int(recovered["crane"]),
            available_cranes=all_cranes,
            detected_disruptions=disruptions,
            active_disruptions=(),
        )

    failed_cranes = {
        int(disruption["crane"])
        for disruption in active_disruptions
        if disruption["type"] == "crane_failure" and disruption.get("lifecycle") == "new"
    }
    if failed_cranes:
        available = tuple(crane for crane in all_cranes if crane not in failed_cranes)
        actioned_active = _mark_action_taken(active_disruptions, event_time)
        return DigitalTwinDecision(
            reaction="rerun_without_cranes",
            reason=(
                "Detected failed crane(s) "
                + ", ".join(f"QC{crane}" for crane in sorted(failed_cranes))
                + "; residual work must be reassigned."
            ),
            event_time=event_time,
            affected_crane=min(failed_cranes),
            available_cranes=available,
            detected_disruptions=disruptions,
            active_disruptions=actioned_active,
        )
    ongoing_failed_cranes = {
        int(disruption["crane"])
        for disruption in active_disruptions
        if disruption["type"] == "crane_failure" and disruption.get("lifecycle") == "ongoing"
    }
    if ongoing_failed_cranes:
        return DigitalTwinDecision(
            reaction="continue_current_plan",
            reason=(
                "Previously detected failed crane(s) "
                + ", ".join(f"QC{crane}" for crane in sorted(ongoing_failed_cranes))
                + " remain active; continue monitoring the adjusted plan."
            ),
            event_time=event_time,
            affected_crane=min(ongoing_failed_cranes),
            available_cranes=tuple(crane for crane in all_cranes if crane not in ongoing_failed_cranes),
            detected_disruptions=disruptions,
            active_disruptions=active_disruptions,
        )

    site_disruptions = [
        disruption
        for disruption in active_disruptions
        if disruption["type"] == "weather_disruption"
    ]
    unactioned_site_disruptions = [
        disruption for disruption in site_disruptions if disruption.get("action_taken_at") is None
    ]
    if unactioned_site_disruptions:
        primary = unactioned_site_disruptions[0]
        if (
            primary.get("severity") not in {"critical", "severe"}
            and not _is_confirmed_soft_disruption(primary, settings)
        ):
            return DigitalTwinDecision(
                reaction="continue_current_plan",
                reason=(
                    f"Detected {primary.get('subtype', primary['type'])} as "
                    f"{primary.get('severity', 'minor')} weather disruption, but "
                    "confirmation buffer has not been satisfied yet."
                ),
                event_time=event_time,
                affected_crane=None,
                available_cranes=all_cranes,
                detected_disruptions=disruptions,
                active_disruptions=active_disruptions,
            )
        actioned_active = _mark_action_taken(active_disruptions, event_time)
        return DigitalTwinDecision(
            reaction="rerun_with_available_cranes",
            reason=(
                f"Detected {primary.get('subtype', primary['type'])} "
                f"({primary.get('severity', 'unknown')}) from real-time data; "
                "the remaining schedule should be regenerated from the current time."
            ),
            event_time=event_time,
            affected_crane=None,
            available_cranes=all_cranes,
            detected_disruptions=disruptions,
            active_disruptions=actioned_active,
        )
    if site_disruptions:
        primary = site_disruptions[0]
        subtype = primary.get("subtype", primary["type"])
        return DigitalTwinDecision(
            reaction="continue_current_plan",
            reason=(
                f"Weather disruption {subtype} remains active; "
                "continue monitoring the adjusted plan instead of rerunning repeatedly."
            ),
            event_time=event_time,
            affected_crane=None,
            available_cranes=all_cranes,
            detected_disruptions=disruptions,
            active_disruptions=active_disruptions,
        )

    slow_assessments = _slow_crane_assessments(
        active_disruptions,
        base_config=base_config,
        result_payload=result_payload,
        event_time=event_time,
        settings=settings,
    )
    unactioned_slow_assessments = [
        item for item in slow_assessments if item.get("action_taken_at") is None
    ]
    if slow_assessments and not unactioned_slow_assessments:
        best = slow_assessments[0]
        return DigitalTwinDecision(
            reaction="continue_current_plan",
            reason=(
                f"Progress disruption on QC{int(best['crane'])} remains active, "
                "but a re-optimization action has already been taken for this event."
            ),
            event_time=event_time,
            affected_crane=int(best["crane"]),
            available_cranes=all_cranes,
            detected_disruptions=slow_assessments,
            active_disruptions=active_disruptions,
        )
    candidates = [
        item
        for item in unactioned_slow_assessments
        if (
            item["delay_risk_hours"] >= settings.rerun_threshold_remaining_hours
            or item["weighted_delay_loss"] >= settings.weighted_delay_loss_threshold
        )
        and item["remaining_work_hours"] >= settings.min_slow_work_hours_for_rerun
        and _is_confirmed_soft_disruption(item, settings)
    ]
    unconfirmed = [
        item
        for item in unactioned_slow_assessments
        if (
            item["delay_risk_hours"] >= settings.rerun_threshold_remaining_hours
            or item["weighted_delay_loss"] >= settings.weighted_delay_loss_threshold
        )
        and item["remaining_work_hours"] >= settings.min_slow_work_hours_for_rerun
        and not _is_confirmed_soft_disruption(item, settings)
    ]
    if unconfirmed:
        best = unconfirmed[0]
        return DigitalTwinDecision(
            reaction="continue_current_plan",
            reason=(
                f"Detected {best['type']} on QC{int(best['crane'])}, but confirmation "
                f"buffer is {int(best.get('evidence_count', 1))}/"
                f"{settings.soft_confirmation_observations}; continue monitoring."
            ),
            event_time=event_time,
            affected_crane=int(best["crane"]),
            available_cranes=all_cranes,
            detected_disruptions=slow_assessments,
            active_disruptions=active_disruptions,
        )
    delayed_task_candidates = [
        item for item in candidates if item["type"] == "task_progress_delay"
    ]
    if delayed_task_candidates:
        total_risk = sum(item["delay_risk_hours"] for item in delayed_task_candidates)
        total_loss = sum(item["weighted_delay_loss"] for item in delayed_task_candidates)
        actioned_active = _mark_action_taken(active_disruptions, event_time)
        if not any(item.get("severity") == "critical" for item in delayed_task_candidates):
            return DigitalTwinDecision(
                reaction="repair_with_beam_search",
                reason=(
                    "Detected confirmed task progress delay; using crane-aware Beam "
                    "Search for a fast schedule update before MILP "
                    f"re-optimization is needed "
                    f"(delay risk {total_risk:.2f}h, weighted loss {total_loss:.2f})."
                ),
                event_time=event_time,
                affected_crane=int(delayed_task_candidates[0]["crane"]),
                available_cranes=all_cranes,
                detected_disruptions=slow_assessments,
                active_disruptions=actioned_active,
            )
        return DigitalTwinDecision(
            reaction="rerun_with_available_cranes",
            reason=(
                "Detected critical task progress delay; "
                f"estimated extra delay risk is {total_risk:.2f}h and "
                f"weighted delay loss is {total_loss:.2f}."
            ),
            event_time=event_time,
            affected_crane=int(delayed_task_candidates[0]["crane"]),
            available_cranes=all_cranes,
            detected_disruptions=slow_assessments,
            active_disruptions=actioned_active,
        )

    slow_crane_candidates = [
        item for item in candidates if item["type"] == "slow_crane"
    ]
    repairable_slow = [
        item for item in slow_crane_candidates if item.get("severity") != "critical"
    ]
    if repairable_slow:
        best = repairable_slow[0]
        actioned_active = _mark_action_taken(active_disruptions, event_time)
        return DigitalTwinDecision(
            reaction="rerun_with_available_cranes",
            reason=(
                f"Detected confirmed slow crane QC{int(best['crane'])}; retaining "
                "the serviceable crane at its observed productivity in the residual model."
            ),
            event_time=event_time,
            affected_crane=int(best["crane"]),
            available_cranes=all_cranes,
            detected_disruptions=slow_assessments,
            active_disruptions=actioned_active,
        )
    if slow_crane_candidates:
        total_risk = sum(item["delay_risk_hours"] for item in slow_crane_candidates)
        actioned_active = _mark_action_taken(active_disruptions, event_time)
        return DigitalTwinDecision(
            reaction="rerun_with_available_cranes",
            reason=(
                "Detected high-impact slow crane(s) "
                + ", ".join(f"QC{int(item['crane'])}" for item in slow_crane_candidates)
                + f"; retaining serviceable units at observed rates; estimated extra delay risk is {total_risk:.2f}h."
            ),
            event_time=event_time,
            affected_crane=int(slow_crane_candidates[0]["crane"]),
            available_cranes=all_cranes,
            detected_disruptions=slow_assessments,
            active_disruptions=actioned_active,
        )

    if slow_assessments:
        best = slow_assessments[0]
        return DigitalTwinDecision(
            reaction="continue_current_plan",
            reason=(
                f"Detected progress disruption on QC{int(best['crane'])}, but estimated delay risk "
                f"{best['delay_risk_hours']:.2f}h is below rerun threshold "
                f"{settings.rerun_threshold_remaining_hours:.2f}h and weighted loss "
                f"{best['weighted_delay_loss']:.2f} is below threshold "
                f"{settings.weighted_delay_loss_threshold:.2f}."
            ),
            event_time=event_time,
            affected_crane=int(best["crane"]),
            available_cranes=all_cranes,
            detected_disruptions=slow_assessments,
            active_disruptions=active_disruptions,
        )

    ahead_disruptions = [
        disruption
        for disruption in active_disruptions
        if disruption["type"] == "task_progress_ahead"
    ]
    if ahead_disruptions:
        best = ahead_disruptions[0]
        return DigitalTwinDecision(
            reaction="continue_current_plan",
            reason=(
                f"Detected task progress ahead on QC{int(best['crane'])}; "
                "no feasibility loss or delay risk requires re-optimization."
            ),
            event_time=event_time,
            affected_crane=int(best["crane"]),
            available_cranes=all_cranes,
            detected_disruptions=tuple(ahead_disruptions),
            active_disruptions=active_disruptions,
        )

    return DigitalTwinDecision(
        reaction="continue_current_plan",
        reason="No material disruption detected from the current observation.",
        event_time=event_time,
        affected_crane=None,
        available_cranes=all_cranes,
        detected_disruptions=(),
        active_disruptions=active_disruptions,
    )


def decide_reaction_from_observation(
    observation: dict[str, Any],
    *,
    base_config: dict[str, Any],
    result_payload: dict[str, Any],
) -> DigitalTwinDecision:
    current_time = float(observation["time"])
    settings = _decision_settings(observation)
    disruptions = detect_disruptions(
        observation,
        base_config=base_config,
        result_payload=result_payload,
        slow_speed_factor_threshold=settings.slow_speed_factor_threshold,
        lag_threshold_containers=settings.lag_threshold_containers,
    )
    return _decide_from_disruptions(
        disruptions,
        event_time=current_time,
        base_config=base_config,
        result_payload=result_payload,
        settings=settings,
    )


def decide_reaction(
    disruption: dict[str, Any],
    *,
    base_config: dict[str, Any],
    result_payload: dict[str, Any],
) -> DigitalTwinDecision:
    event_type = str(disruption["type"])
    event_time = float(disruption["time"])
    affected_crane = disruption.get("crane")
    affected = None if affected_crane is None else int(affected_crane)

    if event_type == "crane_failure":
        if affected is None:
            raise ValueError("crane_failure requires a crane id.")
        disruption = _ensure_manual_lifecycle(disruption, event_time)
        return _decide_from_disruptions(
            (disruption,),
            event_time=event_time,
            base_config=base_config,
            result_payload=result_payload,
            settings=_decision_settings(disruption),
        )

    if event_type in {"slow_crane", "task_progress_delay", "task_progress_ahead"}:
        if affected is None:
            raise ValueError(f"{event_type} requires a crane id.")
        if event_type == "slow_crane" and float(disruption.get("speed_factor", 1.0)) <= 0:
            disruption = {**disruption, "type": "crane_failure"}
        disruption = _ensure_manual_lifecycle(disruption, event_time)
        return _decide_from_disruptions(
            (disruption,),
            event_time=event_time,
            base_config=base_config,
            result_payload=result_payload,
            settings=_decision_settings(disruption),
        )

    if event_type in {"weather_disruption", "typhoon_risk"}:
        if event_type == "typhoon_risk":
            disruption = {**disruption, "type": "weather_disruption", "subtype": "typhoon_risk"}
        disruption = _ensure_manual_lifecycle(disruption, event_time)
        return _decide_from_disruptions(
            (disruption,),
            event_time=event_time,
            base_config=base_config,
            result_payload=result_payload,
            settings=_decision_settings(disruption),
        )

    raise ValueError(f"Unsupported disruption type: {event_type}")


def _remaining_assigned_work(
    *,
    result_payload: dict[str, Any],
    event_time: float,
    crane: int,
) -> float:
    remaining = 0.0
    for task in result_payload.get("tasks", []):
        if not isinstance(task, dict) or int(task.get("crane", -1)) != crane:
            continue
        start, finish = _task_absolute_times(task)
        work = float(task.get("work", max(0.0, finish - start)))
        if finish <= event_time:
            continue
        if start >= event_time:
            remaining += work
        else:
            remaining += work * max(0.0, finish - event_time) / max(finish - start, 1e-9)
    return remaining


def build_residual_config(
    *,
    base_config: dict[str, Any],
    result_payload: dict[str, Any],
    decision: DigitalTwinDecision,
    disruption: dict[str, Any],
    observation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    residual = deepcopy(base_config)
    event_time = decision.event_time
    original_counts = _original_counts_by_hold(base_config)
    task_by_hold = _tasks_by_hold(result_payload)
    residual_by_hold = _residual_counts_by_hold(result_payload)
    observed_remaining = _observed_remaining_counts(observation or {})

    residual["name"] = str(
        disruption.get("rerun_name")
        or (observation or {}).get("rerun_name")
        or f"{base_config.get('name', 'case')}_digital_twin_rerun_at_{event_time:g}"
    )
    residual["horizon"] = max(1.0, float(base_config["horizon"]) - event_time)

    for raw_ship in residual["ships"]:
        ship = str(raw_ship["name"])
        original_arrival = float(raw_ship.get("arrival_time", 0.0))
        original_minimum_berth = float(raw_ship.get("minimum_berth_time", 0.0))
        if raw_ship.get("max_berth_time") is not None:
            original_latest_departure = original_arrival + float(raw_ship["max_berth_time"])
        elif raw_ship.get("scheduled_departure_time") is not None:
            original_latest_departure = float(raw_ship["scheduled_departure_time"])
        else:
            original_latest_departure = float(base_config["horizon"])
        shifted_arrival = max(0.0, original_arrival - event_time)
        shifted_departure_floor = max(0.0, original_arrival + original_minimum_berth - event_time)
        shifted_latest_departure = max(shifted_arrival + 1e-6, original_latest_departure - event_time)
        raw_ship["arrival_time"] = shifted_arrival
        raw_ship["minimum_berth_time"] = max(0.0, shifted_departure_floor - shifted_arrival)
        raw_ship["max_berth_time"] = max(1e-6, shifted_latest_departure - shifted_arrival)
        raw_ship.pop("scheduled_departure_time", None)
        raw_ship["hold_container_counts"] = [
            observed_remaining.get(
                (ship, hold_index),
                _remaining_container_count(
                    original_count=original_counts[(ship, hold_index)],
                    task=task_by_hold.get((ship, hold_index)),
                    event_time=event_time,
                    terminal_remaining=residual_by_hold.get((ship, hold_index), 0.0),
                ),
            )
            for hold_index in range(1, len(raw_ship["hold_container_counts"]) + 1)
        ]

    failed = set(range(1, int(base_config["cranes"]) + 1)) - set(decision.available_cranes)
    states = observe_crane_states(
        base_config=base_config,
        result_payload=result_payload,
        event_time=event_time,
        failed_cranes=failed,
        observation=observation,
    )
    available_states = [state for state in states if state.physical_crane in decision.available_cranes]
    if not available_states:
        raise ValueError("No available cranes remain after disruption.")

    residual["cranes"] = len(available_states)
    residual["initial_crane_positions"] = {
        str(new_id): state.position
        for new_id, state in enumerate(available_states, start=1)
    }
    base_rate = float(base_config["crane_productivity"])
    raw_base_rates = base_config.get("crane_productivities", {})
    observed_cranes = _observation_crane_map(observation or {})
    rate_by_physical: dict[int, float] = {}
    for state in available_states:
        physical = state.physical_crane
        rate = float(raw_base_rates.get(str(physical), raw_base_rates.get(physical, base_rate)))
        observed = observed_cranes.get(physical, {})
        if observed.get("actual_productivity") is not None:
            rate = float(observed["actual_productivity"])
        elif observed.get("speed_factor") is not None:
            rate *= float(observed["speed_factor"])
        else:
            for item in decision.detected_disruptions:
                if int(item.get("crane", -1)) == physical and item.get("speed_factor") is not None:
                    rate *= float(item["speed_factor"])
                    break
        rate_by_physical[physical] = max(rate, 1e-9)
    residual["crane_productivities"] = {
        str(new_id): rate_by_physical[state.physical_crane]
        for new_id, state in enumerate(available_states, start=1)
    }
    residual["digital_twin_metadata"] = {
        "time_origin": event_time,
        "event": disruption,
        "observation": observation,
        "decision": {
            "reaction": decision.reaction,
            "reason": decision.reason,
            "affected_crane": decision.affected_crane,
            "available_cranes": list(decision.available_cranes),
            "detected_disruptions": list(decision.detected_disruptions),
            "active_disruptions": list(decision.active_disruptions),
        },
        "crane_id_map": {
            str(new_id): state.physical_crane
            for new_id, state in enumerate(available_states, start=1)
        },
        "observed_crane_states": [state.__dict__ for state in states],
    }
    return residual


def build_greedy_repair_result(
    *,
    base_config: dict[str, Any],
    result_payload: dict[str, Any],
    decision: DigitalTwinDecision,
    observation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a fast priority-based greedy repair schedule.

    This is a repair/fallback method for moderate disruptions. It is not a
    replacement for the MILP; it returns a feasible-looking dispatch that is
    fast, explainable, and close to the current state.
    """

    observation = observation or {"time": decision.event_time}
    settings = _decision_settings(observation)
    event_time = decision.event_time
    original_counts = _original_counts_by_hold(base_config)
    task_by_hold = _tasks_by_hold(result_payload)
    observed_remaining = _observed_remaining_counts(observation)
    states = observe_crane_states(
        base_config=base_config,
        result_payload=result_payload,
        event_time=event_time,
        failed_cranes=set(range(1, int(base_config["cranes"]) + 1)) - set(decision.available_cranes),
        observation=observation,
    )
    available_states = [state for state in states if state.physical_crane in decision.available_cranes]
    if not available_states:
        raise ValueError("No available cranes remain for greedy repair.")

    hold_positions = {
        (str(raw_ship["name"]), hold_index): float(position)
        for raw_ship in base_config["ships"]
        for hold_index, position in enumerate(raw_ship["hold_positions"], start=1)
    }
    ship_costs = {
        str(raw_ship["name"]): float(raw_ship.get("cost", 1.0))
        for raw_ship in base_config["ships"]
    }
    crane_productivity = float(base_config["crane_productivity"])
    travel_speed = float(base_config["crane_travel_speed"])
    safe_distance = float(base_config.get("safe_distance", 0.0))

    tasks: list[dict[str, Any]] = []
    for raw_ship in base_config["ships"]:
        ship = str(raw_ship["name"])
        for hold_index in range(1, len(raw_ship["hold_container_counts"]) + 1):
            hold = (ship, hold_index)
            remaining = observed_remaining.get(
                hold,
                _remaining_container_count(
                    original_count=original_counts[hold],
                    task=task_by_hold.get(hold),
                    event_time=event_time,
                ),
            )
            if remaining <= 0:
                continue
            previous_task = task_by_hold.get(hold, {})
            tasks.append(
                {
                    "ship": ship,
                    "hold": hold_index,
                    "remaining_containers": remaining,
                    "work": remaining / crane_productivity,
                    "position": hold_positions[hold],
                    "ship_cost": ship_costs.get(ship, 1.0),
                    "planned_crane": None if not previous_task else int(previous_task.get("crane", 0)),
                    "planned_start": float(previous_task.get("start", 1e9)),
                }
            )

    crane_state = {
        state.physical_crane: {
            "available_time": 0.0,
            "position": state.position,
            "assigned_work": 0.0,
        }
        for state in available_states
    }
    scheduled: list[dict[str, Any]] = []
    score_log: list[dict[str, Any]] = []

    sorted_tasks = sorted(
        tasks,
        key=lambda task: (
            -float(task["ship_cost"]),
            float(task["planned_start"]),
            float(task["position"]),
            int(task["hold"]),
        ),
    )

    for task in sorted_tasks:
        best: tuple[float, int, dict[str, Any]] | None = None
        for crane in sorted(crane_state):
            state = crane_state[crane]
            travel_time = abs(float(task["position"]) - float(state["position"])) / max(travel_speed, 1e-9)
            start = max(0.0, float(state["available_time"])) + travel_time
            finish = start + float(task["work"])
            priority_finish = finish / max(float(task["ship_cost"]), 1e-9)
            change_penalty = (
                settings.greedy_change_penalty
                if task["planned_crane"] not in {None, 0, crane}
                else 0.0
            )
            travel_penalty = settings.greedy_travel_penalty * travel_time
            load_penalty = settings.greedy_load_balance_penalty * (
                float(state["assigned_work"]) + float(task["work"])
            )
            order_penalty = _greedy_order_penalty(
                scheduled=scheduled,
                candidate_crane=crane,
                candidate_position=float(task["position"]),
                safe_distance=safe_distance,
                penalty=settings.greedy_order_violation_penalty,
            )
            score = priority_finish + change_penalty + travel_penalty + load_penalty + order_penalty
            candidate = {
                "crane": crane,
                "start": start,
                "finish": finish,
                "travel_time": travel_time,
                "priority_finish": priority_finish,
                "change_penalty": change_penalty,
                "travel_penalty": travel_penalty,
                "load_penalty": load_penalty,
                "order_penalty": order_penalty,
                "score": score,
            }
            score_log.append(
                {
                    "ship": task["ship"],
                    "hold": task["hold"],
                    **candidate,
                }
            )
            if best is None or score < best[0]:
                best = (score, crane, candidate)

        if best is None:
            raise ValueError("Greedy repair could not assign a remaining task.")
        _, crane, candidate = best
        scheduled_task = {
            "crane": crane,
            "ship": task["ship"],
            "hold": task["hold"],
            "start": candidate["start"],
            "finish": candidate["finish"],
            "position": task["position"],
            "work": task["work"],
            "remaining_containers": task["remaining_containers"],
            "planned_crane": task["planned_crane"],
            "score": candidate["score"],
            "score_components": {
                "priority_finish": candidate["priority_finish"],
                "change_penalty": candidate["change_penalty"],
                "travel_penalty": candidate["travel_penalty"],
                "load_penalty": candidate["load_penalty"],
                "order_penalty": candidate["order_penalty"],
            },
        }
        scheduled.append(scheduled_task)
        crane_state[crane]["available_time"] = candidate["finish"]
        crane_state[crane]["position"] = float(task["position"])
        crane_state[crane]["assigned_work"] += float(task["work"])

    departure_times = _greedy_departure_times(
        base_config=base_config,
        result_payload=result_payload,
        event_time=event_time,
        scheduled=scheduled,
    )
    initial_positions = {
        state.physical_crane: state.position
        for state in available_states
    }
    validation = validate_greedy_repair_result(
        base_config,
        scheduled,
        decision.available_cranes,
        initial_positions=initial_positions,
    )
    return {
        "status": "GREEDY_REPAIR",
        "method": "priority_based_earliest_feasible_finish_greedy",
        "event_time": event_time,
        "objective_note": (
            "Greedy score minimizes priority-adjusted finish time with penalties "
            "for travel, changing the original crane, load imbalance, and order/safe-distance risk."
        ),
        "reaction": decision.reaction,
        "reason": decision.reason,
        "departure_times": departure_times,
        "initial_crane_positions": initial_positions,
        "validation": validation,
        "tasks": sorted(scheduled, key=lambda item: (item["crane"], item["start"], item["ship"], item["hold"])),
        "score_log": score_log,
        "active_disruptions": list(decision.active_disruptions),
    }


def _greedy_order_penalty(
    *,
    scheduled: list[dict[str, Any]],
    candidate_crane: int,
    candidate_position: float,
    safe_distance: float,
    penalty: float,
) -> float:
    for task in scheduled:
        other_crane = int(task["crane"])
        other_position = float(task["position"])
        if candidate_crane > other_crane and candidate_position + 1e-9 < other_position + safe_distance:
            return penalty
        if candidate_crane < other_crane and other_position + 1e-9 < candidate_position + safe_distance:
            return penalty
    return 0.0


def _greedy_departure_times(
    *,
    base_config: dict[str, Any],
    result_payload: dict[str, Any],
    event_time: float,
    scheduled: list[dict[str, Any]],
) -> dict[str, float]:
    previous_departures = {
        str(ship): float(time)
        for ship, time in result_payload.get("departure_times", {}).items()
    }
    finishes_by_ship: dict[str, list[float]] = {}
    for task in scheduled:
        finishes_by_ship.setdefault(str(task["ship"]), []).append(event_time + float(task["finish"]))
    departures: dict[str, float] = {}
    for raw_ship in base_config["ships"]:
        ship = str(raw_ship["name"])
        floor = float(raw_ship.get("arrival_time", 0.0)) + float(raw_ship.get("minimum_berth_time", 0.0))
        if finishes_by_ship.get(ship):
            departures[ship] = max([floor, *finishes_by_ship[ship]])
        else:
            departures[ship] = previous_departures.get(ship, floor)
    return departures


def validate_greedy_repair_result(
    base_config: dict[str, Any],
    tasks: list[dict[str, Any]],
    available_cranes: tuple[int, ...],
    *,
    initial_positions: dict[int, float] | None = None,
    tolerance: float = 1e-6,
) -> list[str]:
    messages: list[str] = []
    available = set(available_cranes)
    if all(int(task["crane"]) in available for task in tasks):
        messages.append("PASS: every greedy task is assigned to an available crane.")
    else:
        messages.append("FAIL: greedy repair assigned at least one task to an unavailable crane.")

    travel_speed = float(base_config["crane_travel_speed"])
    if initial_positions is None:
        initial_positions = {
            int(crane): float(position)
            for crane, position in base_config["initial_crane_positions"].items()
            if int(crane) in available
        }
    for crane in sorted(available):
        crane_tasks = sorted((task for task in tasks if int(task["crane"]) == crane), key=lambda item: float(item["start"]))
        position = initial_positions.get(crane)
        available_time = 0.0
        ok = True
        for task in crane_tasks:
            if position is not None:
                travel = abs(float(task["position"]) - position) / max(travel_speed, 1e-9)
                if float(task["start"]) + tolerance < available_time + travel:
                    ok = False
                    break
            if float(task["finish"]) + tolerance < float(task["start"]) + float(task["work"]):
                ok = False
                break
            available_time = float(task["finish"])
            position = float(task["position"])
        messages.append(
            f"PASS: greedy crane {crane} sequence respects travel and duration."
            if ok
            else f"FAIL: greedy crane {crane} violates travel or duration."
        )

    safe_distance = float(base_config.get("safe_distance", 0.0))
    ordered_ok = True
    for left in tasks:
        for right in tasks:
            if int(left["crane"]) >= int(right["crane"]):
                continue
            if float(left["position"]) + safe_distance > float(right["position"]) + tolerance:
                ordered_ok = False
                break
        if not ordered_ok:
            break
    messages.append(
        "PASS: greedy assignment respects ordered crane positions."
        if ordered_ok
        else "WARN: greedy assignment has ordered-position risk; MILP re-optimization is recommended."
    )
    return messages


def build_snapshot_id(
    *,
    base_config: dict[str, Any],
    result_payload: dict[str, Any],
    decision: DigitalTwinDecision,
    observation: dict[str, Any] | None = None,
) -> str:
    payload = {
        "config_name": base_config.get("name"),
        "event_time": decision.event_time,
        "reaction": decision.reaction,
        "available_cranes": list(decision.available_cranes),
        "active_disruptions": list(decision.active_disruptions),
        "observation": observation or {},
        "previous_status": result_payload.get("status"),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class BeamRepairState:
    next_index: int
    solution: dict[int, list[tuple[str, int]]]
    proxy_objective: float
    boundaries: tuple[int, ...]


def _observed_crane_speed_factors(
    observation: dict[str, Any],
    base_config: dict[str, Any],
) -> dict[int, float]:
    base_productivity = max(float(base_config["crane_productivity"]), 1e-9)
    factors: dict[int, float] = {}
    for crane in observation.get("cranes", []):
        if not isinstance(crane, dict) or "crane" not in crane:
            continue
        if crane.get("speed_factor") is not None:
            factor = float(crane["speed_factor"])
        elif crane.get("productivity") is not None:
            factor = float(crane["productivity"]) / base_productivity
        else:
            factor = 1.0
        factors[int(crane["crane"])] = max(factor, 1e-6)
    return factors


def _prepare_spatial_search_context(
    *,
    base_config: dict[str, Any],
    result_payload: dict[str, Any],
    decision: DigitalTwinDecision,
    observation: dict[str, Any],
) -> tuple[
    dict[tuple[str, int], dict[str, Any]],
    list[tuple[str, int]],
    tuple[int, ...],
    dict[int, float],
]:
    seed = build_greedy_repair_result(
        base_config=base_config,
        result_payload=result_payload,
        decision=decision,
        observation=observation,
    )
    task_info = {_task_key(task): dict(task) for task in seed["tasks"]}
    ship_costs = {
        str(ship["name"]): float(ship.get("cost", 1.0))
        for ship in base_config["ships"]
    }
    planned_starts = {
        (str(task["ship"]), int(task["hold"])): float(task.get("start", 0.0))
        for task in result_payload.get("tasks", [])
    }
    for key, info in task_info.items():
        info["ship_cost"] = ship_costs.get(key[0], 1.0)
        info["planned_start"] = planned_starts.get(key, 0.0)
    sorted_tasks = sorted(task_info, key=lambda key: float(task_info[key]["position"]))
    cranes = tuple(sorted(decision.available_cranes))
    initial_positions = {
        int(crane): float(position)
        for crane, position in seed["initial_crane_positions"].items()
    }
    return task_info, sorted_tasks, cranes, initial_positions


def _nearest_neighbor_zone_order(
    task_keys: list[tuple[str, int]],
    task_info: dict[tuple[str, int], dict[str, Any]],
    initial_position: float,
) -> list[tuple[str, int]]:
    remaining = set(task_keys)
    ordered: list[tuple[str, int]] = []
    position = initial_position
    while remaining:
        chosen = min(
            remaining,
            key=lambda key: (
                abs(float(task_info[key]["position"]) - position),
                -float(task_info[key]["ship_cost"]),
                float(task_info[key]["planned_start"]),
            ),
        )
        ordered.append(chosen)
        remaining.remove(chosen)
        position = float(task_info[chosen]["position"])
    return ordered


def _beam_zone_orders(
    task_keys: list[tuple[str, int]],
    *,
    task_info: dict[tuple[str, int], dict[str, Any]],
    initial_position: float,
) -> tuple[list[tuple[str, int]], ...]:
    candidates = (
        sorted(task_keys, key=lambda key: float(task_info[key]["position"])),
        sorted(task_keys, key=lambda key: float(task_info[key]["position"]), reverse=True),
        sorted(
            task_keys,
            key=lambda key: (
                -float(task_info[key]["ship_cost"]),
                float(task_info[key]["planned_start"]),
                float(task_info[key]["position"]),
            ),
        ),
        sorted(
            task_keys,
            key=lambda key: (
                float(task_info[key]["planned_start"]),
                -float(task_info[key]["ship_cost"]),
                float(task_info[key]["position"]),
            ),
        ),
        _nearest_neighbor_zone_order(task_keys, task_info, initial_position),
    )
    unique: list[list[tuple[str, int]]] = []
    seen: set[tuple[tuple[str, int], ...]] = set()
    for candidate in candidates:
        signature = tuple(candidate)
        if signature not in seen:
            seen.add(signature)
            unique.append(candidate)
    return tuple(unique)


def _beam_boundary_candidates(
    *,
    start: int,
    task_count: int,
    cranes_remaining: int,
    limit: int,
) -> list[int]:
    min_end = start + 1
    max_end = task_count - max(0, cranes_remaining - 1)
    if min_end > max_end:
        return []
    target = start + (task_count - start) / max(cranes_remaining, 1)
    offsets = (-10, -7, -5, -3, -2, -1, 0, 1, 2, 3, 5, 7, 10)
    candidates = {min_end, max_end, int(math.floor(target)), int(math.ceil(target))}
    candidates.update(int(round(target + offset)) for offset in offsets)
    if max_end - min_end + 1 <= limit:
        candidates.update(range(min_end, max_end + 1))
    else:
        for index in range(limit):
            ratio = index / max(limit - 1, 1)
            candidates.add(int(round(min_end + ratio * (max_end - min_end))))
    valid = [end for end in candidates if min_end <= end <= max_end]
    return sorted(valid, key=lambda end: (abs(end - target), end))[:limit]


def _complete_beam_proxy(
    partial: dict[int, list[tuple[str, int]]],
    *,
    next_index: int,
    sorted_tasks: list[tuple[str, int]],
    cranes: tuple[int, ...],
    next_crane_offset: int,
    task_info: dict[tuple[str, int], dict[str, Any]],
    initial_positions: dict[int, float],
) -> dict[int, list[tuple[str, int]]]:
    completed = {crane: list(tasks) for crane, tasks in partial.items()}
    future_cranes = cranes[next_crane_offset:]
    remaining = sorted_tasks[next_index:]
    cursor = 0
    for local_index, crane in enumerate(future_cranes):
        cranes_left = len(future_cranes) - local_index
        tasks_left = len(remaining) - cursor
        end = (
            len(remaining)
            if local_index == len(future_cranes) - 1
            else cursor + max(1, round(tasks_left / cranes_left))
        )
        zone = remaining[cursor:end]
        completed[crane] = _nearest_neighbor_zone_order(
            zone,
            task_info,
            initial_positions[crane],
        )
        cursor = end
    return completed


def build_beam_search_repair_result(
    *,
    base_config: dict[str, Any],
    result_payload: dict[str, Any],
    decision: DigitalTwinDecision,
    observation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the primary near-real-time disruption repair with Beam Search."""

    observation = observation or {"time": decision.event_time}
    settings = _decision_settings(observation)
    speed_factors = _observed_crane_speed_factors(observation, base_config)
    started = time.perf_counter()
    deadline = started + max(0.01, settings.beam_time_limit_seconds)
    task_info, sorted_tasks, cranes, initial_positions = _prepare_spatial_search_context(
        base_config=base_config,
        result_payload=result_payload,
        decision=decision,
        observation=observation,
    )
    if not sorted_tasks:
        return {
            "status": "BEAM_SEARCH_REPAIR",
            "method": "crane_aware_contiguous_zone_beam_search",
            "objective_value": 0.0,
            "departure_times": {},
            "tasks": [],
            "validation": [],
            "runtime_seconds": time.perf_counter() - started,
        }
    boundary_limit = min(
        max(2, settings.beam_boundary_candidates),
        max(8, len(cranes) + 6),
    )
    empty = {crane: [] for crane in cranes}
    beam = [BeamRepairState(0, empty, math.inf, (0,))]
    expanded_states = 0
    timed_out = False

    incumbent_solution = _complete_beam_proxy(
        empty,
        next_index=0,
        sorted_tasks=sorted_tasks,
        cranes=cranes,
        next_crane_offset=0,
        task_info=task_info,
        initial_positions=initial_positions,
    )
    incumbent_eval = _evaluate_repair_solution(
        incumbent_solution,
        task_info=task_info,
        base_config=base_config,
        result_payload=result_payload,
        decision=decision,
        initial_positions=initial_positions,
        settings=settings,
        crane_speed_factors=speed_factors,
    )
    cumulative = 0
    incumbent_boundaries = [0]
    for crane in cranes:
        cumulative += len(incumbent_solution[crane])
        incumbent_boundaries.append(cumulative)

    for crane_offset, crane in enumerate(cranes):
        candidates_by_signature: dict[tuple[int, tuple[int, ...]], BeamRepairState] = {}
        for state in beam:
            if timed_out:
                break
            ends = (
                [len(sorted_tasks)]
                if crane_offset == len(cranes) - 1
                else _beam_boundary_candidates(
                    start=state.next_index,
                    task_count=len(sorted_tasks),
                    cranes_remaining=len(cranes) - crane_offset,
                    limit=boundary_limit,
                )
            )
            for end in ends:
                if timed_out:
                    break
                zone = sorted_tasks[state.next_index:end]
                for ordered_zone in _beam_zone_orders(
                    zone,
                    task_info=task_info,
                    initial_position=initial_positions[crane],
                ):
                    if time.perf_counter() > deadline:
                        timed_out = True
                        break
                    partial = {key: list(value) for key, value in state.solution.items()}
                    partial[crane] = list(ordered_zone)
                    proxy = _complete_beam_proxy(
                        partial,
                        next_index=end,
                        sorted_tasks=sorted_tasks,
                        cranes=cranes,
                        next_crane_offset=crane_offset + 1,
                        task_info=task_info,
                        initial_positions=initial_positions,
                    )
                    evaluation = _evaluate_repair_solution(
                        proxy,
                        task_info=task_info,
                        base_config=base_config,
                        result_payload=result_payload,
                        decision=decision,
                        initial_positions=initial_positions,
                        settings=settings,
                        crane_speed_factors=speed_factors,
                    )
                    expanded_states += 1
                    boundaries = (*state.boundaries, end)
                    if float(evaluation["objective_value"]) < float(incumbent_eval["objective_value"]):
                        incumbent_solution = proxy
                        incumbent_eval = evaluation
                        cumulative = 0
                        incumbent_boundaries = [0]
                        for proxy_crane in cranes:
                            cumulative += len(proxy[proxy_crane])
                            incumbent_boundaries.append(cumulative)
                    candidate = BeamRepairState(
                        end,
                        partial,
                        float(evaluation["objective_value"]),
                        boundaries,
                    )
                    key = (end, boundaries)
                    previous = candidates_by_signature.get(key)
                    if previous is None or candidate.proxy_objective < previous.proxy_objective:
                        candidates_by_signature[key] = candidate
        if timed_out:
            break
        beam = sorted(
            candidates_by_signature.values(),
            key=lambda state: (state.proxy_objective, state.boundaries),
        )[: max(1, settings.beam_width)]
        if not beam:
            raise RuntimeError(f"Beam Search produced no states for QC{crane}.")

    if timed_out:
        best_eval = incumbent_eval
        best_boundaries = incumbent_boundaries
    else:
        best_state = min(beam, key=lambda state: state.proxy_objective)
        best_eval = _evaluate_repair_solution(
            best_state.solution,
            task_info=task_info,
            base_config=base_config,
            result_payload=result_payload,
            decision=decision,
            initial_positions=initial_positions,
            settings=settings,
            crane_speed_factors=speed_factors,
        )
        best_boundaries = list(best_state.boundaries)
    validation = validate_greedy_repair_result(
        base_config,
        best_eval["tasks"],
        decision.available_cranes,
        initial_positions=initial_positions,
    )
    return {
        "status": "BEAM_SEARCH_TIME_LIMIT" if timed_out else "BEAM_SEARCH_REPAIR",
        "method": "crane_aware_contiguous_zone_beam_search",
        "snapshot_id": build_snapshot_id(
            base_config=base_config,
            result_payload=result_payload,
            decision=decision,
            observation=observation,
        ),
        "reaction": decision.reaction,
        "reason": decision.reason,
        "beam_width": settings.beam_width,
        "boundary_candidates": boundary_limit,
        "configured_boundary_candidates": settings.beam_boundary_candidates,
        "time_limit_seconds": settings.beam_time_limit_seconds,
        "time_limit_reached": timed_out,
        "termination_reason": "time_limit_with_incumbent" if timed_out else "search_completed",
        "runtime_seconds": time.perf_counter() - started,
        "expanded_states": expanded_states,
        "boundaries": best_boundaries,
        "objective_value": best_eval["objective_value"],
        "departure_times": best_eval["departure_times"],
        "tasks": best_eval["tasks"],
        "validation": [message.replace("greedy", "beam-search") for message in validation],
        "active_disruptions": list(decision.active_disruptions),
    }


def build_primary_repair_result(
    *,
    base_config: dict[str, Any],
    result_payload: dict[str, Any],
    decision: DigitalTwinDecision,
    observation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    try:
        return build_hybrid_beam_sa_repair_result(
            base_config=base_config,
            result_payload=result_payload,
            decision=decision,
            observation=observation,
        )
    except Exception as exc:
        fallback = build_beam_search_repair_result(
            base_config=base_config,
            result_payload=result_payload,
            decision=decision,
            observation=observation,
        )
        fallback["hybrid_fallback_reason"] = str(exc)
        fallback["method"] = f"{fallback.get('method', 'beam_search')}_fallback"
        return fallback


def build_hybrid_beam_sa_repair_result(
    *,
    base_config: dict[str, Any],
    result_payload: dict[str, Any],
    decision: DigitalTwinDecision,
    observation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a disruption recovery plan using Beam Search followed by optional SA.

    The recovery is solved on the residual instance produced at the disruption
    time, so it uses the current base model objective and constraints:
    weighted departure time, unfinished-container penalty, latest departure,
    partial processing, crane travel, no-crossing, and safe distance.
    """

    observation = observation or {"time": decision.event_time}
    settings = _decision_settings(observation)
    started = time.perf_counter()
    disruption = {
        "type": "hybrid_recovery",
        "time": decision.event_time,
        "detected_disruptions": list(decision.detected_disruptions),
    }
    residual_config = build_residual_config(
        base_config=base_config,
        result_payload=result_payload,
        decision=decision,
        disruption=disruption,
        observation=observation,
    )
    instance = _load_instance_from_config_dict(residual_config)
    beam_params = BeamSearchParameters(
        beam_width=max(1, int(settings.beam_width)),
        keep_per_level=max(1, int(settings.beam_width)),
        candidate_cranes_per_task=None,
        allow_skip=True,
        objective_lookahead_weight=0.25,
        ordered_zone_seed_limit=max(6, int(settings.beam_boundary_candidates)),
    )
    beam_result = solve_beam_search(instance.model, parameters=beam_params)
    beam_validation = list(validate_event_solution(instance.model, beam_result, tolerance=1e-5))
    if not _has_no_validation_failures(beam_validation):
        raise RuntimeError(
            "Beam recovery failed physical validation: "
            + " | ".join(message for message in beam_validation if message.startswith("FAIL"))
        )
    best_result = beam_result
    best_validation = beam_validation
    best_method = "hybrid_beam_search_fast_recovery"
    sa_result: ScheduleResult | None = None
    sa_validation: list[str] = []

    if settings.hybrid_sa_enabled and beam_result.objective_value is not None:
        initial_state = _beam_result_to_sa_initial_state(instance.model, beam_result)
        sa_params = SimulatedAnnealingParameters(
            steps=max(1, int(settings.hybrid_sa_steps)),
            restarts=max(1, int(settings.hybrid_sa_restarts)),
            initial_temperature=1_000.0,
            final_temperature=0.5,
            random_seed=int(settings.hybrid_sa_seed),
            max_orientation_enumeration_cranes=max(1, int(settings.hybrid_sa_max_orientation_cranes)),
            initial_states=(initial_state,),
        )
        sa_result = solve_simulated_annealing(instance.model, parameters=sa_params)
        sa_validation = list(validate_event_solution(instance.model, sa_result, tolerance=1e-5))
        if (
            _has_no_validation_failures(sa_validation)
            and sa_result.objective_value is not None
            and (
                beam_result.objective_value is None
                or sa_result.objective_value + 1e-7 < beam_result.objective_value
            )
        ):
            best_result = sa_result
            best_validation = sa_validation
            best_method = "hybrid_beam_initialized_simulated_annealing"

    payload = _result_to_recovery_payload(
        best_result,
        best_validation,
        residual_config=residual_config,
        decision=decision,
    )
    payload.update(
        {
            "status": "HYBRID_REPAIR",
            "method": best_method,
            "event_time": decision.event_time,
            "time_origin": decision.event_time,
            "reaction": decision.reaction,
            "reason": decision.reason,
            "runtime_seconds": time.perf_counter() - started,
            "snapshot_id": build_snapshot_id(
                base_config=base_config,
                result_payload=result_payload,
                decision=decision,
                observation=observation,
            ),
            "residual_objective_model": (
                "alpha * sum(departure_time) + beta * unfinished_containers"
            ),
            "selected_solver": best_method,
            "beam_result": _compact_solver_record(beam_result, beam_validation, beam_params),
            "sa_result": (
                None
                if sa_result is None
                else _compact_solver_record(
                    sa_result,
                    sa_validation,
                    {
                        "steps": settings.hybrid_sa_steps,
                        "restarts": settings.hybrid_sa_restarts,
                        "seed": settings.hybrid_sa_seed,
                        "initialization": "beam_solution",
                    },
                )
            ),
            "active_disruptions": list(decision.active_disruptions),
        }
    )
    return payload


def _load_instance_from_config_dict(config: dict[str, Any]):
    with tempfile.TemporaryDirectory(prefix="digital_twin_residual_") as directory:
        path = Path(directory) / "residual_config.json"
        _write_json(path, config)
        return load_instance_from_config(path)


def _beam_result_to_sa_initial_state(
    model: Any,
    beam_result: ScheduleResult,
) -> tuple[int, ...]:
    tasks = tuple(sorted(positive_tasks(model), key=lambda task: (task.position, task.task_id)))
    cranes = tuple(model.crane_set)
    crane_to_index = {crane: index for index, crane in enumerate(cranes)}
    task_to_crane = {scheduled.task.task_id: scheduled.crane for scheduled in beam_result.tasks}
    fallback = tuple(min(len(cranes) - 1, index * len(cranes) // max(len(tasks), 1)) for index in range(len(tasks)))
    return tuple(
        crane_to_index.get(task_to_crane.get(task.task_id), fallback[index])
        for index, task in enumerate(tasks)
    )


def _has_no_validation_failures(validation: list[str]) -> bool:
    return not any(message.startswith("FAIL") for message in validation)


def _compact_solver_record(
    result: ScheduleResult,
    validation: list[str],
    parameters: Any,
) -> dict[str, Any]:
    return {
        "status": result.status,
        "objective_value": result.objective_value,
        "runtime_seconds": result.runtime_seconds,
        "unfinished_containers": sum(task.container_count for task in result.unscheduled_tasks),
        "validation_failures": [message for message in validation if message.startswith("FAIL")],
        "parameters": repr(parameters),
    }


def _result_to_recovery_payload(
    result: ScheduleResult,
    validation: list[str],
    *,
    residual_config: dict[str, Any],
    decision: DigitalTwinDecision,
) -> dict[str, Any]:
    crane_id_map = {
        int(new_id): int(physical_id)
        for new_id, physical_id in residual_config.get("digital_twin_metadata", {})
        .get("crane_id_map", {})
        .items()
    }
    event_time = decision.event_time
    return {
        "status": result.status,
        "objective_value": result.objective_value,
        "objective_bound": result.objective_bound,
        "mip_gap": result.mip_gap,
        "node_count": result.node_count,
        "termination_reason": result.termination_reason,
        "departure_times": result.departure_times,
        "absolute_departure_times": {
            ship: event_time + float(departure)
            for ship, departure in result.departure_times.items()
        },
        "validation": validation,
        "unfinished_containers": sum(task.container_count for task in result.unscheduled_tasks),
        "tasks": [
            {
                "crane": crane_id_map.get(item.crane, item.crane),
                "residual_crane": item.crane,
                "ship": item.task.ship_name,
                "hold": item.task.hold_index,
                "start": item.start,
                "finish": item.finish,
                "absolute_start": event_time + item.start,
                "absolute_finish": event_time + item.finish,
                "position": item.task.position,
                "work": item.work_duration,
                "completed_containers": item.completed_containers,
            }
            for item in result.tasks
        ],
        "unscheduled_tasks": [
            {
                "ship": task.ship_name,
                "hold": task.hold_index,
                "position": task.position,
                "remaining_containers": task.container_count,
                "remaining_work": task.processing_time,
            }
            for task in result.unscheduled_tasks
        ],
    }


def _task_key(task: dict[str, Any]) -> tuple[str, int]:
    return (str(task["ship"]), int(task["hold"]))


def _evaluate_repair_solution(
    solution: dict[int, list[tuple[str, int]]],
    *,
    task_info: dict[tuple[str, int], dict[str, Any]],
    base_config: dict[str, Any],
    result_payload: dict[str, Any],
    decision: DigitalTwinDecision,
    initial_positions: dict[int, float],
    settings: DecisionSettings,
    crane_speed_factors: dict[int, float] | None = None,
) -> dict[str, Any]:
    travel_speed = float(base_config["crane_travel_speed"])
    safe_distance = float(base_config.get("safe_distance", 0.0))
    scheduled: list[dict[str, Any]] = []
    workloads: dict[int, float] = {}
    travel_total = 0.0
    change_count = 0
    crane_speed_factors = crane_speed_factors or {}
    for crane in sorted(solution):
        available_time = 0.0
        position = float(initial_positions.get(crane, 0.0))
        workloads[crane] = 0.0
        speed_factor = max(float(crane_speed_factors.get(crane, 1.0)), 1e-6)
        for key in solution[crane]:
            task = task_info[key]
            travel_time = abs(float(task["position"]) - position) / max(travel_speed, 1e-9)
            start = available_time + travel_time
            nominal_work = float(task["work"])
            effective_work = nominal_work / speed_factor
            finish = start + effective_work
            planned_crane = task.get("planned_crane")
            if planned_crane not in {None, 0, crane}:
                change_count += 1
            scheduled.append(
                {
                    "crane": crane,
                    "ship": task["ship"],
                    "hold": task["hold"],
                    "start": start,
                    "finish": finish,
                    "position": task["position"],
                    "work": effective_work,
                    "nominal_work": nominal_work,
                    "speed_factor": speed_factor,
                    "remaining_containers": task["remaining_containers"],
                    "planned_crane": planned_crane,
                }
            )
            available_time = finish
            position = float(task["position"])
            workloads[crane] += effective_work
            travel_total += travel_time

    departure_times = _greedy_departure_times(
        base_config=base_config,
        result_payload=result_payload,
        event_time=decision.event_time,
        scheduled=scheduled,
    )
    ship_costs = {
        str(raw_ship["name"]): float(raw_ship.get("cost", 1.0))
        for raw_ship in base_config["ships"]
    }
    weighted_departure = sum(
        ship_costs.get(ship, 1.0) * float(departure)
        for ship, departure in departure_times.items()
    )
    order_risk = _solution_order_risk(
        scheduled,
        safe_distance=safe_distance,
    )
    if workloads:
        mean_work = sum(workloads.values()) / len(workloads)
        load_imbalance = sum(abs(value - mean_work) for value in workloads.values())
    else:
        load_imbalance = 0.0
    objective = (
        weighted_departure
        + settings.greedy_change_penalty * change_count
        + settings.greedy_travel_penalty * travel_total
        + settings.greedy_load_balance_penalty * load_imbalance
        + settings.greedy_order_violation_penalty * order_risk
    )
    return {
        "objective_value": objective,
        "departure_times": departure_times,
        "tasks": sorted(scheduled, key=lambda item: (item["crane"], item["start"], item["ship"], item["hold"])),
        "components": {
            "weighted_departure": weighted_departure,
            "change_count": change_count,
            "travel_total": travel_total,
            "load_imbalance": load_imbalance,
            "order_risk": order_risk,
        },
    }


def _solution_order_risk(
    tasks: list[dict[str, Any]],
    *,
    safe_distance: float,
    tolerance: float = 1e-6,
) -> int:
    risk = 0
    for left in tasks:
        for right in tasks:
            if int(left["crane"]) >= int(right["crane"]):
                continue
            if float(left["position"]) + safe_distance > float(right["position"]) + tolerance:
                risk += 1
    return risk


def solve_residual_config(
    *,
    residual_config_path: Path,
    output_dir: Path,
) -> tuple[ScheduleResult, list[str]]:
    instance = load_instance_from_config(residual_config_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    result = solve_continuous_event_model(
        instance.model,
        enforce_ordered_crane_zones=instance.enforce_ordered_crane_zones,
        time_limit_seconds=instance.time_limit_seconds,
        mip_gap=instance.mip_gap,
        stagnation_time_seconds=instance.stagnation_time_seconds,
        stagnation_gap_tolerance=instance.stagnation_gap_tolerance,
        stagnation_objective_tolerance=instance.stagnation_objective_tolerance,
        output_flag=instance.output_flag,
        focus=instance.focus,
        presolve=instance.presolve,
        cuts=instance.cuts,
        heuristics=instance.heuristics,
        threads=instance.threads,
        symmetry=instance.symmetry,
        numeric_focus=instance.numeric_focus,
        improve_start_gap=instance.improve_start_gap,
        no_rel_heur_time=instance.no_rel_heur_time,
        rins=instance.rins,
        collapse_order_vars=instance.collapse_order_vars,
        link_order_to_start_times=instance.link_order_to_start_times,
        use_branch_priorities=instance.use_branch_priorities,
        warm_start=instance.warm_start,
        output_lp_path=output_dir / "model.lp",
        log_path=output_dir / "gurobi.log",
    )
    messages = validate_event_solution(instance.model, result)
    if result.tasks:
        plot_event_solution(result, output_dir / "schedule.png")
    return result, messages


def _result_to_payload(result: ScheduleResult, validation: list[str]) -> dict[str, Any]:
    return {
        "status": result.status,
        "objective_value": result.objective_value,
        "objective_bound": result.objective_bound,
        "mip_gap": result.mip_gap,
        "runtime_seconds": result.runtime_seconds,
        "node_count": result.node_count,
        "termination_reason": result.termination_reason,
        "departure_times": result.departure_times,
        "validation": validation,
        "tasks": [
            {
                "crane": item.crane,
                "ship": item.task.ship_name,
                "hold": item.task.hold_index,
                "start": item.start,
                "finish": item.finish,
                "position": item.task.position,
                "work": item.task.processing_time,
            }
            for item in result.tasks
        ],
    }


def run_digital_twin_once(
    *,
    base_config_path: Path,
    previous_result_path: Path,
    observation_path: Path | None,
    disruption_path: Path | None,
    output_dir: Path,
    solve: bool,
) -> int:
    base_config = _load_json(base_config_path)
    previous_result = _load_json(previous_result_path)
    observation: dict[str, Any] | None = None
    if observation_path is not None:
        observation = _load_json(observation_path)
        decision = decide_reaction_from_observation(
            observation,
            base_config=base_config,
            result_payload=previous_result,
        )
        disruption = {
            "type": "auto_detected",
            "time": decision.event_time,
            "detected_disruptions": list(decision.detected_disruptions),
        }
    elif disruption_path is not None:
        disruption = _load_json(disruption_path)
        decision = decide_reaction(
            disruption,
            base_config=base_config,
            result_payload=previous_result,
        )
    else:
        raise ValueError("Provide either --observation or --disruption.")

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(
        output_dir / "decision.json",
        {
            "reaction": decision.reaction,
            "reason": decision.reason,
            "event_time": decision.event_time,
            "affected_crane": decision.affected_crane,
            "available_cranes": list(decision.available_cranes),
            "detected_disruptions": list(decision.detected_disruptions),
            "active_disruptions": list(decision.active_disruptions),
        },
    )

    if decision.reaction == "continue_current_plan":
        shutil.copyfile(previous_result_path, output_dir / "continued_plan_result.json")
        return 0

    primary_repair = build_primary_repair_result(
        base_config=base_config,
        result_payload=previous_result,
        decision=decision,
        observation=observation,
    )
    _write_json(output_dir / "primary_repair_result.json", primary_repair)

    residual_config = build_residual_config(
        base_config=base_config,
        result_payload=previous_result,
        decision=decision,
        disruption=disruption,
        observation=observation,
    )
    residual_config["snapshot_id"] = build_snapshot_id(
        base_config=base_config,
        result_payload=previous_result,
        decision=decision,
        observation=observation,
    )
    residual_config_path = output_dir / "residual_config.json"
    _write_json(residual_config_path, residual_config)

    if not solve:
        return 0

    result, validation = solve_residual_config(
        residual_config_path=residual_config_path,
        output_dir=output_dir,
    )
    result_payload = _result_to_recovery_payload(
        result,
        validation,
        residual_config=residual_config,
        decision=decision,
    )
    snapshot_id = residual_config["snapshot_id"]
    result_payload["based_on_snapshot_id"] = snapshot_id
    result_payload["current_snapshot_id"] = snapshot_id
    result_payload["acceptance_status"] = "accepted_current_snapshot"
    result_payload["acceptance_rule"] = (
        "Accept Gurobi only when based_on_snapshot_id equals the latest "
        "digital-twin snapshot and no newer disruption invalidated the solve."
    )
    _write_json(output_dir / "result.json", result_payload)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run an observation-driven digital twin reaction loop for crane disruptions.")
    parser.add_argument("--base-config", required=True, type=Path, help="Original instance config JSON.")
    parser.add_argument("--previous-result", required=True, type=Path, help="Previous schedule result JSON.")
    parser.add_argument("--observation", type=Path, help="Current field/sensor observation JSON.")
    parser.add_argument("--disruption", type=Path, help="Manual disruption event JSON for testing/backfill.")
    parser.add_argument("--output-dir", default=Path("outputs/digital_twin"), type=Path)
    parser.add_argument(
        "--no-solve",
        action="store_true",
        help="Only create decision.json and residual_config.json; do not call Gurobi.",
    )
    args = parser.parse_args()
    if args.observation is None and args.disruption is None:
        parser.error("one of --observation or --disruption is required")
    if args.observation is not None and args.disruption is not None:
        parser.error("--observation and --disruption are mutually exclusive")
    return run_digital_twin_once(
        base_config_path=args.base_config,
        previous_result_path=args.previous_result,
        observation_path=args.observation,
        disruption_path=args.disruption,
        output_dir=args.output_dir,
        solve=not args.no_solve,
    )


if __name__ == "__main__":
    raise SystemExit(main())
