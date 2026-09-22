"""Solver-neutral task and result data structures."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


Hold = tuple[str, int]


@dataclass(frozen=True)
class EventTask:
    task_id: int
    hold: Hold
    ship_name: str
    hold_index: int
    position: float
    processing_time: float
    container_count: float


@dataclass(frozen=True)
class ScheduledEventTask:
    task: EventTask
    crane: int
    start: float
    finish: float
    completed_containers: float
    work_duration: float


@dataclass(frozen=True)
class ScheduleResult:
    """Solver-neutral schedule, objective, and termination information."""

    status: str
    objective_value: float | None
    objective_bound: float | None
    mip_gap: float | None
    runtime_seconds: float | None
    node_count: float | None
    departure_times: dict[str, float]
    tasks: tuple[ScheduledEventTask, ...]
    unscheduled_tasks: tuple[EventTask, ...] = ()
    lp_path: Path | None = None
    termination_reason: str | None = None


# Compatibility alias for older experiment notebooks and saved import paths.
GurobiEventResult = ScheduleResult
