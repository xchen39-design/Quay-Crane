from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs" / "recovery"

from quay_crane.recovery.workflow import (
    _load_instance_from_config_dict,
    _load_json,
    build_primary_repair_result,
    build_residual_config,
    decide_reaction,
)


def _sample_inputs():
    base = _load_json(CONFIG_DIR / "base_config.json")
    result = _load_json(CONFIG_DIR / "sample_result.json")
    return base, result


def test_residual_config_matches_current_model_logic() -> None:
    base, result = _sample_inputs()
    decision = decide_reaction(
        {
            "type": "task_progress_delay",
            "time": 1.0,
            "crane": 1,
            "ship": "V1",
            "hold": 2,
            "speed_factor": 0.5,
            "evidence_count": 2,
        },
        base_config=base,
        result_payload=result,
    )
    residual = build_residual_config(
        base_config=base,
        result_payload=result,
        decision=decision,
        disruption={"type": "test", "time": 1.0},
        observation={"time": 1.0},
    )
    assert all(ship.get("max_berth_time") is not None for ship in residual["ships"])
    assert all(ship.get("scheduled_departure_time") is None for ship in residual["ships"])
    instance = _load_instance_from_config_dict(residual)
    assert instance.model.objective_time_coefficient == 100.0
    assert instance.model.objective_penalty_coefficient == 10_000.0
    assert all(ship.latest_departure_time is not None for ship in instance.model.ships)


def test_hybrid_repair_is_valid_and_uses_current_objective() -> None:
    base, result = _sample_inputs()
    decision = decide_reaction(
        {
            "type": "task_progress_delay",
            "time": 1.0,
            "crane": 1,
            "ship": "V1",
            "hold": 2,
            "speed_factor": 0.5,
            "evidence_count": 2,
        },
        base_config=base,
        result_payload=result,
    )
    repair = build_primary_repair_result(
        base_config=base,
        result_payload=result,
        decision=decision,
        observation={"time": 1.0, "hybrid_sa_steps": 20, "hybrid_sa_restarts": 1},
    )
    assert repair["status"] == "HYBRID_REPAIR"
    assert repair["residual_objective_model"] == "alpha * sum(departure_time) + beta * unfinished_containers"
    assert "hybrid_fallback_reason" not in repair
    assert not any(message.startswith("FAIL") for message in repair["validation"])
    assert not repair["beam_result"]["validation_failures"]
    if repair["sa_result"] is not None:
        assert not repair["sa_result"]["validation_failures"]
        assert repair["objective_value"] <= max(
            repair["beam_result"]["objective_value"],
            repair["sa_result"]["objective_value"],
        )


def test_confirmed_slow_crane_is_retained_at_observed_rate() -> None:
    base, result = _sample_inputs()
    decision = decide_reaction(
        {
            "type": "slow_crane",
            "time": 1.0,
            "crane": 1,
            "speed_factor": 0.5,
            "evidence_count": 2,
        },
        base_config=base,
        result_payload=result,
    )
    assert decision.reaction == "rerun_with_available_cranes"
    assert decision.available_cranes == (1, 2)
    residual = build_residual_config(
        base_config=base,
        result_payload=result,
        decision=decision,
        disruption={"type": "slow_crane", "time": 1.0},
        observation={
            "time": 1.0,
            "cranes": [
                {"crane": 1, "status": "working", "speed_factor": 0.5, "position": 1.0},
                {"crane": 2, "status": "working", "position": 4.0},
            ],
        },
    )
    assert residual["crane_productivities"] == {"1": 5.0, "2": 10.0}
    repair = build_primary_repair_result(
        base_config=base,
        result_payload=result,
        decision=decision,
        observation={
            "time": 1.0,
            "hybrid_sa_steps": 20,
            "cranes": [
                {"crane": 1, "status": "working", "speed_factor": 0.5, "position": 1.0},
                {"crane": 2, "status": "working", "position": 4.0},
            ],
        },
    )
    assert repair["status"] == "HYBRID_REPAIR"
    assert {task["crane"] for task in repair["tasks"]} <= {1, 2}
    assert repair["beam_result"]["validation_failures"] == []
    assert not any(message.startswith("FAIL") for message in repair["validation"])


if __name__ == "__main__":
    for name, func in sorted(globals().items()):
        if name.startswith("test_"):
            func()
            print(f"PASS {name}")


def test_primary_repair_propagates_hybrid_error(monkeypatch) -> None:
    import pytest
    import quay_crane.recovery.workflow as workflow

    def fail(**kwargs):
        raise RuntimeError("Beam validation failed")

    def unexpected(**kwargs):
        raise AssertionError("alternate Beam repair must not run")

    monkeypatch.setattr(workflow, "build_hybrid_beam_sa_repair_result", fail)
    monkeypatch.setattr(workflow, "build_beam_search_repair_result", unexpected)
    with pytest.raises(RuntimeError, match="Beam validation failed"):
        workflow.build_primary_repair_result(
            base_config={}, result_payload={}, decision=None
        )
