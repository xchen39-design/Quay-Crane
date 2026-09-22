"""Domain model and paper assumptions for quay-crane scheduling."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import math
from typing import Iterable, Literal


Formulation = Literal["SCA1", "SCA2"]


PAPER_ASSUMPTIONS = (
    "A fixed number C of shore cranes is available, each with an observed productivity r_k.",
    "Ships are divided into bay-level hold tasks; H_i is the number of hold tasks of ship i.",
    "Each hold has n_ij containers and may be processed partially before the ship leaves.",
    "The completed container count q_ij determines processing time through crane productivity.",
    "Cranes move horizontally along the quay and cannot process holds while moving.",
    "A ship may depart early after all containers are completed, but must depart no later than L_i = a_i + m_i.",
    "If a ship leaves with unfinished containers, the remaining containers are penalized.",
    "The planning horizon is a continuous interval [0, T].",
    "Each hold is assigned to at most one crane in the baseline event model.",
    "For the crane-indexed spatial extension, cranes keep their rail order and maintain a safe distance s.",
)


@dataclass(frozen=True)
class Ship:
    """Ship parameters for the continuous-time crane allocation model.

    Static instances are represented by setting arrival_time = 0.
    The hold_work values are processing times in real time units, not
    discretized periods.
    """

    name: str
    hold_work: tuple[float, ...]
    cost: float
    minimum_berth_time: float = 0.0
    arrival_time: float = 0.0
    scheduled_departure_time: float | None = None
    max_berth_time: float | None = None
    hold_container_counts: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("ship name must not be empty")
        if not self.hold_work:
            raise ValueError("ship must have at least one hold")
        if any(work < 0 for work in self.hold_work):
            raise ValueError("hold work t_ij must be nonnegative")
        if self.hold_container_counts is not None:
            if len(self.hold_container_counts) != len(self.hold_work):
                raise ValueError("hold_container_counts must have the same length as hold_work")
            if any(count < 0 for count in self.hold_container_counts):
                raise ValueError("hold_container_counts cannot contain negative values")
        if self.cost < 0:
            raise ValueError("legacy ship cost must be nonnegative")
        if self.minimum_berth_time < 0:
            raise ValueError("minimum berth time tau_i must be nonnegative")
        if self.arrival_time < 0:
            raise ValueError("arrival time a_i must be nonnegative")
        if self.scheduled_departure_time is not None:
            if self.scheduled_departure_time <= self.arrival_time:
                raise ValueError("scheduled departure time must be after arrival time")
        if self.max_berth_time is not None:
            if self.max_berth_time <= 0:
                raise ValueError("maximum berth time must be positive")

    @property
    def hold_count(self) -> int:
        return len(self.hold_work)

    @property
    def latest_departure_time(self) -> float | None:
        if self.max_berth_time is not None:
            return self.arrival_time + self.max_berth_time
        return self.scheduled_departure_time


@dataclass(frozen=True)
class CraneAllocationModel:
    """Continuous-time dynamic crane allocation model.

    The static case is the special case where arrival_time a_i = 0 for every
    ship. The SCA1 formulation includes crane-indexed spatial constraints for
    no-crossing and safe distance; SCA2 keeps the aggregate continuous
    crane-effort relaxation.
    """

    ships: tuple[Ship, ...]
    cranes: int
    horizon: float
    formulation: Formulation = "SCA1"
    delta_upper_bounds: dict[tuple[str, int], float] | None = None
    hold_positions: dict[tuple[str, int], float] | None = None
    quay_length: float | None = None
    initial_crane_positions: dict[int, float] | None = None
    safe_distance: float = 0.0
    crane_travel_speed: float = 1.0
    big_m: float = 1_000_000.0
    objective_time_coefficient: float = 100.0
    objective_penalty_coefficient: float = 10_000.0
    crane_productivities: dict[int, float] | None = None

    def __post_init__(self) -> None:
        if not self.ships:
            raise ValueError("model must include at least one ship")
        if self.cranes <= 0:
            raise ValueError("number of cranes C must be positive")
        if self.horizon <= 0:
            raise ValueError("horizon T must be positive")
        if self.safe_distance < 0:
            raise ValueError("safe distance s must be nonnegative")
        if self.crane_travel_speed <= 0:
            raise ValueError("crane travel speed v must be positive")
        if self.big_m <= 0:
            raise ValueError("big-M constant must be positive")
        if self.objective_time_coefficient <= 0:
            raise ValueError("objective time cost coefficient alpha must be positive")
        if self.objective_penalty_coefficient <= 0:
            raise ValueError("objective penalty cost coefficient beta must be positive")
        if self.crane_productivities is not None:
            if set(self.crane_productivities) != set(self.crane_set):
                raise ValueError("crane_productivities must define r_k for every crane")
            if any(not math.isfinite(rate) or rate <= 0 for rate in self.crane_productivities.values()):
                raise ValueError("every crane productivity r_k must be positive")
        if self.formulation not in {"SCA1", "SCA2"}:
            raise ValueError("formulation must be 'SCA1' or 'SCA2'")
        names = [ship.name for ship in self.ships]
        if len(names) != len(set(names)):
            raise ValueError("ship names must be unique")
        if any(ship.arrival_time >= self.horizon for ship in self.ships):
            raise ValueError("arrival time a_i must be smaller than horizon T")
        if any(ship.max_berth_time is None for ship in self.ships):
            raise ValueError("each ship must define max_berth_time so L_i = a_i + m_i is known")
        if any(
            ship.arrival_time + ship.minimum_berth_time >= self.horizon
            for ship in self.ships
        ):
            raise ValueError("a_i + tau_i must be smaller than horizon T")
        if any(
            ship.latest_departure_time > self.horizon
            for ship in self.ships
        ):
            raise ValueError("latest departure time L_i must not exceed horizon T")
        if any(
            ship.latest_departure_time < ship.arrival_time + ship.minimum_berth_time
            for ship in self.ships
        ):
            raise ValueError("latest departure time L_i must allow the minimum berth time")
        if self.formulation == "SCA2" and self.delta_upper_bounds is not None:
            raise ValueError("SCA2 assumes Delta_ij(t) = 1")
        if self.formulation == "SCA1" and self.hold_positions is None:
            raise ValueError("SCA1 spatial constraints require fixed hold_positions p_ij")
        if self.formulation == "SCA1" and self.quay_length is None:
            raise ValueError("SCA1 spatial constraints require quay_length G")
        if self.quay_length is not None and self.quay_length <= 0:
            raise ValueError("quay length G must be positive")
        if self.delta_upper_bounds is not None:
            expected_keys = {
                (ship.name, hold_index)
                for ship in self.ships
                for hold_index in range(1, ship.hold_count + 1)
            }
            actual_keys = set(self.delta_upper_bounds)
            if actual_keys != expected_keys:
                raise ValueError("delta_upper_bounds must define Delta_ij for every i, j")
            if any(value < 0 for value in self.delta_upper_bounds.values()):
                raise ValueError("Delta_ij(t) must be nonnegative")
        if self.hold_positions is not None:
            expected_keys = {
                (ship.name, hold_index)
                for ship in self.ships
                for hold_index in range(1, ship.hold_count + 1)
            }
            actual_keys = set(self.hold_positions)
            if actual_keys != expected_keys:
                raise ValueError("hold_positions must define p_ij for every i, j")
            if self.quay_length is not None:
                if any(position < 1 or position > self.quay_length for position in self.hold_positions.values()):
                    raise ValueError("hold positions p_ij must lie within the quay interval [1, G]")
        if self.initial_crane_positions is not None:
            expected_cranes = set(self.crane_set)
            actual_cranes = set(self.initial_crane_positions)
            if actual_cranes != expected_cranes:
                raise ValueError("initial_crane_positions must define b_q for every q")
            if self.quay_length is not None:
                if any(
                    position < 1 or position > self.quay_length
                    for position in self.initial_crane_positions.values()
                ):
                    raise ValueError("initial crane positions b_q must lie within [1, G]")
            ordered_initial = [
                self.initial_crane_positions[crane]
                for crane in self.crane_set
            ]
            if any(
                right - left < self.safe_distance
                for left, right in zip(ordered_initial, ordered_initial[1:])
            ):
                raise ValueError("initial crane positions must respect safe distance and no-crossing order")
        elif self.formulation == "SCA1" and self.quay_length is not None:
            default_last_position = 1 + (self.cranes - 1) * self.safe_distance
            if default_last_position > self.quay_length:
                raise ValueError(
                    "default initial crane positions exceed quay length; "
                    "provide initial_crane_positions b_q explicitly"
                )

    @classmethod
    def from_ships(
        cls,
        ships: Iterable[Ship],
        cranes: int,
        horizon: float,
        formulation: Formulation = "SCA1",
        delta_upper_bounds: dict[tuple[str, int], float] | None = None,
        hold_positions: dict[tuple[str, int], float] | None = None,
        quay_length: float | None = None,
        initial_crane_positions: dict[int, float] | None = None,
        safe_distance: float = 0.0,
        crane_travel_speed: float = 12.0,
        big_m: float = 1_000_000.0,
        objective_time_coefficient: float = 100.0,
        objective_penalty_coefficient: float = 10_000.0,
        crane_productivities: dict[int, float] | None = None,
    ) -> CraneAllocationModel:
        return cls(
            ships=tuple(ships),
            cranes=cranes,
            horizon=horizon,
            formulation=formulation,
            delta_upper_bounds=delta_upper_bounds,
            hold_positions=hold_positions,
            quay_length=quay_length,
            initial_crane_positions=initial_crane_positions,
            safe_distance=safe_distance,
            crane_travel_speed=crane_travel_speed,
            big_m=big_m,
            objective_time_coefficient=objective_time_coefficient,
            objective_penalty_coefficient=objective_penalty_coefficient,
            crane_productivities=crane_productivities,
        )

    @property
    def ship_set(self) -> tuple[str, ...]:
        return tuple(ship.name for ship in self.ships)

    @property
    def hold_set(self) -> dict[str, tuple[int, ...]]:
        return {
            ship.name: tuple(range(1, ship.hold_count + 1))
            for ship in self.ships
        }

    @property
    def crane_set(self) -> tuple[int, ...]:
        return tuple(range(1, self.cranes + 1))

    @cached_property
    def crane_productivity(self) -> dict[int, float]:
        """Return the canonical observed rate ``r_k`` for every crane.

        Older homogeneous instances store nominal full-hold durations in
        ``Ship.hold_work``.  For those instances only, infer their common rate
        from the first positive hold so existing inputs remain readable.
        """

        if self.crane_productivities is not None:
            return dict(self.crane_productivities)
        inferred: list[float] = []
        for ship in self.ships:
            counts = ship.hold_container_counts
            if counts is None:
                continue
            for count, work in zip(counts, ship.hold_work):
                if count > 0 and work > 0:
                    inferred.append(float(count) / float(work))
        rate = inferred[0] if inferred else 1.0
        if any(abs(value - rate) > 1e-7 * max(1.0, abs(rate)) for value in inferred[1:]):
            raise ValueError(
                "legacy hold_work implies inconsistent rates; provide crane_productivities explicitly"
            )
        return {crane: rate for crane in self.crane_set}

    @property
    def time_domain(self) -> str:
        return f"[0, {self.horizon}] subset of R_+"

    @property
    def service_time_domain(self) -> dict[str, str]:
        return {
            ship.name: f"[{ship.arrival_time}, {ship.latest_departure_time}]"
            for ship in self.ships
        }

    @property
    def hold_work(self) -> dict[tuple[str, int], float]:
        return {
            (ship.name, hold_index): work
            for ship in self.ships
            for hold_index, work in enumerate(ship.hold_work, start=1)
        }

    @property
    def hold_container_count(self) -> dict[tuple[str, int], int | float]:
        return {
            (ship.name, hold_index): (
                ship.hold_container_counts[hold_index - 1]
                if ship.hold_container_counts is not None
                else work
            )
            for ship in self.ships
            for hold_index, work in enumerate(ship.hold_work, start=1)
        }

    @property
    def arrival_time(self) -> dict[str, float]:
        return {ship.name: ship.arrival_time for ship in self.ships}

    @property
    def minimum_berth_time(self) -> dict[str, float]:
        return {
            ship.name: ship.minimum_berth_time
            for ship in self.ships
        }

    @property
    def latest_departure_time(self) -> dict[str, float | None]:
        return {ship.name: ship.latest_departure_time for ship in self.ships}

    @property
    def hold_position(self) -> dict[tuple[str, int], float] | str:
        if self.hold_positions is not None:
            return dict(self.hold_positions)
        return "p_ij is a fixed input position for each hold; no berth allocation is modeled"

    @property
    def initial_crane_position(self) -> dict[int, float] | str:
        if self.initial_crane_positions is not None:
            return dict(self.initial_crane_positions)
        if self.quay_length is None:
            return "b_q is the fixed initial position of crane q"
        return {
            crane: 1 + (crane - 1) * self.safe_distance
            for crane in self.crane_set
        }

    @property
    def delta_upper_bound(self) -> dict[tuple[str, int], float] | str:
        if self.delta_upper_bounds is not None:
            return dict(self.delta_upper_bounds)
        return "legacy parameter not used by the current partial-container event model"

    @property
    def crane_movement_time(self) -> dict[tuple[str, int, str, int], float] | str:
        """mu_ij,i'j': continuous travel time between two fixed hold positions."""

        if self.hold_positions is None:
            return "mu_ij,i'j' is derived from fixed hold positions p_ij and crane speed v"
        return {
            (ship.name, hold_index, other_ship.name, other_hold_index): (
                abs(
                    self.hold_positions[(ship.name, hold_index)]
                    - self.hold_positions[(other_ship.name, other_hold_index)]
                )
                / self.crane_travel_speed
            )
            for ship in self.ships
            for hold_index in range(1, ship.hold_count + 1)
            for other_ship in self.ships
            for other_hold_index in range(1, other_ship.hold_count + 1)
        }

    @property
    def initial_crane_movement_time(self) -> dict[tuple[int, str, int], float] | str:
        """mu0_q,ij: continuous travel time from crane q's initial position to hold (i,j)."""

        if self.hold_positions is None or not isinstance(self.initial_crane_position, dict):
            return "mu0_q,ij is derived from b_q, p_ij, and crane speed v"
        initial_positions = self.initial_crane_position
        return {
            (crane, ship.name, hold_index): (
                abs(
                    self.hold_positions[(ship.name, hold_index)]
                    - initial_positions[crane]
                )
                / self.crane_travel_speed
            )
            for crane in self.crane_set
            for ship in self.ships
            for hold_index in range(1, ship.hold_count + 1)
        }

    @property
    def decision_variables(self) -> dict[str, str]:
        variables = {
            "y[i,j,k]": "binary assignment variable; 1 if crane k processes hold (i,j)",
            "s[i,j]": "continuous start time of hold (i,j)",
            "f[i,j]": "continuous finish time of hold (i,j)",
            "q[i,j]": "continuous completed-container count; 0 <= q_ij <= n_ij",
            "p[i,j]": "continuous processing duration; p_ij = q_ij / r_k for the assigned crane",
            "d[i]": "actual departure time of ship i",
            "rho[i]": "binary unfinished-departure indicator; 1 if ship i leaves with unfinished containers",
            "o[u,v,k]": "binary sequencing variable for two holds assigned to the same crane",
        }
        if self.formulation == "SCA1":
            variables.update(
                {
                    "ordered crane zones": (
                        "crane assignment respects quay order; a lower-index crane "
                        "cannot work to the right of a higher-index crane"
                    ),
                }
            )
        return variables

    @property
    def objective(self) -> str:
        return (
            "minimize sum_i alpha * d_i + "
            "sum_i beta * sum_j (n_ij - q_ij), where alpha is vessel-hour cost "
            "and beta is unfinished-container penalty cost"
        )

    @property
    def constraints(self) -> tuple[str, ...]:
        constraints = (
            "L_i = a_i + m_i is the latest departure time when max berth time m_i is given.",
            "0 <= q_ij <= n_ij, for all holds (i,j).",
            "p_ij = q_ij / r_k when hold (i,j) is assigned to crane k.",
            "sum_k y_ijk <= 1, for all holds (i,j); each hold is processed by at most one crane.",
            "q_ij <= n_ij * sum_k y_ijk, for all holds (i,j); containers can be completed only if a crane is assigned.",
            "s_ij >= a_i when sum_k y_ijk = 1; work cannot start before the ship arrives.",
            "f_ij = s_ij + p_ij, for all holds (i,j).",
            "d_i >= f_ij for every scheduled positive-work hold of ship i.",
            "a_i + tau_i <= d_i <= L_i, for every ship i with latest departure L_i.",
            "If any q_ij < n_ij for ship i, then rho_i = 1 and d_i = L_i.",
            "If q_ij = n_ij for all holds of ship i, then rho_i = 0 and d_i may equal the last hold finish time.",
        )
        if self.formulation == "SCA1":
            constraints += (
                "For each crane k, two assigned holds u and v cannot overlap in time.",
                "If crane k processes u before v, then s_v >= f_u + |p_u - p_v| / v_crane.",
                "If crane k processes v before u, then s_u >= f_v + |p_v - p_u| / v_crane.",
                (
                    "If crane k starts with hold (i,j), then "
                    "s_ij >= a_i and s_ij >= |p_ij - b_k| / v_crane."
                ),
                "Ordered crane-zone constraints enforce no crossing: lower-index cranes cannot be assigned to holds right of higher-index cranes.",
                "Adjacent cranes must respect safe distance s in their initial positions and ordered working zones.",
                "All hold positions p_ij and initial crane positions b_k must lie in [1, G].",
                "Ship arrival/max-stay schedule is treated as a fixed external input; berth handoff is assumed operationally consistent and is not optimized here.",
            )
        return constraints

    def summary(self) -> dict[str, object]:
        """Return the continuous-time model in sets, parameters, variables, and constraints."""

        return {
            "formulation": self.formulation,
            "assumptions": PAPER_ASSUMPTIONS,
            "note": (
                "This is a continuous-time event formulation with partial hold "
                "processing. Ships may leave with unfinished containers at their "
                "latest departure time, and unfinished containers are penalized."
            ),
            "sets": {
                "ships": self.ship_set,
                "holds": self.hold_set,
                "cranes": self.crane_set,
                "time": self.time_domain,
                "service_time": self.service_time_domain,
            },
            "parameters": {
                "S": len(self.ships),
                "C": self.cranes,
                "T": self.horizon,
                "H_i": {
                    ship.name: ship.hold_count
                    for ship in self.ships
                },
                "n_ij": self.hold_container_count,
                "full_hold_time_ij": self.hold_work,
                "a_i": self.arrival_time,
                "tau_i": self.minimum_berth_time,
                "L_i": self.latest_departure_time,
                "alpha": self.objective_time_coefficient,
                "beta": self.objective_penalty_coefficient,
                "p_ij": self.hold_position,
                "G": self.quay_length,
                "b_q": self.initial_crane_position,
                "s": self.safe_distance,
                "v": self.crane_travel_speed,
                "r_k": self.crane_productivity,
                "mu_ij,i'j'": self.crane_movement_time,
                "mu0_q,ij": self.initial_crane_movement_time,
                "M": self.big_m,
            },
            "decision_variables": self.decision_variables,
            "objective": self.objective,
            "constraints": self.constraints,
        }


def DynamicShip(
    name: str,
    hold_work: tuple[float, ...],
    cost: float,
    arrival_time: float,
    minimum_berth_time: float = 0.0,
) -> Ship:
    """Backward-compatible constructor for the old dynamic ship signature."""

    return Ship(
        name=name,
        hold_work=hold_work,
        cost=cost,
        minimum_berth_time=minimum_berth_time,
        arrival_time=arrival_time,
    )


StaticCraneAllocationModel = CraneAllocationModel
DynamicCraneAllocationModel = CraneAllocationModel
