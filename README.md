<div align="center">

# Quay Crane Recovery

**Scheduling under hard vessel departure deadlines and partial cargo completion**

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
![Recovery method](https://img.shields.io/badge/Recovery-Beam%20%2B%20SA-274060)
![Reproducible experiments](https://img.shields.io/badge/Experiments-deterministic-2E7D68)

[Overview](#overview) · [Quick start](#quick-start) · [Recovery flow](#recovery-flow) · [Experiments](#experiments) · [Repository map](#repository-map)

</div>

## Overview

This repository builds a new crane schedule after an operational disruption. The model uses the remaining workload, crane positions and handling rates, travel time, ordered crane zones, and hard departure deadlines. When capacity is insufficient, it can leave part of the cargo unfinished and accounts for that choice in the objective.

| Component | Role |
| --- | --- |
| Continuous-time MILP | Formulation and Gurobi benchmark, with incumbent, bound, gap, and status |
| Beam Search | Constructs the initial ordered-zone schedule |
| Simulated Annealing | Searches crane assignments and zone boundaries from the Beam schedule |
| Common validator | Checks feasibility and objective consistency before a schedule is returned |

## Quick start

Use Python 3.13 and a valid Gurobi license for MILP experiments.

```bash
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation --no-deps -e .
pytest -q
```

## Recovery flow

```mermaid
flowchart LR
    A[Residual state] --> B[Beam Search once]
    B --> C{Beam valid?}
    C -- No --> E[Raise an error]
    C -- Yes --> D[SA initialized from Beam]
    D --> F{SA valid and cheaper?}
    F -- Yes --> G[Return SA schedule]
    F -- No --> H[Return Beam schedule]
```

The publication protocol is in [`experiments/protocol.py`](experiments/protocol.py). It uses one Beam call (width 13, 12 ordered-zone seeds), followed by Beam-initialized SA (800 proposals, one restart). The live recovery entry is in [`src/quay_crane/recovery/workflow.py`](src/quay_crane/recovery/workflow.py). Both paths validate schedules and retain Beam if the SA candidate fails validation. An invalid initial Beam result is an error.

## Experiments

The experiment inputs are deterministic. The 24 paired base instances each have five disruption scenarios. The publication runner records model inputs, complete schedules, parameters, timings, and validation outcomes in its output directory.

```bash
# Run the 120 paired recovery cases and their analysis.
python tools/reproduce.py --paired --output runs/current

# Run every experiment family; MILP families require a Gurobi license.
python tools/reproduce.py --all --output runs/full
python tools/verify_results.py --output runs/full
```

Run `python tools/reproduce.py --help` to select individual families. Keep the same output directory when resuming an unchanged run; use a new directory after changing source code. The exact dependency versions are pinned in [`requirements.txt`](requirements.txt). Runtime measurements include final validation and exclude artifact writing.

## Repository map

```text
src/quay_crane/       Model, solvers, recovery workflow, validator
experiments/          Instance generation, publication protocol, analysis
configs/              Benchmark and recovery inputs
tests/                Unit and integration tests
tools/reproduce.py    Experiment runner
tools/verify_results.py  Independent result checks
```

Generated runs, caches, logs, and manuscript drafts are intentionally excluded from this source release. Gurobi is distributed separately and requires its own license. No software license is currently granted for this repository.
