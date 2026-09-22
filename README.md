# A State-Driven Recovery Framework for Ordered-Zone Continuous-Time Quay Crane Scheduling with Hard Departures and Partial Completion

Research code for reconstructing quay-crane schedules after disruptions. The
model accounts for remaining workloads, crane-specific handling rates, travel,
ordered-zone separation, hard vessel departures, and partial completion. Synthetic
experiments compare solution quality, recovery performance, and computational cost.

## Methods

- **MILP / Gurobi:** continuous-time optimization of assignment, sequencing,
  departure, and completed work; reports incumbents, bounds, and solver status.
- **Beam Search:** deterministic construction with ordered-zone seeds, orientation
  evaluation, and residual-work tail filling.
- **Simulated Annealing:** feasible monotone assignments, fixed random seeds,
  geometric cooling, and declared proposal budgets.
- **Hybrid recovery:** Beam-initialized annealing with validation and selection of
  the better passing candidate.
- **Comparison methods:** simple workload partitioning and travel/deadline-aware
  local repair, plus restriction, productivity, ablation, sensitivity, robustness,
  rolling-state, and local-budget experiments.

## Repository structure

```text
README.md
pyproject.toml
requirements.txt
.gitignore
src/quay_crane/             # Model, solvers, recovery, and common validator
experiments/               # Deterministic generators, protocol, and analysis
configs/                   # Benchmark input, rolling trace, and test fixtures
tests/                     # Unit and integration tests
tools/reproduce.py         # Canonical experiment and analysis entry point
tools/verify_results.py    # Read-only result verification
```

Core and paired inputs are generated deterministically. I9 uses
`configs/benchmarks/medium_instance.json`; rolling recovery uses
`configs/rolling_trace.json`. No external research data are required.

## Requirements and installation

The validated environment uses **CPython 3.13.7** on macOS/Linux and the exact
dependency versions in `requirements.txt`, including **gurobipy 13.0.2**.
The package declares Python >=3.11; use the validated version for reproduction.
A usable Gurobi license is required for MILP experiments and solver integration
tests. Installing `gurobipy` does not provide a license suitable for every model
size. Configure your Gurobi license through standard license discovery or
license-server environment settings.

Run these commands from the repository root:

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation --no-deps -e .
```

Run the tests:

```sh
python -m pytest -q
```

## Canonical reproduction

Use the canonical runner for all nine experiment families:

```sh
python tools/reproduce.py --core
python tools/reproduce.py --paired
python tools/reproduce.py --restriction
python tools/reproduce.py --heterogeneous
python tools/reproduce.py --beam-ablation
python tools/reproduce.py --objective-sensitivity
python tools/reproduce.py --sa-robustness
python tools/reproduce.py --rolling
python tools/reproduce.py --local-budget
python tools/reproduce.py --analyze
python tools/verify_results.py
```

Alternatively, run all families and their analysis with:

```sh
python tools/reproduce.py --all
python tools/verify_results.py
```

Each family command also analyzes available results. The explicit `--analyze`
command recalculates statistics and tables without optimization. Protocol settings
are defined in `experiments/protocol.py` and `experiments/publication.py`.
Core Gurobi optimization limits are 5 seconds for I1, 10 for I3, 3600 for I11/I12,
and 1800 for other instances; restriction solves use 300 seconds each.
Model construction and validation add to measured runtime. Preserve these budgets.

**Time-limited Gurobi incumbents are not certified optima.** Interpret them with
their recorded bounds, gaps, and termination status. Wall-time stopping can change
incumbents across machines; runtime equality is not a reproducibility guarantee.

## Outputs and verification

Each family writes complete model inputs, schedules, configurations, timings, and
validation records to `runs/canonical/FAMILY/raw.jsonl`. Its `manifest.json`
records source and environment provenance, completion status, and a raw-file
checksum. Analysis writes numerical JSON, CSV, LaTeX fragments, and summary reports
under `runs/canonical/generated/`. Generated files are ignored by Git.

Repeat a family command with unchanged source and the same output directory to
resume completed records. Changed source requires a new output directory. Supply
`--output runs/NEW_RUN` consistently to reproduction and verification commands
when choosing a different directory.

`python tools/verify_results.py` checks all nine families, record counts and
uniqueness, raw checksums, schedule feasibility, rolling-workload conservation, and
agreement between recalculated values and generated JSON. It does not optimize
or write files. If manuscript reference JSON tables are supplied separately:

```sh
python tools/verify_results.py --reference manuscript/generated
```

Without `--reference`, manuscript-value agreement is reported as `NOT CHECKED`.
Reference tables are optional verification inputs, never experiment inputs.

The common validator checks assignment and workload consistency, assigned-crane
processing durations, initial and same-crane travel, temporal nonoverlap, ordered
zones, hard departures, and objective values. Validation tolerance is `1e-5`;
numerical comparison uses absolute tolerance `1e-7`. Table presentation uses six
significant digits. Relaxation witnesses disable zone checks only. Nominal-rate
diagnostics are evaluated separately from returned dispatch schedules. Validation
does not simulate cross-crane travel trajectories or idle-crane parking geometry.

## Reproducibility status

Protocol `canonical-2026-09-21-v1` has completed all nine experiment families with
no deferred cases: 1,469 records, including 1,447 passing returned schedules and
seven passing relaxation witnesses. The 15 nominal-rate diagnostic failures are
expected and separately classified. Recalculated numerical results match the
manuscript reference JSON within `1e-7`; all 38 tests passed in the release
environment. These checks describe the completed verification, not a guarantee
of identical wall-clock measurements on another machine.

## Citation

Citation placeholder: *A State-Driven Recovery Framework for Ordered-Zone
Continuous-Time Quay Crane Scheduling with Hard Departures and Partial
Completion*. Publication metadata and DOI will be added when available. No DOI
is currently specified for this repository.

## License

No software license is currently specified. This repository does not presently
grant an explicit software license; contact the authors regarding permitted use.
Gurobi is subject to its own licensing terms.
