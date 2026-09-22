# Quay-crane publication reproduction

Source-only release of protocol `canonical-2026-09-21-v1`. The completed local
experiment evidence is kept separately from this repository. Generated results,
manuscript files, acceptance archives, environments, and logs are not distributed
here. Publication commands use only the included code and synthetic inputs.

## Environment

Use CPython **3.13.7**, macOS/Linux, and a usable **Gurobi 13.0.2** license.
Run all commands from this repository's root:

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation --no-deps -e .
python -m pytest -q
```

`requirements.txt` preserves the exact canonical dependency pins previously named
`requirements.lock` in the manuscript. Standard Gurobi license discovery is used;
configure the Gurobi license environment when your license server requires it.
No research folder, historical results, IDE settings, or external data are needed.

## Reproduce every experiment

Execute each family once, in this order:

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

Alternatively, replace the nine family commands with:

```sh
python tools/reproduce.py --all
python tools/verify_results.py
```

The full suite can take hours. Do not shorten the declared budgets. The canonical
runner always includes all twelve Core cases, regardless of development-script
environment switches. Direct `python -m experiments...` entry points are older
development utilities; use `tools/reproduce.py` for the publication protocol.

Every completed record is appended to `runs/canonical/FAMILY/raw.jsonl`. The
manifest records models, configurations, source digest, commit, dependencies,
platform, timestamps, and validation status. Repeat the same command with the same
source and output directory to resume: saved records are reused after checking
their model. Do not modify source during execution. Changed source requires a new
directory, selected with `--output runs/NEW_RUN` on every command, including
analysis and verification. Old acceptance checkpoints belong to their original
checkout; this repackaged release intentionally has its own source digest.

Analysis revalidates schedules and writes numerical JSON, CSV, and LaTeX under
`runs/canonical/generated/`. Missing families remain explicitly pending.
`tools/verify_results.py` requires all nine complete families, unique records,
matching raw checksums, valid returned schedules, conserved rolling workload, and
agreement between recalculated values and saved generated JSON. It is read-only
and never launches optimization or writes tables.

For an optional comparison against separately retained manuscript JSON tables:

```sh
python tools/verify_results.py --reference manuscript/generated
```

That optional directory must be supplied separately and is ignored by Git. It is
never used to generate experiments. This source-only distribution cannot itself
certify agreement with a manuscript it does not contain. The analysis gate retains
its separate manuscript/clean-clone status; a successful numerical verification
does not claim PDF verification.

## Inputs and protocol

`experiments/publication.py` dispatches all nine families. `experiments/protocol.py`
defines the canonical methods; `experiments/publication_analysis.py` defines the
statistics and table calculations. Core and paired instances are deterministic.
I9 uses `configs/benchmarks/medium_instance.json`; rolling uses
`configs/rolling_trace.json`. Recovery files under `configs/recovery/` are small
synthetic integration-test fixtures, not archived experimental evidence.

| Family | Records | Inputs and fixed protocol |
|---|---:|---|
| Core | 36 | I1–I12, exact/Beam/SA; Beam width/keep 20, lookahead .25, six seeds; SA seed 42 |
| Paired | 360 | E01–E24, five transformations, three methods; master seed 20260725 |
| Restriction | 14 | I1–I7, ordered-zone and relaxed MILP, 300 seconds per solve |
| Heterogeneous | 45 | I8, severities .1/.2/.3, seeds 0–4; retain/remove/nominal diagnostic |
| Beam ablation | 20 | I3/I8/I10 baseline, no seeds, lookahead 0/1; I8/I10 widths 5/10/40/80 |
| Objective sensitivity | 90 | E01/E11/E21, failure/progress/typhoon, ratios 10/25/50/100/200, hybrid/local |
| SA robustness | 654 | 12 Beam runs plus two methods over 321 seeds; 1500 proposals, one restart |
| Rolling | 10 | Initial Beam plus nine explicit events through 48 hours, persistent physical IDs |
| Local budget | 240 | All 120 paired states, 2000/6000 proposals, five starts per budget |

The model uses continuous completed quantities, assigned-crane handling rates,
initial and same-crane travel, hard departures, and time-independent ordered-zone
separation. Idle parking and cross-crane trajectories are outside the model.
Relaxation disables zone restrictions only; its seven witnesses are counted
separately from dispatch schedules. Fifteen nominal-rate diagnostics deliberately
test feasibility against realized rates; their failures are not returned dispatch
plans. Across families there are 1447 returned schedules and 1469 total records.

Core SA task bands are: at most 30 tasks, 500 proposals/3 restarts/500 to 1;
31–90 tasks, 800/2/1000 to .5; above 90 tasks, 250/1/1000 to .5. Orientation
limits are 5/4/3 respectively. SA uses safe monotone seeds, one local random stream,
boundary moves with probability .75, fixed geometric cooling, and finite feasible
candidate selection. Hybrid uses its Beam initialization, 500 proposals/two
restarts/1000 to .5, and a comparator-independent extra-Beam condition. Local
repair uses streams 4242–4246. Robustness uses seeds 0–29 for I1–I8, 0–20 for I9,
and 0–19 for I10–I12, with orientation limits 6 up to 90 tasks and 3 above.

Gurobi settings: Seed=0, Threads=1, MIPFocus=2, Presolve=2, Cuts=-1,
Heuristics=.05, Symmetry=2, NumericFocus=1, MIPGap=0; warm starts, branch
priorities, objective-dominance fixing and collapsed order variables enabled;
stagnation termination disabled. Core optimization limits are 5 seconds for I1,
10 for I3, 3600 for I11/I12, and 1800 for all others. Runtime includes model
construction, all candidates/restarts, selection and validation, excluding writes.
Time-limited incumbents and bounds may vary across machines; only solver-certified
optimal results are called optimal. Runtime equality is not a reproducibility claim.

Validation tolerance is 1e-5; numerical comparison and statistical tie tolerance
are absolute 1e-7. LaTeX presentation uses six significant digits, so compare
full-precision JSON before presentation rounding. Paired intervals use 10000
24-instance cluster-bootstrap replicates with the declared master-derived seeds,
sample standard deviations, and floor(p*(B-1)) order-statistic quantiles. All-row
sign tests sum the five outcomes per base. Robustness uses within-instance paired
sign tests and Friedman ranks on twelve mean triplets. No historical values are
substituted for newly generated results.
