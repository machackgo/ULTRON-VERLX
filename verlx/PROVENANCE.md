# Provenance of `verlx/`

`verlx/` is a sanitised subset of the private research repository **VERLX-Harness**, exported with `git archive`
from:

| Field | Value |
|---|---|
| Branch | `kd/p64-d2gate` |
| Commit | `8f91f3370eeb4cfaef7be5795ed4c0a18e94f07a` (2026-11-09) |
| Context | WPI CS541 (Deep Learning) group project VERL-X; repository history starts 2026-10-11 |

**Why this ref.** Of the KD lines, `kd/p64-d2gate` has the most complete distillation library (52 files under
`verlx_harness/kd/`, against 43 on the exploratory `kd/p66-stopexplore`). `kd/p58-lead`, the owner's signing branch,
was not used.

**Scope.** The export is the distillation **library and its CPU tests**. The GPU entry points (the training and
teacher-scoring command-line tools, the rollout and evaluation drivers' CLIs, the Slurm job launchers) and the
modules that implement the registered study's protocol are not included, so nothing here can run the study.

The export is a snapshot without the source history. Files are unchanged except for the edits listed under
"Modified in the export".

## Included (110 files)

- 107 files from the source:
  - `verlx_harness/`: the core harness (`schema`, `render`, `render_lenient`, `execution`, `arms`,
    `provider_failure`, `fixtures`), `graders/`, `backends/` (Apptainer sandbox backend, Hugging Face backends),
    `bench/` (benchmark adapters);
  - `verlx_harness/kd/` (27 modules): teacher, fp8, ckpt, scorestore, losses, trainer, termination, dataset,
    isolation, leakage, screening, clearance, data_manifest, p2p, signals, student_traces, pipeline, synth, sandbox,
    drivers, batched_eval, audit, repetition, scoring_code, withhold, arm_names, `__init__`, plus model metadata pins
    (`pins/*.json`, metadata only, see `THIRD_PARTY_NOTICES.md`);
  - `tests/`: 26 CPU test modules and the `kd_fixtures.py` helper. All fixtures are synthetic and built inside the
    tests;
  - `tools/`: `kd_grade.py`, `kd_pool.py`, `kd_make_seqs.py`, `kd_loss_match.py`, `kd_p2p_check.py`,
    `kd_stagea_combine.py`;
  - `slurm/kd_pins.py` and `kd_pins.json` (pinned-environment check); `sandbox/` (qualification probe, its CPU job
    script, seccomp profile, image recipe);
  - `docs/KD_ENGINEERING.md` (condensed for the export) and `third_party/LiveCodeBench-LICENSE`.
- 3 files written for the export: this file, `THIRD_PARTY_NOTICES.md`, and `tests/test_import_all.py`, which imports
  every exported module and tool.

Test command (from `verlx/`): `python -m unittest discover -s tests`. The run for this export gave 340 tests, OK,
1 skipped (a Linux-only container test).

## Excluded, and why

| Category | Paths in the source | Reason |
|---|---|---|
| Benchmark data and candidate pools | `p3conf/`, `p3cal/`, `p3inf/`, `p2/`, `p1/`, `fixtures/`, `tools/v3items/`, `tools/p2items/`, `tests/lcb_fixture/` | protected research data; items may encode hidden checks or held-out content |
| Run outputs and records | `sandbox/records/`, `gpuperf/`, `kd/jobs/`, all `docs/kd_*` dated directories, `docs/p3review/` | job outputs, measurements and review packets of the registered study |
| Protocol, signing and custody documents | authorization log, pre-registration drafts, GPU ledgers, review and readiness documents | signed or owner-only material |
| Registered-study protocol modules (`verlx_harness/kd/`) | `research*.py`, `repilot_s5.py`, `calpilot.py`, `trainpilot.py`, `calibration.py`, `calibration_sd1.py`, `probes.py`, `gb_probe.py`, `diag_schema4.py`, `diag_schema5.py`, `a4release.py`, `d2gate.py`, `sealed_eval.py`, `qualv2.py`, `qualv3.py`, `layerdiag.py`, `c4check.py`, `analysis.py`, `smoke.py` | pre-registered protocol rules (outcome decision rules, lambda calibration, diagnostics thresholds), digests of signed documents, sealed-evaluation custody; `smoke.py` depends on `analysis.py` |
| Large binary | `kd/pins/flashnext_fp8_inventory.json.gz` (430 KB) | size; only one test used it |
| GPU entry points and dependent tools | `tools/kd_train.py`, `kd_teacher*.py`, `kd_pilot*.py`, `kd_drive.py`, `kd_eval.py`, `kd_traces.py`, `kd_research*.py`, `kd_data_manifest.py`, `kd_screen_inputs.py`, `kd_cadence_bench.py`, `lcb_adapter.py`, `lcb_parity.py` and the remaining `kd_*` tools; all P1/P2/P3, SWE-Pro and sdgen tools | GPU entry points, or import excluded modules or tools, or read excluded data |
| Slurm scripts | all except `slurm/kd_pins.py` / `kd_pins.json` | job launchers for the GPU path and site-specific scripts |
| Harness modules for other experiments | `verlx_harness/p0.py`, `p1score.py`, `p3*.py`, `devcheck.py` | read excluded fixtures and items |
| Third-party verbatim copy | `tests/lcb_official/official_lcb_testing_util.py` | only needed by the excluded parity tests; the MIT licence is kept for the derived grader |
| Tests | every test that imports an excluded module or tool or reads excluded data | dropped, not replaced; no test was faked |

## Modified in the export

- **Removed test methods** (each replaced by a one-line comment): `test_kd_arm_names` (2: read the pre-registration
  draft and a superseded design document), `test_kd_stagea_combine` (1, plus its fixture helper: needs an excluded
  test module), `test_kd_student_traces` (4: frozen inference configuration, excluded tools), `test_kd_teacher` (1: the
  excluded inventory), `test_kd_pins` (1: reads the excluded job preflight script).
- **Redacted constants**, replaced by `"REDACTED-IN-PORTFOLIO-EXPORT"`: `kd/isolation.py`
  `PROVISIONAL_SUPERSET_SHA256` (held-out candidate superset; its 8-character abbreviation in comments and messages is
  replaced by `<redacted>` and the candidate count is removed); `bench/gpu_wiring.py` `FROZEN_SHA` and `MODEL_CFG_SHA`
  (frozen inference and model configuration). Code that checks these digests therefore refuses every input, which is
  the intended fail-closed behaviour.
- **`kd/trainer.py`**: `DIAG_SCHEMAS = (3,)` because the experimental diagnostics schema 5 is not exported; the two
  schema-5 branches fail closed. Comments citing internal approval-log commits and the measured values of a GPU pilot
  were rewritten without them.
- **Neutral wording**: internal agent and reviewer names in module docstrings and comments are replaced by neutral
  wording ("independent review"); the model names in `arms.py` and `provider_failure.py` are comparator models of a
  separate benchmark experiment and are kept. Cluster job ids and node names in comments are replaced by
  `<job-id>`, `<gpu-node>`, `<cpu-node>`; one test uses a synthetic numeric job id, and test host names use
  `example.org`.
- **`sandbox/qualify_cpu.sbatch`**: account, partition and node exclusions are no longer hard-coded (set
  `SBATCH_ACCOUNT` / `SBATCH_PARTITION`, pass `--exclude` on the command line), the log path is relative and the
  scratch root comes from `KD_SCRATCH`. `slurm/kd_pins.json`: job ids removed from its note.
- **`graders/lcb.py`**: the comment about the verbatim parity copy now points to the licence instead.
- **`docs/KD_ENGINEERING.md`**: condensed to the exported modules, with review history summarised and a status
  section matching the export.

## Known references to non-exported material

Docstrings and comments still cite source documents (`docs/...`), review ids and project phase names that are not
part of the export. A few code paths read material that is not exported and fail closed without it, for example the
frozen inference configuration read by `bench/gpu_wiring.py` and `kd/drivers.py`, and `kd/scoring_code.py`, which
lists `tools/kd_teacher.py` among the hashed scoring files. The exported tests do not exercise these paths.

## Changes for the public release (2026-12-04)

- **Added:** `third_party/Qwen-community-1.0-LICENSE.txt`. It is the teacher's licence text and accompanies the
  teacher metadata in `kd/pins/`. `verlx/` now has 111 files.
- **Updated:** the licence paragraph of `THIRD_PARTY_NOTICES.md`. The licence review is complete.
- **Unchanged:** all other files in `verlx/`.
