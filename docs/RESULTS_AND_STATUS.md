# What was completed, what was not, and what is released (status 2026-12-04)

## Completed
| Item | Evidence in this release |
|---|---|
| Stage 1 evaluation harness (written before the course): generators, scoring, statistics, resumable runner, manifests | `ultron_eval/`, `tests/` (CPU tests) |
| Termination-aware distillation library: layer-streamed FP8 teacher scoring and score store, bucketed KL with an exact `</think>` bucket, S / D1 / D2 adapter trainer with step-exact deterministic resume, D2 stop-point selection, `close_weight` termination reweighting, held-out isolation, leakage screening, sandboxed verification | `verlx/` (library snapshot of 2026-11-09, see `verlx/PROVENANCE.md`) and its CPU tests |
| Engineering qualification on A30 GPUs: bit-identical deterministic resume, memory fit for 12k-token two-GPU training, diagnosis and fix of GPU-to-GPU copy corruption | README §8 (lab-note facts; not independently verifiable here) |
| 27B pilot and engineering training runs | Adapters: `MOHDMUBASHIR/ULTRON-Pilot-Models` |
| 27B **D2-pilot** training run: D1 loss with the `</think>` CE weight multiplied by 4/3; seed pair 0; 295 steps | Adapters: `MOHDMUBASHIR/ULTRON-27B-D2`, history in `MOHDMUBASHIR/ULTRON-27B-Intermediate-Adapters` |
| 27B **S and D1** training runs of the registered study (several seed pairs) | Trained. **Not yet released** (pending a separate custody review) |
| A small exploratory 27B comparison of S, D1 and D2-pilot (10 programming tasks, one sample each; descriptive only) | Run, but **not published here yet**: its counts derive from the registered study's outputs and are held back with them |

## Not completed (stated plainly)
**K = 2** names the registered study's confirmatory analysis of two matched seed pairs of the S and D1 arms on a sealed held-out test set.

- **No K = 2 result exists.** The registered (K = 2) confirmatory evaluation was not completed, and no number anywhere
  in this project is a K = 2 result.
- **The registered D2 arm** (teacher-ranked, test-verified stop selection, `kd/termination.py`) was **not trained at
  27B.** It is withheld in code (`kd/withhold.py`) because its release rule was never signed. D2-pilot is a different,
  exploratory intervention.
- **No multi-seed evaluation** and no held-out evaluation of any released adapter.
- **No end-to-end retraining outside the original cluster.** Restoring and loading the adapters was tested; retraining
  elsewhere was not.

## Not included in this repository, and why
| Material | Reason |
|---|---|
| Held-out and hidden test items, candidate pools, evaluation fixtures, the held-out selection procedure and its draw seed | Protected evaluation material |
| Registered-study protocol modules (decision rules, λ calibration, qualification criteria, research-window drivers, sealed-evaluation custody) and the GPU entry points that import them | Protocol material of the registered study (see `verlx/PROVENANCE.md`) |
| Records, outputs and grades of the registered study's runs; authorization and signing records; private review material | Custody and review records |
| The class presentation deck | It contains the exploratory 27B counts held back above. To be added when they are released |
| The teammates' small-model code, adapters and results | Their work, released by them if they choose |
| Credentials of any kind | Never stored in any repository |

## Reports
- `reports/CS541_Intermediate_Report_Team_ULTRON_public.pdf`: the team's intermediate report (12 November 2026), as
  submitted except that it is a **public version**. Configuration and code digests, internal commit ids, cluster job ids
  and the held-out pool's candidate count, date window and family count are removed. Its development-set numbers
  (base model, inspected development tasks) and pilot loss curves are labelled as such in the report. None is a held-out
  or K = 2 result. The report also describes, in prose:
  - the pre-registered decision thresholds and λ rule;
  - the teacher qualification criteria and results;
  - aggregate statistics of the ungraded training-set rollouts, and their seeds;
  - GPU-hour totals.

  The protocol modules and the run records themselves are not included.
- A final CS541 paper is not part of this release.
