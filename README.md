# ULTRON: evaluation and termination-aware distillation for reasoning models


> **Release status (2026-12-04).** Public release for the WPI CS541 submission and portfolio use, approved by the course
> instructor and all four team members (as reported by the lead author). Released here: the evaluation harness, the
> termination-aware distillation library and its tests, documentation, environment pins and the team's
> intermediate report (public version). Trained 27B LoRA adapters are on Hugging Face (`docs/MODELS.md`). **The registered (K = 2) evaluation was
> not completed; no K = 2 result exists or is claimed.** (K = 2: the confirmatory analysis of two matched S / D1 seed
> pairs on a sealed held-out test set.) What was and was not completed: `docs/RESULTS_AND_STATUS.md`.
> Reproduction: `docs/REPRODUCE.md`. Credits: `CONTRIBUTORS.md`. Licence: Apache-2.0 (`LICENSE`, `NOTICE`).

| Released adapters (Hugging Face) | |
|---|---|
| D2-pilot (27B) | https://huggingface.co/MOHDMUBASHIR/ULTRON-27B-D2 |
| Pilot and engineering runs (27B) | https://huggingface.co/MOHDMUBASHIR/ULTRON-Pilot-Models |
| Intermediate adapters (27B) | https://huggingface.co/MOHDMUBASHIR/ULTRON-27B-Intermediate-Adapters |
| S and D1 of the registered study (27B) | not yet released (separate custody review pending) |

This repository holds two pieces of work on reasoning language models:

1. **Stage 1 evaluation infrastructure** (`ultron_eval/`, `tests/`, `tools/`, `configs/`, `slurm/`, `docs/stage1/`):
   a reproducible benchmark harness, written before the course project. See
   [Stage 1 evaluation infrastructure](#stage-1-evaluation-infrastructure-ultron_eval).
2. **Termination-aware knowledge distillation** (VERL-X KD, `verlx/`): a library for teaching a student model *when to
   stop reasoning*, using a larger teacher's probability of closing its reasoning block. It was developed as part of a
   WPI CS541 group project; see [Authorship and AI assistance](#authorship-and-ai-assistance) and
   `verlx/PROVENANCE.md`. `examples/termination_kd_demo/` is a simplified re-implementation of the method on a toy
   model.

**Scope of `verlx/`.** It is the distillation library and its CPU tests. The GPU entry points (the training and
teacher-scoring command-line tools, the Slurm job launchers) and the modules that encode the registered study's
protocol are not included, so the study cannot be run from this repository.

## 1. Research problem: reasoning termination

Reasoning models write a hidden chain of thought between `<think>` and `</think>` and then answer. Two failure modes
matter in practice:

- **Over-thinking**: the model keeps reasoning long after it could have answered, runs into its token budget, and a
  budget-forced closure ("stop now and answer") recovers answers the model would not have produced on its own.
- **Premature closure**: the model stops too early and answers wrongly.

The question is whether a teacher's own termination signal, its probability of emitting `</think>` at each point of
a verified reasoning trace, can be distilled into a student so that the student closes on its own at the right time.
The primary quantity is the **closure gap**: pass rate with forced closure at the budget minus pass rate when the
model must stop on its own (smaller is better), reported with the premature-closure rate and tokens per solved
problem.

## 2. Teacher-student architecture

```mermaid
flowchart LR
    subgraph Data["Problem pool (licence-screened)"]
        P[coding problems with hidden tests]
    end
    subgraph Rollout["Student rollouts (frozen inference config)"]
        S0[base student, NF4 + LoRA-ready] --> R[traces: think / close / answer]
    end
    subgraph Verify["Isolated sandbox (CPU job)"]
        V[grade answers against hidden tests<br/>leakage screen, clearances]
    end
    subgraph Teacher["Teacher scoring (one A30)"]
        T[FP8 teacher, layer-streamed<br/>one decoder layer resident] --> ST[(score store:<br/>top-64 ids + log-probs,<br/>p of think-close, tail mass)]
    end
    subgraph D2["Stop-point selection"]
        C[line-end candidates] --> RK[rank by teacher p of think-close] --> PR[probe top-3: close, answer, verify] --> TS[t* = earliest passing probe]
    end
    subgraph Train["Adapter training (2x A30, deterministic)"]
        A2[A2 = S: CE only]
        A3[A3 = D1: 0.5 CE + 0.5 KL]
        A4[A4 = D2: D1 loss on traces cut at t*]
    end
    P --> S0
    R --> V --> T
    ST --> C
    PR --> V
    ST --> A3
    ST --> A4
    V --> A2
    TS --> A4
    A2 & A3 & A4 --> E[Frozen evaluation: T0, T0-F, A2, A3, A4]
```

What the code does (module paths refer to `verlx/verlx_harness/kd/`):

- **Teacher** (`teacher.py`, `fp8.py`, `ckpt.py`, `scorestore.py`): a block-FP8 checkpoint of the teacher
  (Qwen3.8-Flash-Next-FP8, about 173 GiB) is scored on a 24 GiB A30 by running the forward pass *layer-major*: one
  decoder layer is dequantised to BF16 on the GPU, every micro-batch of a super-batch passes through it, and it is
  released before the next layer loads. The pre-layer work (embeddings, masks, positions) is captured from the
  reference `transformers` forward, so the streamed forward differs from the resident one only in weight residency;
  CPU tests check equality against a fully resident tiny model. A large n-gram embedding table stays in host RAM and
  is looked up on the CPU. Per scored position the store keeps the top-64 ids and log-probabilities, the exact
  teacher probability of `</think>`, the target log-probability and the top-k mass, in resumable, hash-checked files.
- **Student and trainer** (`trainer.py`, `losses.py`): a 4-bit (NF4, double quantisation, BF16 compute) Qwen3.8-27B
  student with a LoRA adapter. The trainer refuses any trainable parameter outside the adapter and writes only
  adapter tensors, so base weights are never modified. Three trained arms, with stable internal ids and study labels
  from `arm_names.py`:

  | Study label | Internal id | Arm |
  |---|---|---|
  | A2 | S | verified self-training control: cross-entropy (CE) only on the verified student pool, no teacher |
  | A3 | D1 | conventional teacher distillation: λ CE + (1 − λ) KL over top-64 ids, `</think>` and a tail bucket (library default λ = 0.5; the 27B research runs used λ = 0.75) |
  | — | D2-pilot | exploratory: the D1 loss with the CE weight of the `</think>` target multiplied by 4/3 (`TrainConfig.close_weight`); trained at 27B, released on Hugging Face |
  | A4 | D2 | termination-aware teacher distillation: the D1 loss on the same examples, shortened to t* |
  | T0 | T0 | base student, inference only |
  | T0-F | T0-F | base student with forced closure at the budget, inference only (same generation pass as T0) |

- **Two-GPU placement** (`p2p.py`): the student is loaded on one GPU, and the upper layers are then moved to the
  second GPU *through host memory*, with per-tensor digests checked after placement, because direct GPU-to-GPU copies
  corrupted weights on the cluster's nodes (section 8).

## 3. What termination-aware distillation is

From `losses.py` and `termination.py`:

- **Loss.** `L = lam * CE(y*) + (1 - lam) * KL_b(p_T || p_S)` with `lam = 0.5`, temperature 1, `k = 64`. The KL is
  computed over *buckets*: the teacher's top-64 tokens, plus `</think>` as its own bucket when it is not already in the
  top-64 (its teacher probability is stored exactly), plus one tail bucket with the remaining mass. This is the KL of
  a coarsening, so it never exceeds the full KL and is exact when the buckets cover the vocabulary. The separate
  `</think>` bucket matters: at most reasoning positions `</think>` is unlikely and would otherwise be merged into the
  tail, blurring the signal D2 is about. An optional binary CE term on `p(</think>)` exists as an ablation and is off
  by default.
- **Stop-point selection (D2).** Candidates are line-end positions inside the reasoning, spaced at least `min_gap`
  tokens apart and strictly before the verified stop. They are ranked by the teacher's `p(</think> | prefix)`. The
  teacher's score at a position cannot see hidden tests or answers, by the causal mask (a design property). The top
  `c = 3` are probed in position order: the frozen student closes at the candidate and answers, the sandbox grades the
  answer, and `t*` is the earliest passing probe. Failed probes are logged as premature-closure cases and never
  trained on; with no pass, the D2 example equals the D1 example.
- **Normalisation.** Losses are summed per token over the whole optimizer step, so gradient accumulation does not
  change the objective and D2's shorter examples are not up-weighted relative to D1.

`examples/termination_kd_demo/` re-implements these ideas in simplified form on a toy GRU model (full-vocabulary
KL, a stub verifier) with CPU tests.

## 4. Methodology

The research code enforces the study protocol in code rather than by convention. Mechanisms (no sealed values are
published here; the modules marked "not exported" are described for completeness):

- **Frozen evaluation.** Evaluation runs only against a write-once, read-only evaluation manifest whose digest must
  match a value published before training. Development runs are labelled as such and cannot be reported as
  confirmatory.
- **Held-out isolation** (`isolation.py`). Every entry point that lets a problem influence the student (rollout
  prompts, teacher scoring, training) requires a self-digested, read-only attestation that the training-side ids are
  disjoint from the held-out manifest (ids and content digests only) and from its contest families.
- **Leakage screening** (`termination.LeakageGuard`, `screening.py`, `leakage.py`, `clearance.py`). Prompts, reasoning,
  probe inputs and complete D2 sequences are screened against hidden tests and reference solutions by word 13-gram and
  verbatim overlap. Clearances bind problem, token-sequence hash, tokenizer and hidden-material digests, and are
  required by sequence selection, teacher scoring and training.
- **Matched arms.** S, D1 and D2 train on the same example ids in the same order; D2 differs only by the shortening.
- **Deterministic training.** `TrainConfig.deterministic` must be true; the trainer enables strict
  `torch.use_deterministic_algorithms` and requires a fixed `CUBLAS_WORKSPACE_CONFIG`. Checkpoints are fsynced, carry
  sha256 sidecars and support step-exact resume (RNG states, optimizer, scheduler, data cursor); a run identity
  (config hash + dataset manifest hash) must match to resume, and training logs are hash-chained.
- **Pre-registered decision rules** (not exported). The outcome decision rules and the lambda-calibration rule were
  fixed before any outcome is seen; each rule's digest is recorded in every report, so a changed rule is detectable.
- **Sandboxed verification** (`sandbox.py`, `backends/apptainer.py`, `verlx/sandbox/`). Generated code runs only inside
  a qualified Apptainer container (no network, no home directory, seccomp deny-list, rlimits); fake verifiers are
  refused for training labels.

## 5. Tech stack

Python 3.11+, PyTorch, Hugging Face `transformers`, PEFT (LoRA), bitsandbytes (NF4), safetensors, Apptainer,
Slurm, NVIDIA A30 GPUs. The CPU test suites use tiny randomly initialised models; nothing downloads weights.

## 6. Reproducibility

The commands run for the November export (macOS, Python 3.13, torch 2.12, transformers 5.17, peft installed); the same
counts were re-obtained for this release with Python 3.11 and torch 2.15 (`docs/RELEASE_CHECK.md`):

```bash
python -m unittest discover -s tests -t .                       # Stage 1: 137 tests, OK, 8 skipped
python -m unittest discover -s examples/termination_kd_demo     # simplified re-implementation: 11 tests, OK
cd verlx && python -m unittest discover -s tests                # KD library: 340 tests, OK, 1 skipped (Linux-only)
```

`verlx/tests/test_import_all.py` imports every exported module and tool. The GPU path (teacher scoring, adapter
training, evaluation) needs A30-class GPUs (24 GiB) and Slurm: one A30 for streamed teacher scoring, and two A30s for
12k-token adapter training with host-staged placement. Its entry points are not part of this export. Full guide: `docs/REPRODUCE.md`.

## 7. Implementation status

As of the 2026-11-09 library snapshot; the current project status is in `docs/RESULTS_AND_STATUS.md`.

| Status | Item |
|---|---|
| COMPLETED | Layer-streamed FP8 teacher forward and score store, CPU-tested against a resident reference model |
| COMPLETED | Bucketed KL loss with an exact `</think>` bucket; S / D1 / D2 adapter trainer with step-exact resume |
| COMPLETED | D2 stop-point candidates, teacher ranking, batched probing, sealed stop records |
| COMPLETED | Held-out isolation attestations, leakage screening, clearances, write-once manifests |
| COMPLETED | Engineering qualification on A30 GPUs (section 8); no outcome data |
| ONGOING | Teacher-score qualification and lambda calibration on real teacher scores; the D2 release gate (real D2 training is withheld in code, `kd/withhold.py`) |
| FUTURE | Research-scale S / D1 / D2 training and the confirmatory evaluation on the sealed test set |

## 8. Verified results and limitations

**At the time of this library snapshot (2026-11-09)** no research-scale training job had been run. Since then, 27B
S, D1 and D2-pilot adapters were trained (see `docs/RESULTS_AND_STATUS.md`); the registered K = 2 evaluation was not
completed, so this repository reports **no** held-out result for any trained arm and no confirmatory comparison between
arms. The intermediate report (`reports/`) contains development-set numbers for the base model, pilot loss curves and
exploratory calibration and rollout statistics, labelled as such. The engineering facts below come **from private lab notes;
they are not independently verifiable in this repository.** They are recorded in the private research repository
`VERLX-Harness`, branch `kd/p64-d2gate`, commit `8f91f33`, at the paths given. The determinism runs used
*placeholder* teacher scores, so they validate mechanics, memory and reproducibility, not learning.

- **Deterministic resume is bit-identical.** In the deterministic rerun of the engineering validation, a new process
  resumed from the step-32 checkpoint and reproduced steps 33 to 48 of the uninterrupted run bit-identically in CE,
  KD, loss, gradient norm and per-step adapter sha256; the step-48 checkpoints of both runs were equal in all 5,648
  state entries. (`docs/KD_H4_PLAN.md`, section 12.1)
- **Root cause of run-to-run drift.** Before determinism was enforced, two resumes from the same checkpoint diverged
  (same-state probe gradient norms 8.20998 vs 8.21399). With `torch.use_deterministic_algorithms(True)` and
  `CUBLAS_WORKSPACE_CONFIG=:4096:8`, runs and probes were bit-identical; restoration and multi-GPU transfers were
  ruled out as causes. The overhead was 1.14x per step in the diagnostic and was not visible over the full 48-step
  run. (`docs/KD_H4_PLAN.md`, sections 11.1 and 12.1)
- **Memory fit.** In a 3-step memory test, 12k-token D1 and S training on two A30s with host-staged placement
  completed with peak reserved memory of 18.80 GiB on the fuller GPU, under a 22.5 GiB ceiling
  (`docs/KD_JS1_FEASIBILITY_RUNBOOK.md`, section 14.1). In the 48-step engineering run (70 to 11,753 scored tokens per
  example), peak reserved memory was 11.65 / 18.80 GiB, host RSS peaked at 51.1 GiB, and throughput was 315 tokens/s
  overall (`docs/KD_H4_PLAN.md`, section 10). On one A30, 12k tokens was projected from measurement at about 2 GiB over
  the ceiling (`docs/KD_JS1_FEASIBILITY_RUNBOOK.md`, section 11).
- **GPU-to-GPU copy corruption.** On the cluster's two-A30 nodes, the driver reported peer access but direct
  `cuda:0 <-> cuda:1` copies corrupted data, intermittently on nodes that had passed earlier; host-staged copies were
  exact. A block-by-block diagnosis traced wrong training losses to weights corrupted at load. The fix was a load path
  with no GPU-to-GPU copy plus per-tensor digest checks; with it, two-GPU training reproduced the single-GPU 8k run
  (step-1 CE and KD bit-identical). (`docs/KD_JS1_FEASIBILITY_RUNBOOK.md`, sections 12 to 14.1)

Limitations (as of the 2026-11-09 snapshot): the teacher's scores on real data, the calibrated lambda (the later
research runs used λ = 0.75), the D2 shortening rate and every outcome metric were not yet established. The 12k two-GPU correctness rests on the 8k match plus integrity checks, because no
single-GPU 12k reference fits in memory.

## Glossary

| Term | Meaning |
|---|---|
| `</think>` | the token that closes the reasoning block; its probability is the termination signal |
| S / D1 / D2 | internal ids of the three trained arms (study labels A2 / A3 / A4) |
| T0 / T0-F | base student without training; T0-F forces closure at the token budget |
| t* | the earliest teacher-ranked stop point whose answer passes the verifier |
| C4096 | the frozen inference configuration: a reasoning budget followed by a forced closure cue and an answer budget of 4,096 tokens |
| NF4 | 4-bit NormalFloat quantisation (bitsandbytes) used for the student base weights |
| FP8 | 8-bit floating-point weights of the teacher checkpoint, dequantised per layer |
| split2h | two-GPU placement where layers move between GPUs through host memory only |
| P2P | direct peer-to-peer GPU memory copies |
| J-T1, J-S1, H4 | project names of the teacher qualification, the student memory test and the engineering validation run |
| clearance | a record that a token sequence was screened against a problem's hidden material |

## Authorship and AI assistance

The distillation code was developed by the author with AI coding assistants (Claude models) acting under the
author's direction and review; independent AI reviews were used as an additional check. VERL-X is a WPI CS541 group
project.

Team ULTRON: Mohammed Mubashir Uddin Faraz (lead: training, distillation; author of this code), Sandhia Maheshwari
(data, licensing), Janhavi Gajanan Belnekar (baselines, evaluation, statistics) and Mina Fahmy (teacher feasibility,
qualification). The teammates' small-model tracks are their own work and are not in this repository. See
`CONTRIBUTORS.md`.

## Models and licences

- Student: `Qwen/Qwen3.8-27B` (revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`, Apache-2.0); teacher:
  `Qwen/Qwen3.8-Flash-Next-FP8` (revision `236dfdf285828023ca3bcd3f37366c58a3469b13`, Qwen community licence 1.0).
  No weights are stored in this repository; `verlx/verlx_harness/kd/pins/` records file hashes and the teacher's
  configuration only.
- Trained adapters: Hugging Face, see `docs/MODELS.md`. Adapters trained with the teacher carry the teacher licence's
  notice and conditions.
- Third-party code: `verlx/verlx_harness/graders/lcb.py` ports MIT-licensed LiveCodeBench code; see
  `verlx/THIRD_PARTY_NOTICES.md`.
- This repository: Apache-2.0 (`LICENSE`, `NOTICE`). Cite with `CITATION.cff`.

## Stage 1 evaluation infrastructure (`ultron_eval`)

The Stage 1 tree as of private commit `b1d881e` (written before the course project), unchanged except that cluster
user names, host names, job ids and the Slurm account are replaced by placeholders:
a benchmark harness for reasoning models with generators for logic puzzles (knights and knaves, zebra) and Blocksworld
planning, answer extraction and scoring, bootstrap statistics and paired run comparison, a resumable runner with
checksummed append-only storage, model / dataset / suite manifests with hashes, and CPU Slurm jobs to build the suite
and verify model files. Documentation: `docs/stage1/STAGE1_PLAN.md`, `docs/stage1/B2_EVAL_PIPELINE.md`,
`docs/stage1/PROGRESS.md`. Tests: `python -m unittest discover -s tests -t .` from the repository root.
