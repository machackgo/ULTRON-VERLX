# Release check (2026-12-04)

## Tests (macOS, Python 3.11, torch 2.15.0, transformers 5.17.0, peft 0.21.0)

| Suite | Command | Result |
|---|---|---|
| Stage 1 harness | `python -m unittest discover -s tests -t .` | 137 tests, OK, 8 skipped |
| Toy re-implementation | `python -m unittest discover -s examples/termination_kd_demo` | 11 tests, OK |
| Distillation library | `cd verlx && python -m unittest discover -s tests` | 340 tests, OK, 1 skipped (Linux-only container test) |

With transformers 4.57 the three `test_kd_trainer` classes error at import (`Qwen3_5ForCausalLM` missing), so use
transformers ≥ 5.17.

## Content checks run before publication
- **Secrets:** gitleaks over the full tree; 0 findings.
- **Personal and site data:** a search for cluster user names, e-mail addresses, Slurm accounts, cluster host names,
  job ids and private-key or token patterns. The Stage 1 manifests, Slurm scripts and notes had their user paths, host
  names, job ids and Slurm account replaced by placeholders (`<user>`, `<gpu-node>`, `<job-id>`, `SBATCH_ACCOUNT`).
  What remains is synthetic test values, container mount paths and generic login-node names (`login-01`) in code
  comments. The report PDF also names the WPI Turing cluster and carries the lead author's WPI e-mail.
- **Digests:** every 64-hex string was checked against the project's private authorization records. The one match is
  the public base model's file-tree digest. The held-out-superset and frozen-configuration digests stay redacted, as in
  the reviewed export (`verlx/PROVENANCE.md`).
- **Excluded categories** (see `docs/RESULTS_AND_STATUS.md`):
  - held-out items, pools and fixtures;
  - protocol modules and the GPU entry points that import them;
  - custody records, outputs and grades;
  - private reviews;
  - teammates' work;
  - credentials.
- **Independent review:** a separate reviewer checked the exact tree before publication, with verdict
  GO-WITH-FIXES. Its blockers (cluster identifiers in Stage 1 files; a report PDF quoting withheld protocol details) and
  minor points were fixed, or the item was removed, before the push.
- **Report (added 2026-12-04, second commit):** the intermediate report's public version was rebuilt from its
  LaTeX source with the redactions listed in `docs/RESULTS_AND_STATUS.md`. Text extraction finds none of the removed
  digests, job ids or pool details, and the page count is unchanged (11).
- **History:** the first commit is a fresh single commit (no earlier history). The second commit adds the public report
  and these documentation updates. There are no tags, releases or LFS objects.
