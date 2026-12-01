# Deferred recovery fixes

These two issues were found during review on 1 December 2026. The user requested
committing the current implementation and leaving the fixes for Codex on another
machine. Neither fix has been implemented.

Keep the plugin independently installable. Self-play remains in the calling
project, and documentation should remain English-only.

## 1. Bind resumed checkpoints to the experiment

- [ ] Persist experiment identity with every training checkpoint and validate it
  before accepting a CLI resume.

Affected code: `src/smolvla_backend/cli.py`, `checkpoint.py`, and `training.py`.
Both the SFT and GRPO commands are affected.

The CLI builds `protocol.json` from the requested initialization, processors,
dataset or task list, then restores `--resume` independently. SFT currently checks
only the total-step schedule after restoring; GRPO checks its optimizer/SDE
settings and budget boundary. Neither verifies that the resumed checkpoint
belongs to the declared experiment.

Confirmed reproduction: the SFT CLI accepted a full-data training checkpoint
while `--checkpoint` named the one-shot initialization. It exited successfully
and wrote the one-shot initialization hash into the new output's protocol.
The reproduction used CPU and an already-completed one-step checkpoint, so no
new optimizer update was needed to demonstrate the mismatch.

Acceptance checks:

- Resume the same experiment successfully for SFT and GRPO.
- Reject a different initialization, normalization, dataset/episode selection,
  or task manifest before loading training data or writing misleading outputs.
- Preserve the original GRPO reference and existing valid recovery behavior.
- Define an explicit policy for legacy checkpoints without identity metadata.
- Add CPU regression tests covering the reproduced cross-run mismatch.

## 2. Reconcile journals with the restored checkpoint

- [ ] Recover GRPO episode and metric journals at the checkpoint boundary,
  retaining evidence of excluded attempts without duplicate active records.

Affected code: `src/smolvla_backend/cli.py`, particularly the append to
`episodes.jsonl` before `trainer.update()` and the periodic checkpoint save.
Check SFT's append-only metrics during the same fix.

Example: a checkpoint contains 40 groups, but groups 40–43 are appended to the
episode journal before the process stops. Resuming that checkpoint starts again
at group index40 and appends the same IDs again. Checkpoint counters then omit
the additional simulator work, while the journal contains duplicate records.

Acceptance checks:

- Simulate interruption after collection/logging but before checkpoint save.
- Resume without duplicate active group IDs or metric steps.
- Preserve/archive uncommitted records and distinguish committed training
  episodes from total simulator attempts when reporting costs.
- Recover consistently when repeated, and handle a truncated final JSON line.
- Test the original output directory and the supported behavior for a new one.
- Add CPU regression tests; use a small L40S check only if simulator behavior
  changes.

## Handoff and existing validation

Start with [README.md](README.md), [VALIDATION.md](VALIDATION.md), and the public
interfaces in `src/smolvla_backend/`. The repository-level task tracker is
[smolvla_tasks.json](../../smolvla_tasks.json).

```bash
python -m pytest plugins/smolvla/tests -q
```

Current results: 19 CPU tests pass. Earlier L40S checks covered actual SFT/GRPO
updates, reference/optimizer/RNG recovery and 40 LIBERO episodes, with 35
successes. All 40 outcomes and episode lengths matched the existing baseline.
Those checks do not cover the two issues above. The full 2,000-episode benchmark
has not been rerun. Paths in the validation evidence refer to the original
machine; weights and generated checkpoints are not included in Git.
