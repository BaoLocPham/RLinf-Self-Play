# Validation of the external SmolVLA training plugin

Measured on 1 December 2026 using one NVIDIA L40S, Python 3.11.14,
PyTorch 2.8.0+cu128 and LeRobot 0.4.4. Full versions, checkpoint hashes and
results are in [l40s-20261201.json](validation/l40s-20261201.json).

| Check | Result |
|---|---|
| Standalone CPU contracts | 19 passed |
| Package import | Does not load RLinf, Ray or LeRobot |
| Real observation preprocessing | Exact equality with the original LeRobot path |
| Original ODE actions with identical noise | Matched within `atol=rtol=1e-6` |
| SDE sampling versus replay | Maximum joint transition log-density drift: 0.0 |
| Gradient through state projector | Finite, nonzero gradient and real optimizer update |
| Real demonstration SFT | Finite loss and gradients; parameters updated |
| LeRobot export/reload | Exact weights after strict reload |
| SFT checkpoint recovery | Next batch, optimizer/RNG-dependent loss and updated weights reproduced exactly |
| Real LIBERO GRPO | Four groups × four episodes; two optimizer updates and two uniform-reward skips |
| GRPO checkpoint recovery | Optimizer, counters, RNGs and original expert reference restored exactly |

The GRPO test started from the existing one-shot SFT checkpoint and used
LIBERO-Object tasks 0–3 at initial-state index0. Every group restored the same
settled scene for its members and checked the initial observation. All scored
transitions reproduced their sampling density before the update. The recovered
reference remained distinct from the trained policy; it was not reset to the
latest weights.

## CLI recovery regressions

The expanded suite passed 30 tests on CPU with PyTorch 2.8.0. It covers
cross-experiment resume rejection, SFT data-order recovery, and GRPO recovery
in the original output and in a new output. Fault injection interrupts
checkpoint saves after journal appends and interrupts journal recovery after
truncation. The tests verify archived records, simulator episode counts, and
the original GRPO reference.

## LIBERO integration evaluation

The existing full-data SFT checkpoint was evaluated on all 40 standard tasks,
using the first initial state of each task:

| Suite | Successes / episodes |
|---|---:|
| Spatial | 9 / 10 |
| Object | 9 / 10 |
| Goal | 9 / 10 |
| Long | 8 / 10 |
| Total | 35 / 40 |

All 40 success outcomes **and all 40 episode lengths** matched the saved results
from the original SmolVLA-reproduce evaluator for those same task/start/seed
pairs. This check used four evaluation processes sharing one L40S.

This is a 40-episode integration check, not the full 2,000-episode benchmark.
The short SFT and GRPO runs verify training functionality; they do not establish
that RL improves success rate. The plugin has not been validated for distributed
training, other VLA architectures, or new task generation. Simulator continuation
across allocations is not promised to be bitwise identical.

## Reproduce the checks

Use the environment and simulator setup in [README.md](README.md), then run:

```bash
python -m pytest plugins/smolvla/tests -q
python -m smolvla_backend.validate --checkpoint "$CHECKPOINT" --dataset "$DATASET" --training-recovery --output "$RUN_ROOT/validation"
smolvla-backend evaluate --checkpoint "$CHECKPOINT" --episodes-per-task 1 --workers 4 --output "$RUN_ROOT/eval40"
smolvla-backend grpo --checkpoint "$ONE_SHOT_CHECKPOINT" --groups 4 --groups-per-update 1 --group-size 4 --save-every 4 --suites libero_object --output "$RUN_ROOT/grpo-check"
```

The last command follows a fixed task schedule. With the tested checkpoint and
seeds, tasks0/1 supplied uniform reward groups and tasks2/3 supplied learning
signals. A different initialization or simulator stack may produce different
outcomes; the trainer never fabricates rewards to force an update.

Restore the GRPO checkpoint in your host application with:

```python
from smolvla_backend import GRPOTrainer

trainer = GRPOTrainer.restore(checkpoint_directory, device="cuda")
backend = trainer.backend
```

All raw episode records, logs, disposable checkpoints and recovery evidence for
this run are under
`/vast/s226684402/self-evol/artifacts/smolvla/runs/rlinf-plugin-20261201`.
Generated weights are outside the source checkout and are not part of the plugin.
