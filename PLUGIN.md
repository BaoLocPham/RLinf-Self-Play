# Use this repository as a VLA-training plugin

Two known recovery issues are deferred in
[plugins/smolvla/TODO.md](plugins/smolvla/TODO.md). Review them before relying on
CLI resume for research runs.

Your future self-play project calls this repository as an external training
dependency. SmolVLA is the first supported backend. The self-play project owns
task generation, curriculum, proposer/solver objectives and scheduling; this
plugin supplies policy loading, rollout collection, SFT/RL updates, evaluation
and checkpoint recovery.

The installable package is [plugins/smolvla](plugins/smolvla). It can run directly
on one GPU without starting the parent repository's distributed runtime.

From this checkout, in the pinned SmolVLA environment:

```bash
python -m pip install -e ./plugins/smolvla --no-deps
```

From your self-play project, import the plugin and pass it tasks:

```python
from pathlib import Path
from smolvla_backend import (
    GRPOTrainer, LiberoRuntime, LiberoTask, SmolVLABackend,
)

checkpoint = "/path/to/a/complete/SmolVLA/checkpoint"
run_root = Path("/path/to/shared/experiment/storage")
backend = SmolVLABackend.load(checkpoint, device="cuda")
trainer = GRPOTrainer(backend)

# Your framework chooses tasks. These fixed tasks are a runnable baseline.
tasks = [LiberoTask("libero_object", task_id=0, policy_seed=1000)]
with LiberoRuntime() as runtime:
    groups = [runtime.collect_group(backend, task, group_size=4) for task in tasks]
    metrics = trainer.update(groups)

trainer.save(run_root / "group_000001")
```

Replace the two paths with your checkpoint and experiment directory. The backend
uses the checkpoint's processors and normalization. Your loop can select the
next tasks and call the same interfaces again; no self-play algorithm is
implemented here. A uniform-reward batch skips its update, and its episodes
still count against the rollout budget.

For SFT, load a separate backend and use `SFTTrainer` with `make_sft_loader`.
Additional VLA architectures can be added as further backends inside this
repository. Currently the implementation and validation cover SmolVLA only.

See the [integration guide](plugins/smolvla/README.md) for installation, inputs,
observation/replay schemas, task manifests, SFT, evaluation and resume commands.
[Validation results](plugins/smolvla/VALIDATION.md) distinguish the checks run from
experiments still needed. [smolvla_tasks.json](smolvla_tasks.json) tracks the work.
