# VLA-training plugin: SmolVLA backend

Use this repository as an external training plugin for your future self-play
codebase. Install this directory as a Python package and call it from your own code. It
provides SmolVLA inference, demonstration SFT, online SDE-GRPO, LIBERO rollouts,
and recoverable checkpoints. SmolVLA is the first supported VLA. Your application owns task selection, curriculum,
rewards, experiment scheduling, and any future self-play algorithm.

The package does not import RLinf, Ray, Hydra, or FSDP. The parent RLinf code is
unchanged. Start with one GPU; distributed training is outside this plugin's
scope. [Implementation task list](../../smolvla_tasks.json)

## Install

From the parent repository, in the existing pinned SmolVLA environment:

```bash
python -m pip install -e ./plugins/smolvla --no-deps
python -c 'import smolvla_backend; print(smolvla_backend.__all__)'
```

For a new Python 3.11 environment, install the runtime extra instead:

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e './plugins/smolvla[runtime,test]'
```

The runtime extra pins LeRobot to
`8fff0fde7c79f23a93d845d1a50e985de01f8b8a` (v0.4.4), Transformers 4.57.1,
hf-libero 0.1.3, MuJoCo 3.3.2 and TorchCodec 0.6.0. EGL and FFmpeg system
libraries must also be available. The existing `SmolVLA-reproduce` environment
already supplies these dependencies.

From another project, install the same package by checkout path:

```bash
python -m pip install -e "$RLINF_REPO/plugins/smolvla" --no-deps
```

Set `RLINF_REPO` to this checkout. You do not need the parent repository on
`PYTHONPATH`, and you do not need to install the `rlinf` package.

## Model, data and simulator inputs

`CHECKPOINT` must name a complete LeRobot SmolVLA checkpoint directory with
`config.json`, `model.safetensors`, saved processor JSON files, and saved
normalization tensors. The supported LIBERO model has two cameras, state8,
action7, prediction horizon50, execution interval10 and ten flow steps.
The checkpoint's VLM/tokenizer path must be accessible; the Python loader also
accepts `vlm_model_path=` when moving a checkpoint between machines.

Use the existing full-data or one-shot SFT checkpoint as the RL starting point.
The supplied SFT command defaults to continuing a complete checkpoint. Pass
`--initialization vlm_only` to load the pretrained VLM with a fresh action expert,
while retaining the supplied checkpoint's architecture and normalization.

For SFT, `DATASET` is the local `lerobot/libero` dataset root at revision
`a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4`. A one-shot experiment needs both the
selected episode list and processors fitted only on that selection; this package
does not recompute one-shot normalization.

Keep checkpoints and videos on shared scratch storage rather than home. A
training checkpoint includes model and optimizer tensors and can occupy several
GB. Set `RUN_ROOT` to a writable experiment directory there.

For a fresh simulator installation, download the pinned assets and configure a
dedicated environment before importing LIBERO:

```bash
hf download lerobot/libero-assets --repo-type dataset --revision 0b3ea86be5fe169d0fd036ae63d1070ec09e90f6 --local-dir "$LIBERO_ASSETS"
export LIBERO_CONFIG_PATH="$RUN_ROOT/libero-config"
smolvla-backend prepare-libero --config-dir "$LIBERO_CONFIG_PATH" --assets "$LIBERO_ASSETS"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
```

Set `LIBERO_ASSETS` to the destination directory first. Existing configured
SmolVLA environments can reuse their current assets and `LIBERO_CONFIG_PATH`.
The preparation command preserves an existing asset installation and rejects a
different asset target. Every worker process must inherit these environment
variables.

## Plug into your framework

The following is a complete fixed-task training iteration. Replace `tasks` with
the output of your own task source later:

```python
from smolvla_backend import (
    GRPOTrainer,
    LiberoRuntime,
    LiberoTask,
    SmolVLABackend,
)

backend = SmolVLABackend.load(checkpoint, device="cuda")
trainer = GRPOTrainer(backend)
tasks = [LiberoTask("libero_object", task_id=0, policy_seed=1000)]

with LiberoRuntime() as runtime:
    groups = [runtime.collect_group(backend, task, group_size=4) for task in tasks]
    metrics = trainer.update(groups)

trainer.save(run_root / "group_000001")
```

Here `checkpoint` is a checkpoint path and `run_root` is a `pathlib.Path`.
The trainer owns the optimizer and original reference policy. The runtime owns
one simulator and closes it on context exit. Your framework owns the task list,
group budget, logging destination and checkpoint frequency. A group with all
successes or all failures supplies no centered-reward signal; a wholly uniform
batch skips its optimizer step and still counts the collected episodes.

By default, episode reward is binary LIBERO success. Your framework can set
`episode.reward` to its own finite scalar before `update`; the plugin centers
those rewards within each group. It does not implement a reward generator or a
self-play objective. Every episode in a group must refer to the same task/start.

For SFT in the same host application:

```python
from smolvla_backend import SFTTrainer, SmolVLABackend, make_sft_loader

sft_backend = SmolVLABackend.load(checkpoint, device="cuda")
loader = make_sft_loader(dataset_root, batch_size=64, num_workers=4)
trainer = SFTTrainer(sft_backend, total_steps=100000)
metrics = trainer.step(next(iter(loader)))
trainer.save(run_root / "sft_step_000001", data_loader=loader)
```

Each `step` consumes one full batch and makes one optimizer update. LeRobot's
saved policy configuration supplies the optimizer and learning-rate schedule.
Use a long-lived iterator in a training loop. Give each live trainer its own
backend; mixing SFT and GRPO on a shared backend changes the policy/reference
lifecycle and requires explicit handling in your framework. The CLI below handles dataset
exhaustion and periodic checkpoints.

For a plugin registry in your own application, register
`smolvla_backend.SmolVLABackend.load` as the factory. No registration with RLinf
is needed. [examples/use_backend.py](examples/use_backend.py) is a runnable host
application demonstrating direct inference/evaluation or one GRPO iteration.

### Observation and rollout contract

`backend.predict(observation)` returns simulator-space NumPy actions shaped
`[B,10,7]`. The observation contains:

| Field | Contract |
|---|---|
| `main_images`, `wrist_images` | `[B,H,W,3]` uint8 RGB, in the LIBERO demonstration orientation |
| `states` | `[B,8]` robot position3, axis-angle3 and gripper positions2 |
| `task_descriptions` | One instruction string per batch element |
| `robot_state` | Optional raw `eef.pos`, `eef.quat` and `gripper.qpos` tensors; supplied by the LIBERO runtime for exact LeRobot state conversion |

Pass unnormalized observations. The backend applies the saved processors once.
For raw LeRobot frames, use `smolvla_backend.libero.policy_observation` to apply
the camera orientation and canonical raw-state mapping.

`runtime.collect_group` returns a `RolloutGroup` containing episode outcomes,
task/source identifiers, a scene hash, policy seeds and CPU replay chunks.
Each `RolloutChunk` retains the sampled denoising chain, old transition densities,
executed action count and policy version. A custom environment adapter can
construct these same dataclasses, using `backend.predict_action_batch(...,
mode="train")` to obtain the replay tensors. Collect all groups before calling
`update`; trajectories from another policy version are rejected.

Task manifests have `version: 1` and a `tasks` list; see
[examples/tasks.json](examples/tasks.json). `load_tasks(path)` validates benchmark
IDs and records the full manifest SHA256 in `source_id`. Tasks retain LIBERO's
instructions and success checker. New scene generation and proposer/solver
objectives remain future work in your framework.

## Run the baselines

The commands below assume `CHECKPOINT`, `DATASET`, `RUN_ROOT`, simulator paths
and the GPU allocation have been set.

```bash
# Short SFT integration run; use --steps 100000 --batch-size 64 for the full recipe.
smolvla-backend sft --checkpoint "$CHECKPOINT" --dataset "$DATASET" --steps 10 --batch-size 2 --save-every 10 --output "$RUN_ROOT/sft"

# Fixed-task online RL. Defaults are group size4, four groups/update, LR1e-6.
smolvla-backend grpo --checkpoint "$CHECKPOINT" --groups 8 --save-every 8 --output "$RUN_ROOT/grpo"

# Evaluate every standard task from its first benchmark state (40 episodes).
smolvla-backend evaluate --checkpoint "$CHECKPOINT" --episodes-per-task 1 --workers 4 --output "$RUN_ROOT/eval40"

# Full matched protocol: 40 tasks × 50 states = 2,000 episodes.
smolvla-backend evaluate --checkpoint "$CHECKPOINT" --workers 6 --output "$RUN_ROOT/eval2000"
```

For a task manifest, add `--tasks plugins/smolvla/examples/tasks.json` to GRPO.
For a selected demonstration set, add `--episodes selected_episode_indices.json`
to SFT. The latter file must contain a plain JSON list of episode indices.

SFT saves `step_XXXXXX`. GRPO saves `group_XXXXXX`. Each new complete checkpoint
has `pretrained_model/`, `training_state.pt`, `experiment.json` and `COMPLETE`.
The original LeRobot evaluator can load the exported model. Checkpoints preserve
optimizer state, counters and RNGs; SFT includes data order when a loader is
supplied, and GRPO includes the original frozen expert reference.

Repeat the training command with the same protocol and add
`--resume "$RUN_ROOT/grpo/group_000008"` for a GRPO resume. The CLI compares the
requested protocol with the checkpoint before loading training data or creating
output. Keep the original initialization, normalization, and training schedule.
For SFT, also keep the same dataset path, episode selection, and loader worker
count. The dataset snapshot records metadata hashes and shard sizes and
modification times. Keep that dataset immutable during training. For GRPO, keep
the original task manifest and SDE settings.

Resume the latest checkpoint in its original output directory to retain journal
history. Recovery moves records written after that checkpoint into `recovery/`,
including any interrupted final line. A new output directory starts its
journals at the checkpoint position and leaves the source journals in place.
Use a new output to continue from an earlier checkpoint.

GRPO writes `summary.json` on recovery and at each checkpoint. It reports
committed training episodes and recorded simulator episodes, including complete
records archived from this output's failed attempts. A new output inherits the
checkpoint's committed episode count. The summary counts unreadable episode
records separately. Work interrupted before it reaches the episode journal has
no recorded episode count.

CLI resume requires a checkpoint saved by the CLI with experiment metadata.
To use the weights from an older checkpoint for a fresh run, pass its
`pretrained_model/` directory as `--checkpoint` and choose a new output.
Evaluation resumes automatically from completed per-episode JSON files.

In Python, use `GRPOTrainer.restore(path, device="cuda")` or
`SFTTrainer.restore(path, device="cuda", data_loader=loader)` and use the returned
trainer's `backend`. Python restore retains the original GRPO reference and
accepts older checkpoints and checkpoints from a caller-owned loop. Restore
only trusted local training checkpoints.

## Protocol and validation

Evaluation uses the original ODE sampler, ten settling actions, ten executed
actions per chunk, ten flow steps, reset seed0, and policy seed
`7 + initial_state_index`. Horizons are 220/280/300/520 for Spatial/Object/Goal/Long.
Episode records distinguish failed policies from errors: an exception stops the
run and produces no completed episode record.

GRPO uses the existing SmolVLA-reproduce SDE retrofit, with `g(t)=eta*sqrt(t)`.
It clips a joint-coordinate probability ratio separately for every denoising
transition, applies reference KL, masks padded/unexecuted coordinates, and gives
episodes equal weight. This is a transition-density surrogate, not an exact
likelihood for the final executed action. Defaults match the existing local
recipe: eta0.4, clipping0.2, KL0.01 and gradient clipping1.0. The VLM stays frozen;
the state projector stays in the prefix gradient graph.

```bash
python -m pytest plugins/smolvla/tests -q
python -m smolvla_backend.validate --checkpoint "$CHECKPOINT" --dataset "$DATASET" --training-recovery --output "$RUN_ROOT/validation"
```

The CPU suite checks numerical derivatives, masks, episode balancing, stale
replay rejection, reference preservation, task manifests and CLI recovery.
The GPU validator
uses real weights, rendered observations and demonstrations; it checks exact
preprocessing/action parity, SDE replay, real backward updates, strict export,
and the next SFT update after optimizer/data/RNG recovery. It updates disposable
copies only. [VALIDATION.md](VALIDATION.md) records measured results and limits.
