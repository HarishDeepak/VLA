# LeRobot Policy Inference & Rollout — PushT

Loads a pretrained robot manipulation policy (LeRobot's Diffusion Policy, trained on the
PushT task) and runs it two ways: single-step inference against a real dataset observation,
and a full closed-loop rollout inside the `gym_pusht` simulator.

The task: push a T-shaped block to a target pose using a single-point end effector.
The policy takes a camera image + end-effector position and outputs the next
end-effector target position — the same input/output shape as a real vision-based
manipulation policy, just on a 2D simulated task instead of a 6/7-DoF arm.

## Result

![rollout](rollout.gif)

Closed-loop rollout, seed 0, 210 steps: the policy reaches `is_success=True` (the
T-block ends inside the target region within the environment's IoU threshold).

## Why this exists

I wanted hands-on experience with the LeRobot stack — loading a pretrained policy
checkpoint, running real inference, and closing the loop in simulation — as prep
for robotics/ML internship interviews. This is deliberately small in scope: one
pretrained checkpoint, one task, no training run. It answers "have you actually
loaded and run a policy model, end to end" honestly.

## What's in here

- `run_inference.py` — loads the checkpoint, pulls one real observation from the
  PushT dataset, runs a single forward pass, and compares the predicted action
  against the dataset's ground-truth action.
- `rollout.py` — same policy, run in closed loop inside `gym_pusht` for up to
  `--steps` environment steps, saving every rendered frame to a GIF.
- `rollout.gif` — the recorded successful rollout shown above.

## Setup

```bash
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

CUDA build/version has to match your driver — check with `nvidia-smi` first.
CPU-only works too, just slower per diffusion step.

## Running it

```bash
python run_inference.py
python rollout.py --steps 300 --seed 0 --out rollout.gif
```

## The normalization bug (and why the code looks the way it does)

The published checkpoint (`lerobot/diffusion_pusht`) was trained against an older
LeRobot policy API that stored per-checkpoint normalization stats (min/max for
state and action, mean/std for images) as buffers inside the policy module itself
— `normalize_inputs`, `unnormalize_outputs`. The currently installed LeRobot
release removed those submodules from the model classes as part of a refactor
between the checkpoint's era and 0.5.x/0.6.0. Loading the checkpoint on any of
today's builds throws a silent warning —
`Unexpected key(s) when loading model: [...buffer_observation_state.max, ...]`
— and those keys just get dropped. If you don't catch that warning, the policy
runs, produces an output, and that output is wrong: unnormalized, off by orders
of magnitude, and easy to miss because nothing raises an exception.

I hit this with both the Diffusion Policy checkpoint and an ACT checkpoint
(`lerobot/act_aloha_sim_transfer_cube_human`) — same warning, same missing
submodule — so it's a library-wide issue, not specific to one checkpoint.
Downgrading LeRobot didn't fix it either (tried 0.6.0 and 0.5.1).

The fix used here: pull the checkpoint's raw `model.safetensors` file directly
with `safetensors.safe_open`, read out the saved min/max/mean/std tensors, and
apply MIN_MAX normalization to the state/action and mean/std normalization to
the image by hand, matching the `normalization_mapping` in the checkpoint's
`config.json`. This is annoying but reliable — the stats are still correct,
they're just not being applied automatically anymore.

## Honest scope notes

- Diffusion Policy expects a short observation history (`n_obs_steps=2` for this
  checkpoint); `select_action()` manages its own internal queue, so a single-frame
  call per step is enough for this to work correctly in the closed loop — I
  initially got this wrong for the single-shot `run_inference.py` comparison,
  which is why that script's predicted action is close to but not identical to
  the dataset ground truth (single frame vs. the 2-frame history the model was
  trained on).
- This is a 2D pick-and-push task in simulation, not a 6-DoF arm and not a
  vision-language-action (VLA) model — no language conditioning, no LLM backbone.
  It's a policy in the LeRobot sense (image + proprioception in, action out).
  Framed accurately: this demonstrates loading and running a pretrained robot
  *policy* model with LoRA/PEFT-adjacent tooling familiarity, not VLA fine-tuning.
- No training happened here — this is inference/rollout only, on a checkpoint
  someone else trained. See `NOTES.md` for what a fine-tuning pass would add
  and why it wasn't in scope this time.
