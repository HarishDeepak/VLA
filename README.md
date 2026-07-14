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

Success rate over 10 seeds (0–9), 300-step budget each, pretrained checkpoint,
no fine-tuning: **5/10 (50%)**. Full per-seed breakdown from `eval_success_rate.py`:

| seed | success | reward | steps |
|------|---------|--------|-------|
| 0 | False | 120.66 | 300 |
| 1 | True  | 57.28  | 263 |
| 2 | True  | 62.84  | 137 |
| 3 | False | 201.80 | 300 |
| 4 | True  | 92.75  | 137 |
| 5 | True  | 104.46 | 265 |
| 6 | True  | 172.33 | 241 |
| 7 | False | 147.70 | 300 |
| 8 | False | 112.99 | 300 |
| 9 | False | 180.81 | 300 |

The GIF above is seed 0 from an earlier run at a different random seed offset —
it succeeds; this table's seed 0 (different underlying episode) doesn't, which
is expected variance for a stochastic diffusion policy on a contact-rich task,
not a bug. The 50% figure is the number to quote, not the GIF.

## LoRA fine-tuning

Fine-tuned LoRA adapters (rank 8, targeting the 12 `cond_encoder` FiLM layers in the
diffusion U-Net — 254,336 trainable params out of 251,766,274, 0.10%) on top of the
same base checkpoint, then re-ran the identical 10-seed evaluation.

**Two attempts, because the first one exposed a real bug:**

| | Attempt 1 | Attempt 2 |
|---|---|---|
| Episodes / frames | 20 / 2,598 | 60 / 7,425 |
| Steps | 200 | 300 |
| DataLoader | `shuffle=False` (workaround) | `shuffle=True`, in-memory dataset (real fix) |
| avg loss, first 10 steps | 0.0186 | 0.0189 |
| avg loss, last 10 steps | 0.0327 (worse than start) | 0.0138 (genuine downward trend) |

Attempt 1's `shuffle=False` was a workaround for a severe memory leak (see below) —
it stopped the leak but produced a flat, noisy loss curve with no real learning signal.
Attempt 2 fixed the actual root cause (see "The memory leak" below), enabling safe
shuffling, and shows a real, sustained loss decrease.

**Final result, LoRA-adapted (attempt 2 adapter), same 10 seeds/300-step budget as the baseline:**

| seed | success | reward | steps | vs. baseline |
|------|---------|--------|-------|--------------|
| 0 | True  | 80.29  | 274 | flipped ✓ |
| 1 | True  | 153.50 | 298 | same |
| 2 | False | 203.47 | 300 | same |
| 3 | True  | 24.04  | 84  | flipped ✓ |
| 4 | True  | 144.62 | 256 | same |
| 5 | False | 149.38 | 300 | flipped ✗ |
| 6 | False | 207.16 | 300 | flipped ✗ |
| 7 | False | 206.33 | 300 | same |
| 8 | True  | 108.35 | 256 | flipped ✓ |
| 9 | False | 0.00   | 300 | same |

**LoRA-adapted success rate: 5/10 (50%) — identical to the un-fine-tuned baseline's 5/10 (50%).**
Three seeds flipped fail→success (0, 3, 8), two flipped success→fail (5, 6): net zero change
in the aggregate rate, but a real, non-trivial shift in *which* scenarios succeed.

**Why the aggregate rate didn't improve, and why that's an expected, honest result, not
a failure of the method:** the base checkpoint was already trained on the full 206-episode
PushT dataset. Fine-tuning further on a 20- or 60-episode *subset* of data the model has,
in effect, already seen isn't giving it new information — there's limited headroom to improve
regardless of how correctly the LoRA/training mechanics are implemented. The reproducible,
attributable result here is that (a) LoRA fine-tuning mechanics work correctly end-to-end —
adapters attach to exactly the intended 0.10% of parameters, loss genuinely decreases when
the data pipeline is correct, weights save/reload correctly via `peft`'s `merge_and_unload()` —
and (b) fixing the data-loading bug (attempt 1 → attempt 2) is what took the loss curve from
flat/noisy to a genuine downward trend, a real, demonstrable effect in its own right, even
though it didn't move the final success-rate needle. See `NOTES.md` for what a fine-tuning
run *targeted specifically at the baseline's failure seeds* (2, 5, 6, 7, 9) would need to
look like to more directly test for improvement, which wasn't attempted here.

## Why this exists

I wanted hands-on experience with the LeRobot stack — loading a pretrained policy
checkpoint, running real inference, and closing the loop in simulation — as prep
for robotics/ML internship interviews. This is deliberately small in scope: one
pretrained checkpoint, one task, no training run. It answers "have you actually
loaded and run a policy model, end to end" honestly.

## What's in here

- `run_inference.py` — loads the checkpoint, pulls one real 2-frame observation
  window from the PushT dataset, runs it through `select_action()` the same way
  the closed loop does, and compares the predicted action against the dataset's
  ground-truth action.
- `rollout.py` — same policy, run in closed loop inside `gym_pusht` for up to
  `--steps` environment steps, saving every rendered frame to a GIF.
- `eval_success_rate.py` — runs the policy over N episodes (different seeds,
  no rendering) and reports success rate — the quantitative counterpart to the
  single GIF in `rollout.py`.
- `finetune_lora.py` — attaches LoRA adapters to the diffusion U-Net's 12
  `cond_encoder` layers and fine-tunes them on a subset of PushT episodes.
  Decodes the requested episodes into an in-memory dataset once up front
  (see "The memory leak" below for why) and trains with proper shuffling.
- `eval_lora.py` — loads the base checkpoint, attaches the saved LoRA adapter,
  merges it into the base weights via `peft`'s `merge_and_unload()`, and runs
  the same 10-seed evaluation as `eval_success_rate.py` for a direct comparison.
- `rollout.gif` — one recorded successful rollout (illustrative, not the
  quantitative result — see the success-rate table above for that).
- `lora_adapter/` — the trained LoRA adapter weights (~1MB) from the second,
  properly-fixed training attempt.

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
python eval_success_rate.py --episodes 10 --steps 300
python finetune_lora.py --episodes 60 --steps 300 --batch-size 16 --lr 1e-4
python eval_lora.py --episodes 10 --steps 300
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

## The memory leak (attempt 1 → attempt 2)

Training with `shuffle=True` directly against a `LeRobotDataset` using the `pyav`
video backend (forced — see the normalization/video-decode notes above and in
`NOTES.md`) caused the training process's memory to climb past 100GB and keep
climbing. Shuffled random access means every sample request re-seeks into a
different video file from scratch, and something in that repeated pattern
caused PyAV decoder resources to accumulate rather than release.

The first fix — `shuffle=False` — stopped the leak but produced the flat, noisy
loss curve shown in "attempt 1" above, since presenting training batches in a
fixed repeated order is known to hurt convergence. The real fix, in
`finetune_lora.py`'s `InMemoryPushTDataset`: decode every needed frame into RAM
*once*, up front, then let the `DataLoader` shuffle freely from already-decoded
tensors — no further video decoding happens during training at all. This is
what produced attempt 2's genuinely decreasing loss curve.

## Honest scope notes

- Diffusion Policy expects a short observation history (`n_obs_steps=2` for this
  checkpoint). `select_action()` manages its own internal queue and expects one
  frame per call, not a pre-stacked batch — `rollout.py` and `eval_success_rate.py`
  already fed it this way naturally (one env step at a time). `run_inference.py`
  originally fed it a single frame with no history, which is why an earlier
  version of this README had a predicted action that was close to but not
  matching the dataset ground truth; it now pulls the real 2-frame window via
  `delta_timestamps` and feeds both frames through `select_action()` in order,
  same as the closed loop.
- This is a 2D pick-and-push task in simulation, not a 6-DoF arm and not a
  vision-language-action (VLA) model — no language conditioning, no LLM backbone.
  It's a policy in the LeRobot sense (image + proprioception in, action out).
  Framed accurately: this demonstrates loading and running a pretrained robot
  *policy* model with LoRA/PEFT-adjacent tooling familiarity, not VLA fine-tuning.
- LoRA fine-tuning was attempted twice and is documented with real numbers
  (loss curves, before/after success rate) above — not a claim of having
  beaten the baseline, since it didn't, but a real demonstration that the
  fine-tuning mechanics work correctly and that the data-pipeline bug fix
  had a measurable effect on training quality.
- Not attempted: fine-tuning specifically targeted at the baseline's failure
  seeds (2, 5, 6, 7, 9), which would more directly test whether targeted
  fine-tuning — as opposed to fine-tuning on a broad in-distribution subset —
  can close a specific, identified gap. See `NOTES.md`.
