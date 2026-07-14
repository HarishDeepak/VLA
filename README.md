# LeRobot Diffusion Policy — PushT

Inference, closed-loop evaluation, and LoRA fine-tuning for a pretrained visuomotor
diffusion policy on the PushT manipulation task.

The policy observes a camera image and end-effector position and outputs the next
end-effector target — the same observation/action interface used by real vision-based
manipulation policies, on a 2D benchmark task instead of a 6/7-DoF arm.

## Results

![rollout](rollout.gif)

**Baseline (pretrained checkpoint, no fine-tuning):** 5/10 success rate across ten
fixed seeds, 300-step budget each (`eval_success_rate.py`).

| seed | success | reward | steps |
|------|---------|--------|-------|
| 0 | ✗ | 120.66 | 300 |
| 1 | ✓ | 57.28  | 263 |
| 2 | ✓ | 62.84  | 137 |
| 3 | ✗ | 201.80 | 300 |
| 4 | ✓ | 92.75  | 137 |
| 5 | ✓ | 104.46 | 265 |
| 6 | ✓ | 172.33 | 241 |
| 7 | ✗ | 147.70 | 300 |
| 8 | ✗ | 112.99 | 300 |
| 9 | ✗ | 180.81 | 300 |

**LoRA fine-tuned:** 5/10 on the same ten seeds — an unchanged aggregate rate, with
three seeds flipping fail→success and two flipping success→fail. Analysis below.

## LoRA fine-tuning

LoRA adapters (rank 8, targeting the 12 `cond_encoder` FiLM layers in the diffusion
U-Net — 254,336 of 251,766,274 parameters, 0.10%) were trained on a subset of PushT
episodes and evaluated against the same ten seeds as the baseline.

| | Run 1 | Run 2 |
|---|---|---|
| Episodes / frames | 20 / 2,598 | 60 / 7,425 |
| Steps | 200 | 300 |
| DataLoader | sequential | shuffled, in-memory dataset |
| Loss, first 10 steps (avg) | 0.0186 | 0.0189 |
| Loss, last 10 steps (avg) | 0.0327 | 0.0138 |

Run 1 used a sequential (non-shuffled) DataLoader as a workaround for a memory leak
triggered by shuffled access against the video-backed dataset (root cause and fix
below). Sequential batch order produced a flat, non-decreasing loss curve. Run 2
fixes the underlying issue directly — pre-decoding frames into memory so shuffling
no longer touches the video decoder — and shows a consistent loss decrease.

| seed | success | reward | steps | vs. baseline |
|------|---------|--------|-------|--------------|
| 0 | ✓ | 80.29  | 274 | flipped |
| 1 | ✓ | 153.50 | 298 | — |
| 2 | ✗ | 203.47 | 300 | — |
| 3 | ✓ | 24.04  | 84  | flipped |
| 4 | ✓ | 144.62 | 256 | — |
| 5 | ✗ | 149.38 | 300 | flipped |
| 6 | ✗ | 207.16 | 300 | flipped |
| 7 | ✗ | 206.33 | 300 | — |
| 8 | ✓ | 108.35 | 256 | flipped |
| 9 | ✗ | 0.00   | 300 | — |

The base checkpoint was already trained on the full 206-episode PushT dataset, so
fine-tuning on a 20–60 episode subset of that same distribution has limited room to
move the aggregate success rate — this is expected given the data, not a failure of
the LoRA setup. What the two runs demonstrate concretely: LoRA adapters attach to
exactly the intended 0.10% of parameters, train correctly (loss decreases once the
data pipeline is fixed), and save/reload correctly via `peft`'s `merge_and_unload()`.
Targeting fine-tuning data at the baseline's specific failure seeds (2, 5, 7, 9) is
the natural next step to test for an actual improvement rather than a redistribution
of successes — not attempted here; see `NOTES.md`.

## Contents

- `run_inference.py` — loads the checkpoint, pulls one real 2-frame observation
  window from the PushT dataset, and compares the predicted action against the
  ground-truth action for that frame.
- `rollout.py` — closed-loop rollout inside `gym_pusht`, saving rendered frames to a GIF.
- `eval_success_rate.py` — success rate over N seeded episodes, no rendering.
- `finetune_lora.py` — LoRA fine-tuning on the diffusion U-Net's `cond_encoder`
  layers, with an in-memory dataset to avoid the video-decoder memory leak (see below).
- `eval_lora.py` — loads the base checkpoint, merges the trained LoRA adapter, and
  runs the same seeded evaluation as `eval_success_rate.py`.
- `lora_adapter/` — trained adapter weights (~1MB) from the fine-tuning run above.
- `rollout.gif` — a successful rollout, for illustration.

## Setup

```bash
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Match the CUDA build to your driver (`nvidia-smi`). CPU-only also works, at lower
throughput per diffusion step.

## Usage

```bash
python run_inference.py
python rollout.py --steps 300 --seed 0 --out rollout.gif
python eval_success_rate.py --episodes 10 --steps 300
python finetune_lora.py --episodes 60 --steps 300 --batch-size 16 --lr 1e-4
python eval_lora.py --episodes 10 --steps 300
```

## Engineering notes

**Checkpoint/library normalization mismatch.** The published checkpoint
(`lerobot/diffusion_pusht`) stores normalization statistics (min/max for state and
action, mean/std for images) in `normalize_inputs`/`unnormalize_outputs` submodules
that the currently installed LeRobot release no longer defines — a breaking change
between the checkpoint's era and the current library version. Loading the checkpoint
emits a warning (`Unexpected key(s) when loading model: ...`) and silently drops
those statistics rather than raising an error; the model still runs and returns a
plausible-looking output that is numerically wrong by orders of magnitude. This
reproduces on both the Diffusion Policy and ACT checkpoints and across two LeRobot
versions (0.5.1, 0.6.0), pointing to a library-wide API change rather than a
checkpoint-specific issue. Fix: read the checkpoint's `model.safetensors` directly
via `safetensors.safe_open` and apply the normalization by hand, matching the
`normalization_mapping` declared in the checkpoint's `config.json`.

**Video-decoder memory leak under shuffled access.** Training with `shuffle=True`
against a `LeRobotDataset` using the `pyav` video backend (required — see below)
caused process memory to grow past 100GB. Shuffled access means every sample request
re-seeks into a different video file; PyAV's decoder resources accumulate under that
pattern rather than being released. Sequential access avoids the leak but degrades
training (see the loss-curve comparison above). Fix: decode all required frames into
memory once, up front, and shuffle from the in-memory tensors — no further video
decoding occurs during training (`InMemoryPushTDataset` in `finetune_lora.py`).

**Video backend.** `torchcodec`, LeRobot's default video decoder, failed to load its
bundled decoding libraries on this Windows setup (`OSError` across three ABI
versions) despite a working system FFmpeg install — a known packaging gap on
Windows. `video_backend="pyav"` is used throughout as a working alternative, at
lower per-frame decode speed.

## Scope

This is a vision-and-proprioception-conditioned control policy (image + end-effector
position → action), not a vision-language-action (VLA) model — no language
conditioning, no foundation-model backbone. The LoRA/PEFT fine-tuning workflow
demonstrated here is the same class of technique used to post-train larger VLAs
(π0, OpenVLA), applied at a scale that runs on a single 6GB GPU.
