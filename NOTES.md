# Notes — environment setup and what went wrong

Kept these while setting this up on a Windows laptop (RTX 4050, 6GB VRAM) in
case the same issues show up again, or on a different machine.

## GPU / CUDA

Started on CPU-only torch. Driver was 591.74 (CUDA 12.x capable). `pip install
torch --index-url .../whl/cu124` only has torch 2.6.0 available for this driver
branch — too old for LeRobot 0.6.0's `torch<2.12,>=2.7` requirement, and
`torchvision` wanted an exact-matching version. Ended up on
`torch==2.10.0+cu126` / `torchvision==0.25.0`, which satisfies LeRobot 0.5.1's
looser `torch<2.11,>=2.7` range.

`pip install lerobot` (and `gym-pusht`) will silently downgrade torch back to
a CPU build if you install them after torch — they pull in their own torch pin
as a dependency. Install order that worked: torch (CUDA) first, then
`lerobot[diffusion,dataset]`, then reinstall the CUDA torch build again to
undo whatever lerobot's resolver did. Checked `torch.cuda.is_available()`
after every install step — cheapest way to catch this before wasting time
debugging something else.

## Broken pip metadata

Ran into `error: uninstall-no-record-file` for `fsspec` and then `filelock`
during the back-and-forth torch reinstalls. Both had two `.dist-info` folders
in site-packages (an old one with no `RECORD` file, and a current valid one).
Looks like an earlier interrupted upgrade left orphaned metadata behind pip
couldn't clean up. Fix: delete the broken `.dist-info` folder (the one missing
`RECORD`), leave the other alone. `pip show <package>` afterward confirms only
the valid version is registered.

## Video decoding on Windows

`LeRobotDataset` defaults to `torchcodec` for decoding the mp4-encoded camera
frames in HuggingFace-hosted datasets. On this machine torchcodec couldn't
load its own bundled DLLs (`libtorchcodec_core4/5/6.dll` — tried three ABI
versions, all failed with `FileNotFoundError`) even with FFmpeg 8.1.1 already
on PATH via winget. This looks like a known torchcodec/Windows packaging gap,
not a config problem on this end.

Fix: pass `video_backend="pyav"` explicitly when constructing `LeRobotDataset`
— PyAV is a pure-Python FFmpeg binding and doesn't have the DLL-matching
problem. Slower per-frame than torchcodec would be, but it works, and decode
speed isn't the bottleneck for a demo this size.

## gym_pusht / pymunk

`gym_pusht` (0.1.6) calls `space.add_collision_handler(...)`, an API pymunk
removed in 7.0 in favor of `on_collision(...)`. Installed pymunk defaulted to
7.3.0 via pip, which broke `env.reset()` immediately
(`AttributeError: 'Space' object has no attribute 'add_collision_handler'`).
Pinned `pymunk<7` (landed on 6.11.1) and it worked with no other changes.

## Broken `groot` policy config blocks importing anything from `lerobot.policies`

`lerobot/policies/__init__.py` eagerly imports every policy family it ships —
ACT, Diffusion, GR00T, pi0, pi0-fast, pi0.5, SmolVLA, TDMPC, VQ-BeT — even if
the only thing you actually import is `DiffusionPolicy`. `pip install peft`
(needed for the LoRA pass) changed something in the dependency graph that
caused `lerobot/policies/groot/groot_n1.py`'s `GR00TN15Config` dataclass to
fail at import time:

```
TypeError: non-default argument 'backbone_cfg' follows default argument 'problem_type'
```

`backbone_cfg`, `action_head_cfg`, `action_horizon`, and `action_dim` are all
declared `field(init=False, ...)` with no default, while `compute_dtype`
right after them has `default="float32"`. Python's dataclass machinery still
treats `init=False` fields without a default as "no default" for ordering
purposes, so a field with a default appearing after them is invalid — a real
bug in that file, unrelated to anything in this repo. It didn't surface until
some transitive dependency version shifted (traced it to something in the
`peft`/`transformers` resolution, not `peft` itself — reverting `transformers`
back to 5.13.1 alone did not fix it).

Worked around it by adding `default=None` to those four fields directly in
the installed package
(`site-packages/lerobot/policies/groot/groot_n1.py`), which is enough to
satisfy the dataclass ordering rule without changing GR00T's actual behavior
(nothing here uses GR00T). This is a local patch to a third-party package, not
something version-controlled in this repo — if you hit the same error on a
fresh install, the fix is to add `default=None` to those same four `field(...)`
calls.

## The normalization bug

See the "Honest scope notes" / normalization section in `README.md` — this
was the actual time sink, not the environment setup. Two different pretrained
checkpoints (Diffusion Policy and ACT) both hit the identical missing-submodule
warning, on two different LeRobot versions (0.6.0 and 0.5.1), which is what
convinced me it's a library-wide API change rather than something fixable by
picking a different checkpoint or pinning a slightly older LeRobot release.

## What was added after the first pass

The first working version only had single-frame inference and one cherry-picked
successful rollout GIF. Two follow-ups closed the honesty gaps in that:

- `run_inference.py` now pulls the real 2-frame history via `delta_timestamps`
  and feeds both frames through `select_action()` in order, instead of one
  frame with no history — the predicted action moved from "close-ish" to
  within ~16px of the dataset ground truth.
- `eval_success_rate.py` reports success rate over 10 seeds (5/10, 50%)
  instead of only showing the one seed that happened to succeed. The GIF is
  still useful for illustrating what a successful episode looks like, but the
  50% figure is the actual result.

## LoRA fine-tuning — two attempts, one real bug found and fixed

First attempt: 20 episodes, 200 steps, `shuffle=False` (forced by a memory leak —
see below). Loss curve was flat/noisy: avg first-10 0.0186, avg last-10 0.0327
(worse than it started). Re-evaluated on the same 10 seeds as the baseline: no
result trusted from this attempt, since a non-decreasing loss isn't a
meaningfully fine-tuned model — moved straight to fixing the root cause instead
of reporting this run's eval number.

The bug: `shuffle=True` against a raw `LeRobotDataset` using the `pyav` video
backend caused resident memory to climb past 100GB during training and keep
climbing, with GPU utilization dropping toward 0% (CPU-bound on repeated video
re-seeking, not doing useful training work). Root cause: PyAV has no frame
cache, so every randomly-ordered sample request re-seeks into a video file
from scratch; something in that repeated pattern accumulates decoder
resources rather than releasing them. Killed the process rather than let it
keep growing.

Second attempt, the real fix: added `InMemoryPushTDataset` to
`finetune_lora.py` — decodes every needed frame into RAM once, up front
(7,425 frames for a 60-episode run, ~2GB), then lets the `DataLoader` shuffle
freely from already-decoded tensors with no further video decoding during
training. 60 episodes, 300 steps. Loss curve: avg first-10 0.0189, avg
last-10 0.0138 — a genuine, sustained downward trend, unlike attempt 1.

Re-evaluated the attempt-2 adapter on the same 10 seeds as the baseline:
5/10 (50%) — identical aggregate rate to the un-fine-tuned baseline's 5/10
(50%), but a different set of seeds succeeded (0, 1, 3, 4, 8 vs. originally
1, 2, 4, 5, 6 — three flipped fail→success, two flipped success→fail, net
zero). Expected, and reported honestly rather than reframed as a win: the
base checkpoint already saw the full 206-episode PushT training set, so
fine-tuning further on a 20-60 episode subset of data it's already, in
effect, seen isn't new information — there's limited headroom to move the
aggregate success rate regardless of whether the LoRA/training mechanics are
correct (they are — see the loss curve). The one-time upfront frame-decode
during `InMemoryPushTDataset.__init__` also turned out to be much slower in
wall-clock terms than expected (~7-8 minutes for 7,425 frames via PyAV, no
GPU involved in that phase at all) — worth budgeting for if scaling this up
further; it's a fixed one-time cost per training run, not per-step.

## What I'd still do next if extending this

- Fine-tune specifically on data resembling the baseline's failure seeds
  (2, 5, 6, 7, 9 — see README's per-seed table) rather than a broad
  in-distribution subset, to more directly test whether *targeted*
  fine-tuning can close an identified gap, as opposed to fine-tuning on
  data the model has effectively already seen.
- Evaluate over more seeds (30-50, not 10) for a tighter statistical
  estimate — 10 seeds gives a wide margin of error on a percentage, which
  matters when comparing two runs that both land on 50%.
- Try a second task/checkpoint (LeRobot has ALOHA/transfer-cube ACT checkpoints
  too) to see whether the pattern here (LoRA mechanics work, aggregate rate
  doesn't move on in-distribution fine-tuning) holds more generally or is
  specific to PushT.
