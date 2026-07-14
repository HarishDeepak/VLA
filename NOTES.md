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

## The normalization bug

See the "Honest scope notes" / normalization section in `README.md` — this
was the actual time sink, not the environment setup. Two different pretrained
checkpoints (Diffusion Policy and ACT) both hit the identical missing-submodule
warning, on two different LeRobot versions (0.6.0 and 0.5.1), which is what
convinced me it's a library-wide API change rather than something fixable by
picking a different checkpoint or pinning a slightly older LeRobot release.

## What I'd do next if extending this

- Fix `run_inference.py` to feed the full 2-frame observation history instead
  of a single frame, so the single-shot prediction is directly comparable to
  the dataset ground truth (right now it's close but not apples-to-apples).
- Try a small LoRA/PEFT fine-tuning pass on a slice of the PushT dataset —
  this is what "post-training" actually means in job descriptions that mention
  it, and this setup (checkpoint + dataset + working normalization) is already
  most of what that would need.
- Rollout success rate over multiple seeds, not just one cherry-picked
  successful run — right now `rollout.gif` is one seed (0) out of a handful
  tried (0, 1, 7, 42 all ran; only 0 and 42 hit `is_success=True` within the
  step budget tried). Worth reporting an actual success rate over N seeds
  instead of showing only the best one, if this becomes anything more than a
  quick demo.
