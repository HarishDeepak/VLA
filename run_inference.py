"""
Loads a pretrained LeRobot Diffusion Policy and runs it on a real observation
window from the PushT dataset to confirm the full observation -> action inference
path, using the same 2-frame history the policy was trained with.

The installed lerobot release dropped the normalize_inputs / unnormalize_outputs
submodules from the policy classes, but the published checkpoint still ships its
min/max/mean/std buffers as raw tensors in the safetensors file (library/checkpoint
version skew). Since the policy silently no-ops on those keys, normalization is
applied by hand here using the checkpoint's own saved stats.
"""

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

CHECKPOINT = "lerobot/diffusion_pusht"
DATASET = "lerobot/pusht"
FRAME_INDEX = 20  # picked so both frames in the 2-step history exist in the same episode

IMAGE_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGE_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def load_norm_stats():
    path = hf_hub_download(CHECKPOINT, "model.safetensors")
    with safe_open(path, framework="pt") as f:
        return {
            "state_min": f.get_tensor("normalize_inputs.buffer_observation_state.min"),
            "state_max": f.get_tensor("normalize_inputs.buffer_observation_state.max"),
            "action_min": f.get_tensor("unnormalize_outputs.buffer_action.min"),
            "action_max": f.get_tensor("unnormalize_outputs.buffer_action.max"),
        }


def normalize_state(state, stats):
    # MIN_MAX normalization to [-1, 1], matching normalization_mapping in config.json
    return 2 * (state - stats["state_min"]) / (stats["state_max"] - stats["state_min"]) - 1


def unnormalize_action(action, stats):
    return (action + 1) / 2 * (stats["action_max"] - stats["action_min"]) + stats["action_min"]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    stats = load_norm_stats()
    policy = DiffusionPolicy.from_pretrained(CHECKPOINT)
    n_obs_steps = policy.config.n_obs_steps  # 2 for this checkpoint
    policy.to(device)
    policy.eval()

    # Request the same n_obs_steps history the policy was trained on, at the
    # dataset's native fps (10), so frame stacking matches training exactly.
    fps = 10
    delta = [-(n_obs_steps - 1 - i) / fps for i in range(n_obs_steps)]  # e.g. [-0.1, 0.0]
    ds = LeRobotDataset(
        DATASET,
        video_backend="pyav",
        delta_timestamps={"observation.image": delta, "observation.state": delta},
    )
    sample = ds[FRAME_INDEX]
    print(f"task: {sample['task']}")
    print(f"observation.state history (raw): {sample['observation.state'].tolist()}")

    image = (sample["observation.image"] - IMAGE_MEAN) / IMAGE_STD
    state = normalize_state(sample["observation.state"], stats)

    # select_action() keeps its own internal n_obs_steps queue (see rollout.py) and
    # expects one frame per call, not a pre-stacked batch — so the 2-frame history
    # pulled above is fed in one frame at a time, oldest first, matching how the
    # policy is actually driven step-by-step in rollout.py.
    policy.reset()
    with torch.no_grad():
        for t in range(n_obs_steps):
            frame_batch = {
                "observation.image": image[t].unsqueeze(0).to(device),
                "observation.state": state[t].unsqueeze(0).to(device),
            }
            raw_action = policy.select_action(frame_batch)

    action = unnormalize_action(raw_action.squeeze(0).cpu(), stats)

    # ds.hf_dataset holds the un-windowed, single-frame ground truth action for this index.
    ground_truth = ds.hf_dataset[FRAME_INDEX]["action"].clone().detach()

    print(f"predicted action (pixel coords): {action.tolist()}")
    print(f"ground-truth action (dataset):   {ground_truth.tolist()}")


if __name__ == "__main__":
    main()
