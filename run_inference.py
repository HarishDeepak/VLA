"""
Loads a pretrained LeRobot Diffusion Policy and runs it on a real observation
from the PushT dataset to confirm the full observation -> action inference path.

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
    policy.to(device)
    policy.eval()

    ds = LeRobotDataset(DATASET, video_backend="pyav")
    sample = ds[0]
    print(f"task: {sample['task']}")
    print(f"observation.state (raw): {sample['observation.state'].tolist()}")

    image = (sample["observation.image"] - IMAGE_MEAN) / IMAGE_STD
    state = normalize_state(sample["observation.state"], stats)

    batch = {
        "observation.image": image.unsqueeze(0).to(device),
        "observation.state": state.unsqueeze(0).to(device),
    }

    with torch.no_grad():
        raw_action = policy.select_action(batch)

    action = unnormalize_action(raw_action.squeeze(0).cpu(), stats)

    print(f"predicted action (pixel coords): {action.tolist()}")
    print(f"ground-truth action (dataset):   {sample['action'].tolist()}")


if __name__ == "__main__":
    main()
