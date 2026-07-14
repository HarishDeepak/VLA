"""
Runs the pretrained lerobot/diffusion_pusht policy in closed loop inside the
gym_pusht simulator and saves the rollout as a GIF.

Manual normalization is needed for the same reason as run_inference.py: the
installed lerobot release doesn't wire up the checkpoint's saved normalization
buffers, so stats are pulled straight from the safetensors file and applied by hand.

Usage: py -3 rollout.py [--steps 200] [--seed 42] [--out rollout.gif]
"""

import argparse

import gym_pusht  # registers gym_pusht/PushT-v0 as a side effect of import
import gymnasium as gym
import imageio
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

CHECKPOINT = "lerobot/diffusion_pusht"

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
    return 2 * (state - stats["state_min"]) / (stats["state_max"] - stats["state_min"]) - 1


def unnormalize_action(action, stats):
    return (action + 1) / 2 * (stats["action_max"] - stats["action_min"]) + stats["action_min"]


def obs_to_batch(obs, device):
    pixels = torch.from_numpy(obs["pixels"]).float() / 255.0  # HWC uint8 -> CHW float
    pixels = pixels.permute(2, 0, 1)
    image = (pixels - IMAGE_MEAN) / IMAGE_STD
    agent_pos = torch.from_numpy(obs["agent_pos"]).float()
    return image.to(device), agent_pos


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="rollout.gif")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    stats = load_norm_stats()
    policy = DiffusionPolicy.from_pretrained(CHECKPOINT)
    policy.to(device)
    policy.eval()
    policy.reset()

    env = gym.make(
        "gym_pusht/PushT-v0",
        obs_type="pixels_agent_pos",
        render_mode="rgb_array",
        max_episode_steps=args.steps,
    )
    obs, info = env.reset(seed=args.seed)

    frames = [env.render()]
    success = False
    total_reward = 0.0

    for step in range(args.steps):
        image, agent_pos = obs_to_batch(obs, device)
        state = normalize_state(agent_pos, stats)

        batch = {
            "observation.image": image.unsqueeze(0),
            "observation.state": state.unsqueeze(0).to(device),
        }

        with torch.no_grad():
            raw_action = policy.select_action(batch)
        action = unnormalize_action(raw_action.squeeze(0).cpu(), stats).numpy()

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        frames.append(env.render())

        if terminated or truncated:
            success = bool(info.get("is_success", False))
            print(f"episode ended at step {step + 1} | success={success} | reward={total_reward:.3f}")
            break
    else:
        print(f"episode ran full {args.steps} steps without terminating | reward={total_reward:.3f}")

    env.close()

    imageio.mimsave(args.out, frames, fps=10)
    print(f"saved {len(frames)} frames to {args.out}")


if __name__ == "__main__":
    main()
