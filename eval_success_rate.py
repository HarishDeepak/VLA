"""
Runs the pretrained lerobot/diffusion_pusht policy over multiple episodes
(different seeds) and reports the success rate, instead of showing a single
cherry-picked rollout. No rendering/GIF here -- this is the quantitative
counterpart to rollout.py.

Usage: py -3 eval_success_rate.py [--episodes 10] [--steps 300]
"""

import argparse

import gym_pusht  # registers gym_pusht/PushT-v0 as a side effect of import
import gymnasium as gym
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
    pixels = torch.from_numpy(obs["pixels"]).float() / 255.0
    pixels = pixels.permute(2, 0, 1)
    image = (pixels - IMAGE_MEAN) / IMAGE_STD
    agent_pos = torch.from_numpy(obs["agent_pos"]).float()
    return image.to(device), agent_pos


def run_episode(env, policy, stats, device, seed, max_steps):
    obs, info = env.reset(seed=seed)
    policy.reset()
    total_reward = 0.0

    for step in range(max_steps):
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

        if terminated or truncated:
            return bool(info.get("is_success", False)), total_reward, step + 1

    return False, total_reward, max_steps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--steps", type=int, default=300)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    stats = load_norm_stats()
    policy = DiffusionPolicy.from_pretrained(CHECKPOINT)
    policy.to(device)
    policy.eval()

    env = gym.make(
        "gym_pusht/PushT-v0",
        obs_type="pixels_agent_pos",
        render_mode="rgb_array",
        max_episode_steps=args.steps,
    )

    results = []
    for seed in range(args.episodes):
        success, reward, n_steps = run_episode(env, policy, stats, device, seed, args.steps)
        results.append((seed, success, reward, n_steps))
        print(f"seed {seed:2d} | success={success!s:5s} | reward={reward:7.2f} | steps={n_steps}")

    env.close()

    n_success = sum(1 for _, s, _, _ in results if s)
    print(f"\nsuccess rate: {n_success}/{len(results)} ({100 * n_success / len(results):.0f}%)")


if __name__ == "__main__":
    main()
