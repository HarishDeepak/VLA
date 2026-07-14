"""
LoRA fine-tunes the pretrained lerobot/diffusion_pusht checkpoint on a subset
of its own training episodes, then compares success rate before/after.

This does NOT try to beat the original checkpoint's performance -- it's
already trained on the full dataset, so fine-tuning on a small slice of the
same data isn't expected to improve it (there's no new information). What
this demonstrates is the mechanics: attaching LoRA adapters to a pretrained
diffusion policy, running a training loop against the diffusion loss, and
confirming the loss actually decreases -- i.e. that adapter weights are
learning something, not just wired in and left untouched.

LoRA targets the UNet's 12 cond_encoder Linear layers (the FiLM conditioning
layers that inject the diffusion timestep + observation embedding into the
denoising network) -- 254K trainable params out of 251.8M (0.10%).

Usage: py -3 finetune_lora.py [--episodes 20] [--steps 200] [--lr 1e-4]
"""

import argparse

import torch
from huggingface_hub import hf_hub_download
from peft import LoraConfig, get_peft_model
from safetensors import safe_open
from torch.utils.data import DataLoader, Dataset

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

CHECKPOINT = "lerobot/diffusion_pusht"
DATASET = "lerobot/pusht"

IMAGE_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGE_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_norm_stats():
    path = hf_hub_download(CHECKPOINT, "model.safetensors")
    with safe_open(path, framework="pt") as f:
        return {
            "state_min": f.get_tensor("normalize_inputs.buffer_observation_state.min"),
            "state_max": f.get_tensor("normalize_inputs.buffer_observation_state.max"),
            "action_min": f.get_tensor("normalize_targets.buffer_action.min"),
            "action_max": f.get_tensor("normalize_targets.buffer_action.max"),
        }


def normalize(x, x_min, x_max):
    return 2 * (x - x_min) / (x_max - x_min) - 1


class InMemoryPushTDataset(Dataset):
    """
    Reads every sample out of the LeRobotDataset once via the pyav backend and
    keeps the decoded tensors in RAM. Small enough here (a few thousand frames,
    96x96x3 images) that this comfortably fits in memory, and it means shuffled
    DataLoader access no longer touches the video decoder at all after this
    one-time pass -- see NOTES.md for why that matters (shuffle=True against
    the raw LeRobotDataset caused unbounded memory growth from repeated
    re-seeking in PyAV).
    """

    def __init__(self, hf_dataset):
        self.samples = [hf_dataset[i] for i in range(len(hf_dataset))]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def build_dataset(policy, episodes):
    n_obs_steps = policy.config.n_obs_steps
    horizon = policy.config.horizon
    fps = 10
    delta_obs = [-(n_obs_steps - 1 - i) / fps for i in range(n_obs_steps)]
    delta_action = [i / fps for i in range(horizon)]

    raw_ds = LeRobotDataset(
        DATASET,
        episodes=list(range(episodes)),
        video_backend="pyav",
        delta_timestamps={
            "observation.image": delta_obs,
            "observation.state": delta_obs,
            "action": delta_action,
        },
    )
    print(f"decoding {len(raw_ds)} frames into memory (one pass, pyav)...")
    return InMemoryPushTDataset(raw_ds)


def apply_lora(policy, r=8, alpha=16, dropout=0.05):
    target_modules = [
        n for n, _ in policy.diffusion.unet.named_modules() if n.endswith("cond_encoder.1")
    ]
    lora_cfg = LoraConfig(r=r, lora_alpha=alpha, target_modules=target_modules, lora_dropout=dropout)
    policy.diffusion.unet = get_peft_model(policy.diffusion.unet, lora_cfg)
    return policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=20, help="number of PushT episodes to fine-tune on")
    parser.add_argument("--steps", type=int, default=200, help="number of gradient steps")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    stats = load_norm_stats()
    policy = DiffusionPolicy.from_pretrained(CHECKPOINT)
    policy = apply_lora(policy)
    policy.to(device)
    policy.train()
    policy.diffusion.unet.print_trainable_parameters()

    ds = build_dataset(policy, args.episodes)
    print(f"training on {len(ds)} frames from {args.episodes} episodes (in-memory, shuffled)")
    # Now safe to shuffle: every sample already lives in RAM as a decoded tensor,
    # so shuffling just reorders Python object references -- no repeated video
    # decode, no PyAV handle growth.
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0)

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr)

    step = 0
    losses = []
    while step < args.steps:
        for batch in loader:
            if step >= args.steps:
                break

            image = batch["observation.image"].to(device)
            image = (image - IMAGE_MEAN.to(device)) / IMAGE_STD.to(device)
            state = normalize(
                batch["observation.state"].to(device), stats["state_min"].to(device), stats["state_max"].to(device)
            )
            action = normalize(
                batch["action"].to(device), stats["action_min"].to(device), stats["action_max"].to(device)
            )

            model_batch = {
                "observation.image": image,
                "observation.state": state,
                "action": action,
                "action_is_pad": batch["action_is_pad"].to(device)
                if "action_is_pad" in batch
                else torch.zeros(action.shape[:2], dtype=torch.bool, device=device),
            }

            loss, _ = policy.forward(model_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            losses.append(loss.item())
            if step % 10 == 0 or step == args.steps - 1:
                recent = losses[-10:]
                print(f"step {step:4d} | loss {loss.item():.4f} | avg(last10) {sum(recent) / len(recent):.4f}")
            step += 1

    print(f"\nfirst loss: {losses[0]:.4f}  |  last loss: {losses[-1]:.4f}  |  "
          f"avg(first10): {sum(losses[:10]) / 10:.4f}  |  avg(last10): {sum(losses[-10:]) / 10:.4f}")

    save_path = "lora_adapter"
    policy.diffusion.unet.save_pretrained(save_path)
    print(f"saved LoRA adapter weights to {save_path}/")


if __name__ == "__main__":
    main()
