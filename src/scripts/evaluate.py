import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse

import numpy as np

from pathlib import Path

from src.data.dataset import VoxelDataset
from src.unet3d.categorical_embedding_wrapper import CategoricalEmbeddingWrapper
from src.unet3d.forward import AbsorbingState, get_absorbing_state_beta_schedule
from collections import deque
from datetime import datetime


def train_one_epoch(epoch, model, optimizer, loader, diffusion):
    window_losses = deque(maxlen=20)

    model.train()
    device = next(model.parameters()).device
    for step, x_0 in enumerate(loader, start=1):
        x_0 = x_0.to(device)
        t = torch.randint(1, len(diffusion.betas) + 1, (x_0.shape[0],), device=device)
        t_view = t.view(-1, 1, 1, 1, 1)  # Reshape t for broadcasting
        x_t = diffusion.q_sample(x_0, t_view)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x_t, t)
        ce = F.cross_entropy(logits, x_0.squeeze(1), reduction="none")
        mask = x_t == diffusion.num_categories
        loss = (ce * mask / t_view).mean()
        loss.backward()
        optimizer.step()

        window_losses.append(loss.item())

        if step % 10 == 0:
            window_mean = sum(window_losses) / len(window_losses)
            now = datetime.now()
            print(f"{now.strftime('%H:%M:%S')}: Epoch {epoch} | Batch {step} | Window loss {window_mean:.6f}")

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_timesteps", type=int, default=100)
    parser.add_argument("--num_categories", type=int, default=259)
    return parser.parse_args()

def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CategoricalEmbeddingWrapper().to(device)
    checkpoint = torch.load(args.ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.inference_mode():
        x = torch.full(
            (args.batch_size, 1, 64, 64, 64),
            args.num_categories,
            dtype=torch.long,
            device=device,
        )

        for step in range(args.num_timesteps, 0, -1):
            t = torch.full((x.size(0),), step, dtype=torch.long, device=device)
            ids = x.squeeze(1)
            reveal = ids.eq(args.num_categories) & (
                torch.rand(ids.shape, device=device) < 1.0 / step
            )
            if not reveal.any():
                continue

            logits = model(x, t).movedim(1, -1)  # [B, D, H, W, K]
            probs = logits[reveal].float().softmax(dim=-1)
            ids[reveal] = torch.multinomial(probs, 1).squeeze(1)

    np.save("output.npy", x.squeeze(1).cpu().numpy())

if __name__ == "__main__":
    main()
