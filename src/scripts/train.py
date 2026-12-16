import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse
from pathlib import Path

from src.data.dataset import VoxelDataset
from src.common.categorical_embedding_wrapper import CategoricalEmbeddingWrapper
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
        loss = (ce.unsqueeze(1) * mask / t_view).mean()
        loss.backward()
        optimizer.step()

        window_losses.append(loss.item())

        if step % 10 == 0:
            window_mean = sum(window_losses) / len(window_losses)
            now = datetime.now()
            print(f"{now.strftime('%H:%M:%S')}: Epoch {epoch} | Batch {step} | Window loss {window_mean:.6f}")

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--ckpt_dir", type=Path, default="")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_epochs", type=int, default=10)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--num_timesteps", type=int, default=100)
    return parser.parse_args()

def main():
    args = parse_args()

    dataset = VoxelDataset(args.data_dir)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CategoricalEmbeddingWrapper(num_categories=dataset.num_categories).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    betas = get_absorbing_state_beta_schedule(args.num_timesteps)
    diffusion = AbsorbingState(betas, num_categories=dataset.num_categories).to(device)

    for epoch in range(args.num_epochs):
        train_one_epoch(epoch, model, optimizer, loader, diffusion)
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            },
            args.ckpt_dir / f"ckpt_{epoch}.pt",
        )

    


if __name__ == "__main__":
    main()
