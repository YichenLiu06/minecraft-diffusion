import torch
import torch.nn.functional as F

from src.data.dataset import VoxelDataset
from src.unet3d.categorical_embedding_wrapper import CategoricalEmbeddingWrapper
from src.unet3d.forward import AbsorbingState, get_absorbing_state_beta_schedule


def train_one_epoch(epoch, model, optimizer, loader, diffusion):
    model.train()
    device = next(model.parameters()).device
    for x_0 in loader:
        x_0 = x_0.to(device)
        t = torch.randint(1, len(diffusion.betas) + 1, (x_0.shape[0],), device=device)
        t_view = t.view(-1, 1, 1, 1)
        x_t = diffusion.q_sample(x_0, t_view)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x_t, t)
        ce = F.cross_entropy(logits, x_0, reduction="none")
        mask = x_t == diffusion.num_categories
        loss = (ce * mask / t_view).mean()
        loss.backward()
        optimizer.step()

