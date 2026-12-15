from modulefinder import Module

import torch
import torch.nn as nn

def get_absorbing_state_beta_schedule(num_timesteps):
    schedule = torch.reciprocal(torch.tensor(num_timesteps)[None] - torch.arange(num_timesteps, dtype=torch.float32))
    return schedule

class AbsorbingState(nn.Module):
    def __init__(self, betas, num_categories):
        super().__init__()
        self.register_buffer("betas", betas)
        self.register_buffer(
            "alpha_bars",
            torch.cat([betas.new_ones(1), (1 - betas).cumprod(dim=0)]),
        )
        self.num_categories = num_categories

    def q_sample(self, x_0, t):

        keep_prob = self.alpha_bars[t].to(x_0.device)
        mask_voxels = torch.rand(x_0.shape, device=x_0.device) >= keep_prob
        x_t = x_0.masked_fill(mask_voxels, self.num_categories)

        return x_t

    def q_posterior(self, x_0, x_t, t):
        # x_0 should have shape B, 1, D, H, W
        mask_voxels = x_t == self.num_categories

        p_original_if_masked = self.alpha_bars[t-1] * self.betas[t-1] / (1 - self.alpha_bars[t])
        p_original = torch.where(mask_voxels, p_original_if_masked, 1.0)
        p_masked = torch.where(mask_voxels, 1 - p_original_if_masked, 0.0)

        posterior = torch.zeros(
            (x_0.shape[0], self.num_categories + 1, *x_0.shape[2:]),
            device=x_0.device,
            dtype=torch.float32,
        )
        posterior.scatter_(1, x_0, p_original)
        posterior[:, self.num_categories:self.num_categories + 1, ...] = p_masked
        return posterior