import torch
import torch.nn as nn
import torch.nn.functional as F

from src.dit3d.block import DiTBlock
from src.dit3d.patch_embed import PatchEmbed
from src.common.utils import sinusoidal_embedding
from src.common.mlp import MLP

class DiT3d(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        embed_dim=384,
        patch_size=2,
        depth=6,
        block=DiTBlock
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.timestep_embedding_dim = self.embed_dim

        self.patch_embed = PatchEmbed(input_dim, embed_dim, patch_size)
        self.blocks = nn.ModuleList([
            block(
                embed_dim=embed_dim,
                timestep_embedding_dim=embed_dim
            ) for _ in range(depth)
        ])
        self.ln = nn.LayerNorm((embed_dim, ), elementwise_affine=False)
        self.linear = nn.Linear(embed_dim, patch_size**3 * output_dim)
        self.timestep_mlp = MLP(
            self.timestep_embedding_dim,
            4*self.timestep_embedding_dim,
            self.timestep_embedding_dim,
        )

    def reshape(self, x, D, H, W):
        p = self.patch_size
        B = x.shape[0]
        C = self.output_dim
        x = x.reshape(B, D // p, H //p, W//p, p, p, p, C)
        x = x.permute(0, 7, 1, 4, 2, 5, 3, 6)
        x = x.reshape(B, C, D, H, W)
        return x


    
    def pos_embed(self, D, H, W, device):
        assert self.embed_dim % 6 == 0
        dim = self.embed_dim // 3

        x_emb = sinusoidal_embedding(torch.arange(D, device=device), dim)
        y_emb = sinusoidal_embedding(torch.arange(H, device=device), dim)
        z_emb = sinusoidal_embedding(torch.arange(W, device=device), dim)

        x_emb = x_emb[:, None, None, :].expand(D, H, W, -1)
        y_emb = y_emb[None, :, None, :].expand(D, H, W, -1)
        z_emb = z_emb[None, None, :, :].expand(D, H, W, -1)

        pos = torch.cat([x_emb, y_emb, z_emb], dim=-1)

        return pos.reshape(1, D * H * W, self.embed_dim)


    def forward(self, x, timesteps):

        _, _, D, H, W = x.shape

        timestep_embeddings = sinusoidal_embedding(timesteps, self.timestep_embedding_dim)
        timestep_embeddings = self.timestep_mlp(timestep_embeddings)

        x = self.patch_embed(x)
        x += self.pos_embed(D//self.patch_size, H//self.patch_size, W//self.patch_size, x.device)

        for i, block in enumerate(self.blocks):
            x = block(x, timestep_embeddings)

        x = self.ln(x)
        x = self.linear(x)
        x = self.reshape(x, D, H, W)

        return x