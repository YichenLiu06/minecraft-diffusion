import torch
import torch.nn as nn
from src.common.mlp import MLP

class DiTBlock(nn.Module):
    def __init__(
        self,
        embed_dim,
        timestep_embedding_dim,
        num_heads=8,
    ):
        super().__init__()
        self.ada_ln_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(timestep_embedding_dim, 6*embed_dim)
        )

        nn.init.zeros_(self.ada_ln_mlp[-1].weight)
        nn.init.zeros_(self.ada_ln_mlp[-1].bias)

        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True,
        )

        self.ffn = MLP(
            embed_dim,
            4*embed_dim,
            embed_dim
        )

        self.ln1 = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.ln2 = nn.LayerNorm(embed_dim, elementwise_affine=False)


    def modulate(self, x, scale, shift):
        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
    # expects x.shape [B, N, C]
    def forward(self, x, timestep_embedding):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada_ln_mlp(timestep_embedding).chunk(6, dim=-1)

        residual = x
        x = self.ln1(x)

        
        x = self.modulate(x, scale1, shift1)
        x, _ = self.attention(x, x, x, need_weights=False)
        x = x * gate1.unsqueeze(1)

        x += residual

        residual = x
        x = self.ln2(x)

        x = self.modulate(x, scale2, shift2)
        x = self.ffn(x)
        x = x*gate2.unsqueeze(1)

        x += residual

        return x
