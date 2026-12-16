import torch
import torch.nn as nn

class PatchEmbed(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        patch_size=2
    ):
        super().__init__()
        self.conv = nn.Conv3d(input_dim, output_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.conv(x)
        x = x.flatten(2).movedim(1, -1)
        return x
        