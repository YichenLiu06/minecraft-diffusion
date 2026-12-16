import torch
import torch.nn as nn
from src.unet3d.model import UNet3d

class CategoricalEmbeddingWrapper(nn.Module):
    def __init__(
        self,
        num_categories,
        backbone=UNet3d,
        embedding_dim=64,    
    ):
        super().__init__()
        self.embedding = nn.Embedding(num_categories+1, embedding_dim)
        self.model = backbone(
            input_dim=embedding_dim,
            output_dim=num_categories,
        )

    def forward(self, x, *args, **kwargs):
        x = self.embedding(x).squeeze(1).movedim(-1, 1)  # Move embedding dimension to channel dimension
        return self.model(x, *args, **kwargs)
