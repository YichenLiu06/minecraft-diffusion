import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def crop_to_match(x1, x2, start_dim=None, end_dim=None):

    if start_dim is None:
        start_dim = 0
    if end_dim is None:
        end_dim = x1.ndim

    if x1.ndim != x2.ndim:
        raise ValueError(
            f"Tensor ranks must match, got {x1.ndim} and {x2.ndim}"
        )

    if not 0 <= start_dim <= end_dim <= x1.ndim:
        raise ValueError("Invalid dimension range")

    index = [slice(None)] * x1.ndim

    for dim in range(start_dim, end_dim):
        source_size = x1.shape[dim]
        target_size = x2.shape[dim]

        if source_size < target_size:
            raise ValueError(
                f"Cannot crop dimension {dim} from {source_size} "
                f"to larger size {target_size}"
            )

        crop_start = (source_size - target_size) // 2
        index[dim] = slice(crop_start, crop_start + target_size)

    return x1[tuple(index)]

def sinusoidal_embedding(positions, embedding_dim, max_period=10000):
    half_dim = embedding_dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(
            half_dim,
            device=positions.device,
            dtype=torch.float32,
        )
        / half_dim
    )

    args = positions[:, None].float() * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)

    if embedding_dim % 2:
        emb = F.pad(emb, (0, 1))

    return emb