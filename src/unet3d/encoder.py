import torch
from src.unet3d.conv_blocks import ConvReLU3d

class EncoderBlock3d(torch.nn.Module):
    def __init__(self, 
        input_dim:int, 
        output_dim:int,
        use_timestep_embedding:bool=False,
        timestep_embedding_dim:int=None,
        timestep_embedding_block_idx:int=None,
        kernel_size:int=3,
        stride:int=1,
        padding:int=1,
        depth:int=2,
        pool_type:str='max',
    ):
        super().__init__()

        blocks = [
            ConvReLU3d(
                input_dim, output_dim,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
            )
        ]

        blocks += [
            ConvReLU3d(
                output_dim, output_dim,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
            )
            for _ in range(depth - 1)
        ]
        self.blocks = torch.nn.ModuleList(blocks)

        self.use_timestep_embedding = use_timestep_embedding
        if use_timestep_embedding:
            if timestep_embedding_dim is None or timestep_embedding_block_idx is None:
                raise ValueError("timestep_embedding_dim and timestep_embedding_block_idx must be provided if use_timestep_embedding is True.")
            self.timestep_embedding_proj = torch.nn.Linear(
                timestep_embedding_dim, 
                blocks[timestep_embedding_block_idx].input_dim,
            ) if timestep_embedding_dim is not None else None
            self.timestep_embedding_block_idx = timestep_embedding_block_idx
    

        if pool_type == 'max':
            self.pool = torch.nn.MaxPool3d(kernel_size=2, stride=2)
        elif pool_type == 'avg':
            self.pool = torch.nn.AvgPool3d(kernel_size=2, stride=2)
        else:
            raise ValueError(f"Invalid pool_type: {pool_type}. Must be 'max' or 'avg'.")

    def forward(self, x, timestep_embedding=None):

        if self.use_timestep_embedding and timestep_embedding is None:
            raise ValueError("timestep_embedding must be provided if use_timestep_embedding is True.")

        for i, block in enumerate(self.blocks):
            if self.use_timestep_embedding and timestep_embedding is not None and i == self.timestep_embedding_block_idx:
                timestep_embedding = self.timestep_embedding_proj(timestep_embedding)
                while(timestep_embedding.ndim < x.ndim):
                    timestep_embedding = timestep_embedding.unsqueeze(-1)
                x = x + timestep_embedding
            x = block(x)
        skip = x
        x = self.pool(x)
        return skip, x