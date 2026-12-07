import torch
from src.unet3d.conv_blocks import ConvReLU3d
from src.unet3d.utils import crop_to_match

class DecoderBlock3d(torch.nn.Module):
    def __init__(self, 
        input_dim: int, 
        output_dim: int,
        use_timestep_embedding: bool=False,
        timestep_embedding_dim: int=None,
        timestep_embedding_block_idx: int=None,
        kernel_size: int=3,
        stride: int=1,
        padding: int=1,
        depth: int=2,
        upsample_mode: str='deconv',
        skip_resize_mode: str='crop',
    ):
        super().__init__()

        self.upsample_mode=upsample_mode
        self.skip_resize_mode=skip_resize_mode
        block_channels = output_dim * 2 if upsample_mode == "deconv" else output_dim

        blocks = [
            ConvReLU3d( 
                input_dim, block_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
            )
        ]

        blocks += [
            ConvReLU3d(
                block_channels, block_channels,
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
        
        if upsample_mode == 'deconv':
            self.upsample = torch.nn.ConvTranspose3d(block_channels, output_dim, kernel_size=2, stride=2)
        elif upsample_mode == 'identity':
            self.upsample = torch.nn.Identity()
        else:
            raise ValueError(f"Invalid upsample_mode: {upsample_mode}. Must be 'deconv' or 'identity'.")

    def forward(self, x, timestep_embedding=None, skip_connection=None):

        if self.use_timestep_embedding and timestep_embedding is None:
            raise ValueError("timestep_embedding must be provided if use_timestep_embedding is True.")

        if skip_connection is not None:
            if self.skip_resize_mode == 'crop':
                skip_connection = crop_to_match(skip_connection, x, start_dim=2, end_dim=x.ndim)
            x = torch.cat([skip_connection, x], dim=1)

        for i, block in enumerate(self.blocks):
            if self.use_timestep_embedding and timestep_embedding is not None and i == self.timestep_embedding_block_idx:
                timestep_embedding = self.timestep_embedding_proj(timestep_embedding)
                while(timestep_embedding.ndim < x.ndim):
                    timestep_embedding = timestep_embedding.unsqueeze(-1)
                x = x + timestep_embedding
            x = block(x)
        x = self.upsample(x)
        return x