import torch
from src.unet3d.encoder import EncoderBlock3d
from src.unet3d.decoder import DecoderBlock3d
from src.common.mlp import MLP
from src.common.utils import sinusoidal_embedding

class UNet3d(torch.nn.Module):
    def __init__(self, 
        input_dim: int, 
        output_dim: int,
        base_channels: int=64,
        depth: int=4,
        kernel_size: int=3,
        stride: int=1,
        padding: int=1,
        pool_type: str='max',
        upsample_mode: str='deconv',
        skip_resize_mode: str='crop',
        batch_size: int=1,
    ):
        super().__init__()

        self.base_channels = base_channels

        self.encoders = torch.nn.ModuleList()
        self.decoders = torch.nn.ModuleList()
        self.timestep_mlp = MLP(input_dim=base_channels, hidden_dim=4*base_channels, output_dim=4*base_channels, num_layers=2)

        for i in range(depth):
            enc_input_dim = input_dim if i == 0 else base_channels * (2 ** (i - 1))
            enc_output_dim = base_channels * (2 ** i)
            self.encoders.append(
                EncoderBlock3d(
                    enc_input_dim, enc_output_dim,
                    use_timestep_embedding=True,
                    timestep_embedding_block_idx=1,
                    timestep_embedding_dim=4*base_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=padding,
                    depth=2,
                    pool_type=pool_type
                )
            )

        for i in range(depth + 1):
            dec_input_dim = base_channels * (2 ** (depth - 1)) if i == 0 else base_channels * (2 ** (depth - i + 1))
            dec_output_dim = base_channels if i == depth else base_channels * (2 ** (depth - i - 1))
            self.decoders.append(
                DecoderBlock3d(
                    dec_input_dim, dec_output_dim,
                    use_timestep_embedding=True,
                    timestep_embedding_block_idx=1,
                    timestep_embedding_dim=4*base_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=padding,
                    depth=2,
                    upsample_mode=upsample_mode if i < depth else 'identity',
                    skip_resize_mode=skip_resize_mode
                )
            )

        self.output_conv = torch.nn.Conv3d(
            base_channels, output_dim, kernel_size=1
        )

    def forward(self, x, timesteps):
        skip_connections = []
        timestep_embeddings = sinusoidal_embedding(timesteps, self.base_channels)
        timestep_embeddings = self.timestep_mlp(timestep_embeddings)
        for encoder in self.encoders:
            skip, x = encoder(x, timestep_embedding=timestep_embeddings)
            skip_connections.append(skip)

        for i, decoder in enumerate(self.decoders):
            skip_connection = skip_connections[-i] if i > 0 else None
            x = decoder(x, timestep_embedding=timestep_embeddings, skip_connection=skip_connection)

        return self.output_conv(x)
