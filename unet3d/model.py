import torch
from unet3d.encoder import EncoderBlock3d
from unet3d.decoder import DecoderBlock3d

class UNet3d(torch.nn.Module):
    def __init__(self, 
        in_channels: int, 
        out_channels: int,
        base_channels: int=64,
        depth: int=4,
        kernel_size: int=3,
        stride: int=1,
        padding: int=1,
        pool_type: str='max',
        upsample_mode: str='deconv',
        skip_resize_mode: str='crop'
    ):
        super().__init__()
        self.encoders = torch.nn.ModuleList()
        self.decoders = torch.nn.ModuleList()

        for i in range(depth):
            enc_in_channels = in_channels if i == 0 else base_channels * (2 ** (i - 1))
            enc_out_channels = base_channels * (2 ** i)
            self.encoders.append(
                EncoderBlock3d(
                    enc_in_channels, enc_out_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=padding,
                    depth=2,
                    pool_type=pool_type
                )
            )

        for i in range(depth + 1):
            dec_in_channels = base_channels * (2 ** (depth - 1)) if i == 0 else base_channels * (2 ** (depth - i + 1))
            dec_out_channels = base_channels if i == depth else base_channels * (2 ** (depth - i - 1))
            self.decoders.append(
                DecoderBlock3d(
                    dec_in_channels, dec_out_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=padding,
                    depth=2,
                    upsample_mode=upsample_mode if i < depth else 'identity',
                    skip_resize_mode=skip_resize_mode
                )
            )

        self.output_conv = torch.nn.Conv3d(
            base_channels, out_channels, kernel_size=1
        )

    def forward(self, x):
        skip_connections = []
        for encoder in self.encoders:
            skip, x = encoder(x)
            skip_connections.append(skip)

        for i, decoder in enumerate(self.decoders):
            skip_connection = skip_connections[-i] if i > 0 else None
            x = decoder(x, skip_connection)

        return self.output_conv(x)
