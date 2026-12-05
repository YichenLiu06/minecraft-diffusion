import torch
from unet3d.conv_blocks import ConvReLU3d
from unet3d.utils import crop_to_match

class DecoderBlock3d(torch.nn.Module):
    def __init__(self, 
        in_channels: int, 
        out_channels: int,
        kernel_size: int=3,
        stride: int=1,
        padding: int=1,
        depth: int=2,
        upsample_mode: str='deconv',
        skip_resize_mode: str='crop'
    ):
        super().__init__()

        self.upsample_mode=upsample_mode
        self.skip_resize_mode=skip_resize_mode

        block_channels = out_channels * 2 if upsample_mode == "deconv" else out_channels

        blocks = [
            ConvReLU3d( 
                in_channels, block_channels,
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
        
        if upsample_mode == 'deconv':
            self.upsample = torch.nn.ConvTranspose3d(block_channels, out_channels, kernel_size=2, stride=2)
        elif upsample_mode == 'identity':
            self.upsample = torch.nn.Identity()
        else:
            raise ValueError(f"Invalid upsample_mode: {upsample_mode}. Must be 'deconv' or 'identity'.")

    def forward(self, x, skip_connection=None):
        if skip_connection is not None:
            if self.skip_resize_mode == 'crop':
                skip_connection = crop_to_match(skip_connection, x, start_dim=2, end_dim=x.ndim)
            x = torch.cat([skip_connection, x], dim=1)
        for block in self.blocks:
            x = block(x)
        x = self.upsample(x)
        return x