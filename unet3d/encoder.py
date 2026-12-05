import torch
from unet3d.conv_blocks import ConvReLU3d

class EncoderBlock3d(torch.nn.Module):
    def __init__(self, 
        in_channels:int, 
        out_channels:int,
        kernel_size:int=3,
        stride:int=1,
        padding:int=1,
        depth:int=2,
        pool_type:str='max'
    ):
        super().__init__()
        blocks = [
            ConvReLU3d(
                in_channels, out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
            )
        ]

        blocks += [
            ConvReLU3d(
                out_channels, out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
            )
            for _ in range(depth - 1)
        ]
        self.blocks = torch.nn.ModuleList(blocks)
        if pool_type == 'max':
            self.pool = torch.nn.MaxPool3d(kernel_size=2, stride=2)
        elif pool_type == 'avg':
            self.pool = torch.nn.AvgPool3d(kernel_size=2, stride=2)
        else:
            raise ValueError(f"Invalid pool_type: {pool_type}. Must be 'max' or 'avg'.")

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        skip = x
        x = self.pool(x)
        return skip, x