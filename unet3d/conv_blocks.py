import torch

class ConvReLU3d(torch.nn.Module):
    def __init__(self, input_dim, output_dim, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.conv = torch.nn.Conv3d(input_dim, output_dim, kernel_size=kernel_size, stride=stride, padding=padding)
        self.relu = torch.nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.relu(x)
        return x