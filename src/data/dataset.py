from pathlib import Path
import numpy as np
import torch


class VoxelDataset(torch.utils.data.Dataset):
    def __init__(self, capture_dir, transform=None):
        self.capture_paths = sorted(Path(capture_dir).glob("*.npy"))
        self.transform = transform

    def __len__(self):
        return len(self.capture_paths)

    def __getitem__(self, idx):
        voxel_data = torch.from_numpy(
            np.load(self.capture_paths[idx])
        ).long()

        if self.transform is not None:
            voxel_data = self.transform(voxel_data)

        return voxel_data