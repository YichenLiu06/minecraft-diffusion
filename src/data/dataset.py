from pathlib import Path
import numpy as np
import torch
import json


class VoxelDataset(torch.utils.data.Dataset):
    def __init__(self, capture_dir, transform=None):
        capture_dir = Path(capture_dir)
        self.capture_paths = sorted(capture_dir.glob("*.npy"))
        with (capture_dir / "id_to_block_state_map.json").open() as f:
            self.id_to_block_state = {
                int(k): v for k, v in json.load(f).items()
            }

        with (capture_dir / "block_state_to_id_map.json").open() as f:
            self.block_state_to_id = json.load(f)

        self.num_categories = len(self.block_state_to_id)
        self.transform = transform

    def __len__(self):
        return len(self.capture_paths)

    def __getitem__(self, idx):
        path = self.capture_paths[idx]
        try:
            capture = np.load(path)
        except (OSError, ValueError, EOFError) as exc:
            raise RuntimeError(f"Could not load voxel capture {path}: {exc}") from exc
        voxel_data = torch.from_numpy(capture).long()
        voxel_data = voxel_data.unsqueeze(0)  # Add channel dimension

        if self.transform is not None:
            voxel_data = self.transform(voxel_data)

        return voxel_data
