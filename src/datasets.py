from torch.utils.data import Dataset
import torch
import numpy as np

def read_dataset(path):
    samples = []
    
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split(";")
            samples.append({
                "label": int(parts[0]) - 1,
                "data": np.array(
                    [
                        list(map(float, point.strip("()").split(",")))
                        for point in parts[1:]
                    ],
                    dtype=np.float32,
                ),
            })
            
    return samples
    

class TimeSeriesDataset(Dataset):
    
    def __init__(self, path):
        self.samples = read_dataset(path)
                
        # Compute global statistics
        all_data = np.concatenate(
            [sample["data"] for sample in self.samples],
            axis=0,  # (num_samples * timesteps, 2)
        )

        self.mean = all_data.mean(axis=0)
        self.std = all_data.std(axis=0)
        self.std[self.std == 0] = 1.0

        # Standardize every sample
        for sample in self.samples:
            sample["data"] = (sample["data"] - self.mean) / self.std

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        return {
            "data": torch.from_numpy(sample["data"]),
            "label": torch.tensor(sample["label"], dtype=torch.long),
        }