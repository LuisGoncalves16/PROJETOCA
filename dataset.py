import time
from pathlib import Path

import torch
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms


# ----------------------------
# DATASET NORMAL (CIFAR-10)
# ----------------------------
def get_cifar10_dataset(data_dir="./data", train=True, download=False):

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    dataset = datasets.CIFAR10(
        root=data_dir,
        train=train,
        download=download,
        transform=transform,
    )

    return dataset


def get_imagenet_dataset(data_dir, train=True, subset_fraction=1.0, subset_seed=42):
    root = Path(data_dir)
    split_dir = root / ("train" if train else "val")
    dataset_dir = split_dir if split_dir.is_dir() else root

    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"ImageNet dataset path not found: {dataset_dir}"
        )

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])

    dataset = datasets.ImageFolder(
        root=str(dataset_dir),
        transform=transform,
    )

    if not 0 < subset_fraction <= 1.0:
        raise ValueError("subset_fraction must be in the interval (0, 1].")

    if subset_fraction < 1.0:
        subset_size = max(1, int(len(dataset) * subset_fraction))
        generator = torch.Generator().manual_seed(subset_seed)
        indices = torch.randperm(len(dataset), generator=generator)[:subset_size].tolist()
        dataset = Subset(dataset, indices)

    return dataset


# ----------------------------
# DATASET LENTO (IMPORTANTE)
# ----------------------------
class SlowDataset(Dataset):

    def __init__(self, size=10000, delay=0.01):
        self.size = size
        self.delay = delay

    def __len__(self):
        return self.size

    def __getitem__(self, idx):

        # simular I/O lento
        time.sleep(self.delay)

        x = torch.randn(3, 224, 224)
        y = torch.randint(0, 10, (1,)).item()

        return x, y
