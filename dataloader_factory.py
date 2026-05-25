import torch
from torch.utils.data import DataLoader


def create_dataloader(dataset, batch_size=128, num_workers=4, prefetch_factor=2):

    kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": True,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": True,
    }

    if num_workers > 0:
        kwargs["prefetch_factor"] = prefetch_factor
        kwargs["persistent_workers"] = True

    return DataLoader(**kwargs)
    
