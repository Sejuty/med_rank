"""PyTorch dataset reading straight from the uint8 memmap.

Images come out as float tensors (1, crop, crop) in [0, 1]. Channel repeat
and normalisation live in the model wrapper (models/build.py), so the data
pipeline is the same for every model."""

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2

from medrank.data.preprocess import open_memmap


def transforms(train, crop):
    if train:
        # No horizontal flip: the heart sits on one side.
        return v2.Compose([
            v2.RandomResizedCrop(crop, scale=(0.8, 1.0), ratio=(0.9, 1.1), antialias=True),
            v2.RandomRotation(10),
            v2.ColorJitter(brightness=0.1, contrast=0.1),
        ])
    return v2.CenterCrop(crop)


class XrayDataset(Dataset):
    def __init__(self, images_path, n_total, size, rows, labels, train, crop):
        self.images_path, self.n_total, self.size = str(images_path), n_total, size
        self.rows = np.asarray(rows, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.float32)
        self.tf = transforms(train, crop)
        self._mm = None  # opened lazily, once per worker process

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self._mm is None:
            self._mm = open_memmap(self.images_path, self.n_total, self.size, mode="r")
        img = torch.from_numpy(np.array(self._mm[self.rows[i]], copy=True))
        img = img.unsqueeze(0).float().div_(255.0)
        return self.tf(img), torch.tensor(self.labels[i])


def make(cfg, paths, frame, n_total, train):
    d = cfg["data"]
    return XrayDataset(paths.images, n_total, d["image_size"], frame["row"].values,
                       frame["label"].values, train=train, crop=d["crop"])
