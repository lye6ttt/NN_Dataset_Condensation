import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def load_data(path, name='FashionMNIST', split_seed=42, normalization=None):
    datasets.FashionMNIST.mirrors = ['https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/']
    dataset = getattr(datasets, name)(path, train=True, download=True, transform=transforms.ToTensor())
    images, labels = next(iter(DataLoader(dataset, batch_size=len(dataset))))
    train_indices, val_indices = train_test_split(
        np.arange(len(labels)), test_size=0.1, stratify=labels.numpy(), random_state=split_seed
    )
    if normalization is None:
        mean = images[train_indices].mean(dim=(0, 2, 3), keepdim=True)
        std = images[train_indices].std(dim=(0, 2, 3), correction=0, keepdim=True)
    else:
        mean = torch.tensor(normalization['mean']).view(1, -1, 1, 1)
        std = torch.tensor(normalization['std']).view(1, -1, 1, 1)
    images = (images - mean) / std
    info = {'dataset': name, 'mean': mean.flatten().tolist(), 'std': std.flatten().tolist(),
            'channels': images.shape[1], 'image_size': list(images.shape[2:]),
            'num_classes': len(dataset.classes), 'classes': dataset.classes}
    return images, labels, train_indices, val_indices, info
