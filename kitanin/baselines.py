import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms


class ConvNet(nn.Module):
    def __init__(self, image_shape, num_classes):
        super().__init__()
        layers = []
        channels = image_shape[0]
        for depth in range(3):
            padding = 3 if depth == 0 and channels == 1 else 1
            layers.extend([
                nn.Conv2d(channels, 128, 3, padding=padding),
                nn.GroupNorm(128, 128), nn.ReLU(), nn.AvgPool2d(2),
            ])
            channels = 128
        self.encoder = nn.Sequential(*layers)
        size = self.features(torch.zeros(1, *image_shape)).shape[1]
        self.classifier = nn.Linear(size, num_classes)

    def features(self, images):
        return self.encoder(images).flatten(1)

    def forward(self, images):
        return self.classifier(self.features(images))


def load_data(path, name='FashionMNIST', split_seed=42):
    datasets.FashionMNIST.mirrors = ['https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/']
    dataset = getattr(datasets, name)(path, train=True, download=True, transform=transforms.ToTensor())
    images, labels = next(iter(DataLoader(dataset, batch_size=len(dataset))))
    train_indices, val_indices = train_test_split(
        np.arange(len(labels)), test_size=0.1, stratify=labels.numpy(), random_state=split_seed
    )
    mean = images[train_indices].mean(dim=(0, 2, 3), keepdim=True)
    std = images[train_indices].std(dim=(0, 2, 3), correction=0, keepdim=True)
    images = (images - mean) / std
    info = {'dataset': name, 'mean': mean.flatten().tolist(), 'std': std.flatten().tolist(),
            'channels': images.shape[1], 'image_size': list(images.shape[2:]),
            'num_classes': len(dataset.classes), 'classes': dataset.classes}
    return images, labels, train_indices, val_indices, info


def synchronize(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def train_model(images, labels, seed, epochs, device, batch_size=256):
    torch.manual_seed(seed)
    model = ConvNet(images.shape[1:], int(labels.max()) + 1).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=0.0005)
    loader = DataLoader(TensorDataset(images, labels), batch_size=batch_size, shuffle=True)
    history = []
    synchronize(device)
    start = time.perf_counter()
    for epoch in range(epochs):
        if epoch == epochs // 2:
            for group in optimizer.param_groups:
                group['lr'] *= 0.1
        total_loss, correct = 0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
        history.append({'epoch': epoch + 1, 'train_loss': total_loss / len(labels),
                        'train_accuracy': correct / len(labels)})
    synchronize(device)
    return model, history, time.perf_counter() - start


def evaluate_model(model, images, labels, device):
    model.eval()
    predictions = []
    with torch.no_grad():
        for x in images.split(256):
            predictions.append(model(x.to(device)).argmax(1).cpu())
    predictions = torch.cat(predictions).numpy()
    return {'accuracy': accuracy_score(labels.numpy(), predictions),
            'macro_f1': f1_score(labels.numpy(), predictions, average='macro', zero_division=0),
            'confusion': confusion_matrix(labels.numpy(), predictions, labels=np.arange(model.classifier.out_features))}


def extract_features(model, images, device):
    model.eval()
    features = []
    synchronize(device)
    start = time.perf_counter()
    with torch.no_grad():
        for batch in images.split(256):
            features.append(model.features(batch.to(device)).cpu())
    synchronize(device)
    return torch.cat(features), time.perf_counter() - start


def random_indices(labels, ipc, seed):
    generator = torch.Generator().manual_seed(seed)
    selected = []
    for c in labels.unique(sorted=True):
        indices = (labels == c).nonzero().flatten()
        selected.append(indices[torch.randperm(len(indices), generator=generator)[:ipc]])
    return torch.cat(selected)


def herding_indices(features, labels, ipc):
    selected = []
    for c in labels.unique(sorted=True):
        indices = (labels == c).nonzero().flatten()
        points = features[indices]
        distances = (points - points.mean(0)).square().sum(1)
        selected.append(indices[distances.argsort(stable=True)[:ipc]])
    return torch.cat(selected)


def kcenter_indices(features, labels, ipc, seed):
    generator = torch.Generator().manual_seed(seed)
    selected = []
    for c in labels.unique(sorted=True):
        indices = (labels == c).nonzero().flatten()
        points = features[indices]
        center = torch.randint(len(points), (1,), generator=generator).item()
        chosen = []
        distances = torch.full((len(points),), float('inf'))
        for _ in range(ipc):
            chosen.append(center)
            distances = torch.minimum(distances, (points - points[center]).square().sum(1))
            distances[chosen] = -1
            center = distances.argmax().item()
        selected.append(indices[chosen])
    return torch.cat(selected)
