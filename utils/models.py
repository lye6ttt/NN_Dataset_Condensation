import torch
from torch import nn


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


def get_model(info, seed, device):
    torch.manual_seed(seed)
    return ConvNet((info['channels'], *info['image_size']), info['num_classes']).to(device)
