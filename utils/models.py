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


class MLP(nn.Module):
    def __init__(self, image_shape, num_classes):
        super().__init__()
        size = image_shape[0] * image_shape[1] * image_shape[2]
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(size, 128), nn.ReLU(),
                                     nn.Linear(128, 128), nn.ReLU())
        self.classifier = nn.Linear(128, num_classes)

    def features(self, images):
        return self.encoder(images)

    def forward(self, images):
        return self.classifier(self.features(images))


class LeNet(nn.Module):
    def __init__(self, image_shape, num_classes):
        super().__init__()
        layers = nn.Sequential(
            nn.Conv2d(image_shape[0], 6, 5, padding=2 if image_shape[0] == 1 else 0),
            nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(6, 16, 5), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
        )
        size = layers(torch.zeros(1, *image_shape)).shape[1]
        self.encoder = nn.Sequential(layers, nn.Linear(size, 120), nn.ReLU(), nn.Linear(120, 84), nn.ReLU())
        self.classifier = nn.Linear(84, num_classes)

    def features(self, images):
        return self.encoder(images)

    def forward(self, images):
        return self.classifier(self.features(images))


def get_model(info, seed, device, name='ConvNet'):
    torch.manual_seed(seed)
    model = {'ConvNet': ConvNet, 'MLP': MLP, 'LeNet': LeNet}[name]
    return model((info['channels'], *info['image_size']), info['num_classes']).to(device)
