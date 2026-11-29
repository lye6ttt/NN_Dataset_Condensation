import time

import numpy as np
import torch
from torch import nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset

from utils.models import get_model


def synchronize(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def train_model(images, labels, seed, epochs, device, batch_size=256, model_name='ConvNet'):
    info = {'channels': images.shape[1], 'image_size': images.shape[2:], 'num_classes': int(labels.max()) + 1}
    model = get_model(info, seed, device, model_name)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=0.0005)
    loader = DataLoader(TensorDataset(images, labels), batch_size=batch_size, shuffle=True)
    history = []
    synchronize(device)
    start = time.perf_counter()
    for epoch in range(epochs):
        if epoch == epochs // 2:
            for group in optimizer.param_groups:
                group['lr'] *= 0.1
        total_loss = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
        history.append({'epoch': epoch + 1, 'train_loss': total_loss / len(labels)})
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
