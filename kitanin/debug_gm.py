import argparse
import csv
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import numpy as np
import sklearn
import torch
import torchvision
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from utils.condensation import condense, train_network

matplotlib.use('Agg')
from matplotlib import pyplot as plt


def get_debug_model(info, seed, device):
    torch.manual_seed(seed)
    layers = []
    channels = info['channels']
    for depth in range(3):
        layers.extend([
            nn.Conv2d(channels, 128, 3, padding=3 if depth == 0 and channels == 1 else 1),
            nn.GroupNorm(128, 128), nn.ReLU(), nn.AvgPool2d(2),
        ])
        channels = 128
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(128 * 4 * 4, info['num_classes'])).to(device)


def save_csv(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--k', type=int, default=20)
    parser.add_argument('--batch-real', type=int, default=64)
    parser.add_argument('--eval-epochs', type=int, default=100)
    parser.add_argument('--eval-seeds', type=int, nargs='+', default=[100, 101, 102])
    args = parser.parse_args()
    torch.set_num_threads(4)
    start = time.perf_counter()
    info = {'channels': 1, 'image_size': [28, 28], 'num_classes': 10,
            'mean': [0.2861], 'std': [0.3530]}
    transform = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(info['mean'], info['std'])
    ])
    datasets.FashionMNIST.mirrors = [
        'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/'
    ]
    dataset = datasets.FashionMNIST('data', train=True, download=True, transform=transform)
    train_indices, val_indices = train_test_split(
        np.arange(len(dataset)), test_size=0.1, random_state=42, stratify=dataset.targets.numpy()
    )
    train = Subset(dataset, train_indices)
    val = Subset(dataset, val_indices)
    prep_seconds = time.perf_counter() - start
    config = {'ipc': 1, 'k': args.k, 'steps': 1, 'inner_epochs': 1,
              'batch_real': args.batch_real, 'batch_train': 256, 'lr_img': 0.1, 'lr_net': 0.01,
              'device': 'cpu', 'model_fn': get_debug_model}
    initial = []
    def initialize(train, info, ipc, seed):
        images = torch.randn(info['num_classes'] * ipc, info['channels'], *info['image_size'])
        initial.append(images.clone())
        return images
    start = time.perf_counter()
    images, labels, history = condense(train, info, config, seed=42, init_fn=initialize)
    synth_seconds = time.perf_counter() - start
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run_id = f'fashion_gm_ipc1_k{args.k}_s42_research_debug_{stamp}'
    path = Path('kitanin/results') / run_id
    path.mkdir(parents=True)
    torch.save({'images': initial[0], 'labels': labels}, path / 'initial.pt')
    torch.save({'images': images, 'labels': labels}, path / 'synthetic.pt')
    saved = torch.load(path / 'synthetic.pt', weights_only=True)
    images, labels = saved['images'], saved['labels']
    save_csv(path / 'history.csv', history)
    np.savez(path / 'split.npz', train=train_indices, val=val_indices)
    config_record = {key: value for key, value in config.items() if key != 'model_fn'}
    config_record.update({
        'run_id': run_id, 'method': 'gm', 'dataset': 'FashionMNIST', 'protocol': 'research',
        'mode': 'debug', 'seed_data': 42, 'split_seed': 42, 'seed_eval': args.eval_seeds, 'info': info,
        'model': 'ConvNet', 'model_fn': 'kitanin.debug_gm.get_debug_model',
        'eval': {'epochs': args.eval_epochs, 'lr': 0.01, 'lr_drop_epoch': args.eval_epochs // 2, 'momentum': 0.9,
                 'weight_decay': 0.0005, 'batch_size': 256, 'augmentation': False},
        'train_size': len(train), 'val_size': len(val), 'test_used': False,
        'prep_seconds': prep_seconds, 'synth_seconds': synth_seconds,
        'versions': {'python': platform.python_version(), 'torch': torch.__version__,
                     'torchvision': torchvision.__version__, 'numpy': np.__version__,
                     'sklearn': sklearn.__version__, 'matplotlib': matplotlib.__version__},
        'cuda_available': torch.cuda.is_available(), 'torch_cuda': torch.version.cuda,
        'threads': torch.get_num_threads(), 'platform': platform.platform(),
        'reference_sha': '53f63a672eab9ade02aabe6432706ef56f317d64',
        'source_sha256': {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in
                          ['utils/matching.py', 'utils/condensation.py', 'kitanin/debug_gm.py']},
    })
    (path / 'config.json').write_text(json.dumps(config_record, indent=2))
    metrics, curves, confusions = [], [], []
    for seed in args.eval_seeds:
        start = time.perf_counter()
        model = get_debug_model(info, seed, 'cpu')
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=0.0005)
        for epoch in range(args.eval_epochs):
            if epoch == args.eval_epochs // 2:
                for group in optimizer.param_groups:
                    group['lr'] *= 0.1
            train_network(model, images, labels, optimizer, epochs=1, batch_size=256)
            with torch.no_grad():
                logits = model(images)
                curves.append({'seed_eval': seed, 'epoch': epoch + 1,
                               'train_loss': nn.functional.cross_entropy(logits, labels).item(),
                               'train_accuracy': (logits.argmax(1) == labels).float().mean().item()})
        train_seconds = time.perf_counter() - start
        model.eval()
        predictions, targets = [], []
        with torch.no_grad():
            for x, y in DataLoader(val, batch_size=256):
                predictions.extend(model(x).argmax(1).tolist())
                targets.extend(y.tolist())
        metrics.append({'run_id': run_id, 'method': 'gm', 'dataset': 'FashionMNIST',
                        'protocol': 'research', 'ipc': 1, 'k': args.k, 'seed_data': 42,
                        'seed_eval': seed, 'model': 'ConvNet', 'split': 'val',
                        'accuracy': accuracy_score(targets, predictions),
                        'macro_f1': f1_score(targets, predictions, average='macro', zero_division=0),
                        'prep_seconds': prep_seconds, 'synth_seconds': synth_seconds,
                        'train_seconds': train_seconds, 'device': 'cpu'})
        confusions.append(confusion_matrix(targets, predictions))
        save_csv(path / 'metrics.csv', metrics)
        save_csv(path / 'eval_history.csv', curves)
        np.save(path / 'confusion.npy', np.stack(confusions))
    fig, axes = plt.subplots(1, 10, figsize=(15, 2))
    for c, ax in enumerate(axes):
        ax.imshow((images[c, 0] * info['std'][0] + info['mean'][0]).clamp(0, 1), cmap='gray')
        ax.set_title(str(c))
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(path / 'images.png')
    plt.close(fig)
    fig, ax = plt.subplots()
    ax.plot([row['iteration'] for row in history], [row['gm_loss'] for row in history], marker='o')
    ax.set(xlabel='New network iteration', ylabel='GM loss (sum over classes)', title='Debug run')
    fig.savefig(path / 'loss.png')
    plt.close(fig)
    print(json.dumps({'path': str(path), 'metrics': metrics}, indent=2))


if __name__ == '__main__':
    main()
