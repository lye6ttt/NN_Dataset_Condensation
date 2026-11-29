import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset

from kitanin.baselines import ConvNet, evaluate_model, load_data
from kitanin.condensation import condense, train_network
from kitanin.run_baselines import save_csv


def get_debug_model(info, seed, device):
    torch.manual_seed(seed)
    return ConvNet((info['channels'], *info['image_size']), info['num_classes']).to(device)


def run_debug(k=20, batch_real=64, eval_epochs=100, eval_seeds=(100, 101, 102), name='FashionMNIST'):
    torch.set_num_threads(4)
    root = Path(__file__).resolve().parent
    images, labels, train_indices, val_indices, info = load_data(root / 'data', name)
    train = TensorDataset(images[train_indices], labels[train_indices])
    val_images, val_labels = images[val_indices], labels[val_indices]
    config = {'ipc': 1, 'k': k, 'batch_real': batch_real, 'device': 'cpu', 'model_fn': get_debug_model}
    initial = []

    def initialize(train, info, ipc, seed):
        images = torch.randn(info['num_classes'] * ipc, info['channels'], *info['image_size'])
        initial.append(images.clone())
        return images

    start = time.perf_counter()
    images, labels, history = condense(train, info, config, init_fn=initialize)
    synth_seconds = time.perf_counter() - start
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run_id = f'{name}_gm_ipc1_k{k}_train_stats_{stamp}'
    path = root / 'results' / run_id
    path.mkdir()
    config = {'dataset': name, 'info': info, 'k': k, 'ipc': 1, 'steps': 1, 'batch_real': batch_real,
              'seed_data': 42, 'seed_eval': eval_seeds, 'train_size': len(train_indices),
              'val_size': len(val_indices), 'device': 'cpu', 'normalization': 'train statistics',
              'eval': {'epochs': eval_epochs, 'lr_drop_epoch': eval_epochs // 2}}
    (path / 'config.json').write_text(json.dumps(config, indent=2))
    torch.save({'images': images, 'labels': labels}, path / 'synthetic.pt')
    torch.save({'images': initial[0], 'labels': labels}, path / 'initial.pt')
    np.savez(path / 'split.npz', train=train_indices, val=val_indices)
    save_csv(path / 'history.csv', history)
    metrics, curves, confusions = [], [], []
    for seed in eval_seeds:
        model = get_debug_model(info, seed, 'cpu')
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=0.0005)
        start = time.perf_counter()
        for epoch in range(eval_epochs):
            if epoch == eval_epochs // 2:
                for group in optimizer.param_groups:
                    group['lr'] *= 0.1
            train_network(model, images, labels, optimizer, 1, 256)
            with torch.no_grad():
                logits = model(images)
                curves.append({'seed_eval': seed, 'epoch': epoch + 1,
                               'train_loss': torch.nn.functional.cross_entropy(logits, labels).item()})
        seconds = time.perf_counter() - start
        scores = evaluate_model(model, val_images, val_labels, 'cpu')
        metrics.append({'run_id': run_id, 'method': 'gm', 'dataset': name, 'protocol': 'research',
                        'ipc': 1, 'k': k, 'seed_data': 42, 'seed_eval': seed, 'model': 'ConvNet', 'split': 'val',
                        'accuracy': scores['accuracy'], 'macro_f1': scores['macro_f1'],
                        'prep_seconds': 0, 'synth_seconds': synth_seconds, 'train_seconds': seconds, 'device': 'cpu'})
        confusions.append(scores['confusion'])
        save_csv(path / 'metrics.csv', metrics)
        save_csv(path / 'eval_history.csv', curves)
        np.save(path / 'confusion.npy', np.stack(confusions))
    return path


if __name__ == '__main__':
    run_debug()
