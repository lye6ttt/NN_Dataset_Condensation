import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset

from utils.condensation import condense
from utils.datasets import load_data
from utils.models import get_model
from utils.results import save_csv
from utils.train import evaluate_model, synchronize, train_model


def initialize(train, info, ipc, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(info['num_classes'] * ipc, info['channels'], *info['image_size'], generator=generator)


def run_gm(name='FashionMNIST', ipc=10, k=1000, epochs=300, seeds=(42, 43, 44),
           eval_seeds=(100, 101, 102), device='cpu', batch_real=256, loops=None,
           run_stamp=None, checkpoint=False):
    torch.set_num_threads(4)
    root = Path(__file__).resolve().parent
    images, labels, train_indices, val_indices, info = load_data(root / 'data', name)
    train = TensorDataset(images[train_indices], labels[train_indices])
    val_images, val_labels = images[val_indices], labels[val_indices]
    steps, inner_epochs = loops or {1: (1, 1), 10: (10, 50), 50: (50, 10)}[ipc]
    config = {'ipc': ipc, 'k': k, 'steps': steps, 'inner_epochs': inner_epochs,
              'batch_real': batch_real, 'device': device}
    stamp = run_stamp or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    paths = []
    for seed in seeds:
        run_id = f'{name}_gm_ipc{ipc}_k{k}_{stamp}_s{seed}'
        path = root / 'results/gm' / run_id
        path.mkdir(parents=True, exist_ok=True)
        initial = initialize(train, info, ipc, seed)
        record = {**config, 'run_id': run_id, 'method': 'gm', 'dataset': name, 'protocol': 'research',
                  'info': info, 'seed_data': seed, 'seed_eval': eval_seeds, 'eval_epochs': epochs,
                  'split_seed': 42, 'train_size': len(train_indices), 'val_size': len(val_indices),
                  'normalization': 'train statistics', 'lr_img': 0.1, 'momentum_img': 0.5,
                  'lr_net': 0.01, 'lr_eval': 0.01, 'momentum_eval': 0.9,
                  'weight_decay': 0.0005, 'batch_train': 256, 'augmentation': False, 'checkpoint': checkpoint}
        (path / 'config.json').write_text(json.dumps(record, indent=2))
        np.savez(path / 'split.npz', train=train_indices, val=val_indices)
        synchronize(device)
        start = time.perf_counter()
        engine = {**config, 'model_fn': get_model}
        if checkpoint:
            engine['checkpoint_path'] = path / 'checkpoint.pt'
        images, labels, history = condense(train, info, engine, seed, init_fn=initialize)
        synchronize(device)
        synth_seconds = time.perf_counter() - start
        if checkpoint:
            synth_seconds = sum(row['seconds'] for row in history if row['step'] == steps - 1)
        torch.save({'images': images, 'labels': labels}, path / 'synthetic.pt')
        torch.save({'images': initial, 'labels': labels}, path / 'initial.pt')
        save_csv(path / 'history.csv', history)
        metrics, curves, confusions = [], [], []
        for eval_seed in eval_seeds:
            model, model_history, seconds = train_model(images, labels, eval_seed, epochs, device)
            curves.extend({'seed_eval': eval_seed, **row} for row in model_history)
            scores = evaluate_model(model, val_images, val_labels, device)
            metrics.append({'run_id': run_id, 'method': 'gm', 'dataset': name, 'protocol': 'research',
                            'ipc': ipc, 'k': k, 'seed_data': seed, 'seed_eval': eval_seed,
                            'model': 'ConvNet', 'split': 'val', 'accuracy': scores['accuracy'],
                            'macro_f1': scores['macro_f1'], 'prep_seconds': 0,
                            'synth_seconds': synth_seconds, 'train_seconds': seconds, 'device': device})
            confusions.append(scores['confusion'])
            save_csv(path / 'metrics.csv', metrics)
            save_csv(path / 'eval_history.csv', curves)
            np.save(path / 'confusion.npy', np.stack(confusions))
            print(seed, eval_seed, scores['accuracy'], flush=True)
        paths.append(path)
    return paths


if __name__ == '__main__':
    run_gm(k=5, epochs=10, seeds=(42,), eval_seeds=(100,), batch_real=16, loops=(2, 1))
