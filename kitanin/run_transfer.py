import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from kitanin.run_baselines import run_baselines
from kitanin.run_gm import run_gm
from utils.datasets import load_data
from utils.results import save_csv
from utils.train import evaluate_model, train_model


def evaluate_architectures(source, epochs=300, eval_seeds=(100, 101, 102), device='cpu'):
    torch.set_num_threads(4)
    root = Path(__file__).resolve().parent
    source = Path(source)
    config = json.loads((source / 'config.json').read_text())
    info = config.get('info', config)
    images, labels, _, val_indices, _ = load_data(root / 'data', config['dataset'], config['split_seed'], info)
    val_images, val_labels = images[val_indices], labels[val_indices]
    saved = torch.load(source / 'synthetic.pt', weights_only=True)
    images, labels = saved['images'], saved['labels']
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run_id = config['run_id'] + '_architectures_' + stamp
    path = root / 'results/transfer' / run_id
    path.mkdir(parents=True)
    record = {**config, 'run_id': run_id, 'source': str(source.resolve().relative_to(root.parent)),
              'models': ['ConvNet', 'MLP', 'LeNet'], 'eval_epochs': epochs, 'seed_eval': eval_seeds,
              'lr': 0.01, 'momentum': 0.9, 'weight_decay': 0.0005, 'batch_train': 256, 'device': device}
    (path / 'config.json').write_text(json.dumps(record, indent=2))
    metrics, confusions = [], []
    for name in record['models']:
        for seed in eval_seeds:
            model, history, seconds = train_model(images, labels, seed, epochs, device, model_name=name)
            scores = evaluate_model(model, val_images, val_labels, device)
            row = {'run_id': run_id, 'method': config['method'], 'dataset': config['dataset'],
                   'protocol': config['protocol'], 'ipc': config['ipc'], 'k': config['k'],
                   'seed_data': config['seed_data'], 'seed_eval': seed, 'model': name, 'split': 'val',
                   'accuracy': scores['accuracy'], 'macro_f1': scores['macro_f1'],
                   'prep_seconds': 0, 'synth_seconds': 0, 'train_seconds': seconds, 'device': device}
            metrics.append(row)
            confusions.append(scores['confusion'])
            save_csv(path / 'metrics.csv', metrics)
            save_csv(path / f'history_{name}_{seed}.csv', history)
            np.save(path / 'confusion.npy', np.stack(confusions))
            print(name, seed, scores['accuracy'], flush=True)
    return path


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    source = max((root / 'results/gm').glob('FashionMNIST_gm_ipc10*'), key=lambda path: path.stat().st_mtime)
    evaluate_architectures(source, epochs=10, eval_seeds=(100,))
    for ipc in [1, 10, 50]:
        path = run_baselines(ipc=ipc, methods=('random',))
        if ipc == 10:
            evaluate_architectures(path / 'random_s42', epochs=10, eval_seeds=(100,))
    for ipc in [1, 50]:
        loops = (1, 1) if ipc == 1 else (2, 1)
        run_gm(ipc=ipc, k=5, epochs=10, seeds=(42,), eval_seeds=(100,), batch_real=16, loops=loops)
    run_gm(name='CIFAR10', k=5, epochs=10, seeds=(42,), eval_seeds=(100,), batch_real=16, loops=(2, 1))
    run_baselines(name='CIFAR10', methods=('full', 'random'))
