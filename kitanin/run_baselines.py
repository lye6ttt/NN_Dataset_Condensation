import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from kitanin.baselines import herding_indices, kcenter_indices, random_indices
from utils.datasets import load_data
from utils.results import save_csv
from utils.train import evaluate_model, extract_features, train_model


def run_baselines(name='FashionMNIST', ipc=10, epochs=10, full_epochs=2,
                  seeds=(42,), eval_seeds=(100,), device='cpu', methods=('full', 'random', 'herding', 'kcenter')):
    torch.set_num_threads(4)
    root = Path(__file__).resolve().parent
    images, labels, train_indices, val_indices, info = load_data(root / 'data', name)
    train_images, train_labels = images[train_indices], labels[train_indices]
    val_images, val_labels = images[val_indices], labels[val_indices]
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    group_id = f'{name}_baselines_train_stats_{stamp}'
    path = root / 'results/baselines' / group_id
    path.mkdir(parents=True)
    config = {**info, 'group_id': group_id, 'protocol': 'research', 'ipc': ipc,
              'seed_data': seeds, 'seed_eval': eval_seeds, 'split_seed': 42,
              'train_size': len(train_indices), 'val_size': len(val_indices),
              'eval_epochs': epochs, 'full_epochs': full_epochs, 'device': device,
              'normalization': 'train statistics', 'lr': 0.01, 'momentum': 0.9,
              'weight_decay': 0.0005, 'batch_size': 256, 'augmentation': False}
    (path / 'config.json').write_text(json.dumps(config, indent=2))
    np.savez(path / 'split.npz', train=train_indices, val=val_indices)
    train_seconds, feature_seconds = 0, 0
    needs_features = 'herding' in methods or 'kcenter' in methods
    if 'full' in methods or needs_features:
        model, history, train_seconds = train_model(train_images, train_labels, eval_seeds[0], full_epochs, device)
        torch.save(model.cpu().state_dict(), path / 'extractor.pt')
        model.to(device)
        save_csv(path / 'extractor_history.csv', history)
    if needs_features:
        features, feature_seconds = extract_features(model, train_images, device)
        torch.save({'features': features, 'labels': train_labels, 'train_indices': torch.from_numpy(train_indices)}, path / 'features.pt')
    preparation = {'extractor_train_seconds': train_seconds, 'feature_seconds': feature_seconds}
    (path / 'preparation.json').write_text(json.dumps(preparation, indent=2))
    selections = []
    if 'full' in methods:
        selections.append(('full', None))
    for seed in seeds:
        for method in ['random', 'kcenter']:
            if method in methods:
                selections.append((method, seed))
    if 'herding' in methods:
        selections.append(('herding', seeds[0]))
    for method, seed in selections:
        start = time.perf_counter()
        if method == 'full':
            indices = torch.arange(len(train_labels))
        elif method == 'random':
            indices = random_indices(train_labels, ipc, seed)
        elif method == 'herding':
            indices = herding_indices(features, train_labels, ipc)
        else:
            indices = kcenter_indices(features, train_labels, ipc, seed)
        selection_seconds = time.perf_counter() - start if method != 'full' else 0
        run_id = f'{group_id}_{method}_s{seed}'
        run_path = path / f'{method}_s{seed}'
        run_path.mkdir()
        record = {**config, 'run_id': run_id, 'method': method, 'seed_data': seed,
                  'ipc': None if method == 'full' else ipc, 'k': 0,
                  'eval_epochs': full_epochs if method == 'full' else epochs,
                  'prep_seconds': train_seconds + feature_seconds if method in ['herding', 'kcenter'] else 0,
                  'synth_seconds': selection_seconds}
        if needs_features:
            record.update(extractor='../extractor.pt', features='../features.pt')
        (run_path / 'config.json').write_text(json.dumps(record, indent=2))
        selected = {'indices': indices, 'source_indices': torch.from_numpy(train_indices)[indices]}
        if method != 'full':
            selected.update(images=train_images[indices], labels=train_labels[indices])
        torch.save(selected, run_path / 'synthetic.pt')
        metrics, confusions = [], []
        for eval_seed in eval_seeds:
            if method == 'full' and eval_seed == eval_seeds[0]:
                classifier, seconds = model, train_seconds
            else:
                classifier, history, seconds = train_model(
                    train_images[indices], train_labels[indices], eval_seed, record['eval_epochs'], device
                )
                save_csv(run_path / f'history_{eval_seed}.csv', history)
            scores = evaluate_model(classifier, val_images, val_labels, device)
            row = {'run_id': run_id, 'method': method, 'dataset': name, 'protocol': 'research',
                   'ipc': '' if method == 'full' else ipc, 'k': 0, 'seed_data': '' if seed is None else seed,
                   'seed_eval': eval_seed, 'model': 'ConvNet', 'split': 'val',
                   'accuracy': scores['accuracy'], 'macro_f1': scores['macro_f1'],
                   'prep_seconds': record['prep_seconds'], 'synth_seconds': selection_seconds,
                   'train_seconds': seconds, 'device': device}
            metrics.append(row)
            confusions.append(scores['confusion'])
            save_csv(run_path / 'metrics.csv', metrics)
            np.save(run_path / 'confusion.npy', np.stack(confusions))
            print(method, seed, eval_seed, scores['accuracy'])
    return path


if __name__ == '__main__':
    run_baselines()
