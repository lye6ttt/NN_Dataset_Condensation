import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from kitanin.baselines import random_indices
from kitanin.run_gm import initialize
from utils.condensation import condense
from utils.models import get_model
from utils.results import save_csv
from utils.train import evaluate_model, extract_features, synchronize, train_model
from santalov.data import ROOT, A_RESULTS, load_research, prepare_extractor, extractor_input, load_test
from santalov.initialization import cluster_indices
from santalov.diversity import diversity_loss, mean_similarity

HERE = Path(__file__).resolve().parent
METHODS = ('gm', 'gm_real_init', 'gm_cluster', 'gm_diversity', 'gm_cluster_diversity')


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2))


def settings(mode, device):
    if mode == 'debug':
        return dict(ipc=10, k=5, steps=2, inner_epochs=1, batch_real=16,
                    eval_epochs=10, seeds=[42], eval_seeds=[100], device=device)
    return dict(ipc=10, k=200, steps=10, inner_epochs=50, batch_real=256,
                eval_epochs=300, seeds=[42, 43, 44], eval_seeds=[100, 101, 102], device=device)


def matching_baseline(info, train_ids, val_ids, config, seed):
    """Reuse A only when all comparison settings match."""
    for path in sorted((A_RESULTS / 'gm').glob('*/config.json'), reverse=True):
        a = json.loads(path.read_text())
        keys = ('ipc', 'k', 'steps', 'inner_epochs', 'batch_real', 'eval_epochs', 'device')
        if (a.get('dataset') != info['dataset'] or a.get('protocol') != 'research' or
                a.get('seed_data') != seed or a.get('seed_eval') != config['eval_seeds'] or
                any(a.get(key) != config[key] for key in keys) or
                any(not np.allclose(a['info'][key], info[key]) for key in ('mean', 'std'))):
            continue
        folder = path.parent
        if not all((folder / f).exists() for f in ('split.npz', 'metrics.csv', 'synthetic.pt', 'initial.pt', 'history.csv')):
            continue
        with np.load(folder / 'split.npz') as split:
            if np.array_equal(split['train'], train_ids) and np.array_equal(split['val'], val_ids):
                return folder
    return None


def evaluate_run(path, images, labels, val, record, split='val'):
    rows, curves, confusions = [], [], []
    for seed in record['seed_eval']:
        model, history, seconds = train_model(images, labels, seed, record['eval_epochs'], record['device'])
        scores = evaluate_model(model, *val, record['device'])
        rows.append(dict(run_id=record['run_id'], method=record['method'], dataset=record['dataset'],
                         protocol=record['protocol'], ipc=record['ipc'], k=record['k'],
                         seed_data=record['seed_data'], seed_eval=seed, model='ConvNet', split=split,
                         accuracy=scores['accuracy'], macro_f1=scores['macro_f1'],
                         prep_seconds=record['prep_seconds'], synth_seconds=record['synth_seconds'],
                         train_seconds=seconds, device=record['device']))
        curves.extend(dict(seed_eval=seed, **row) for row in history)
        confusions.append(scores['confusion'])
    prefix = 'test_' if split == 'test' else ''
    save_csv(path / f'{prefix}metrics.csv', rows)
    save_csv(path / f'{prefix}eval_history.csv', curves)
    np.save(path / f'{prefix}confusion.npy', np.stack(confusions))
    return float(np.mean([row['accuracy'] for row in rows]))


def run_method(group, method, seed, weight, config, data, extractor, checkpoints=(), reuse_a=True, protocol='research'):
    train, val, train_ids, val_ids, info = data
    model, features, ext_info, source, ext_seconds, feature_seconds = extractor
    name = info['dataset']
    ipc, k, device = config['ipc'], config['k'], config['device']
    weight = weight if 'diversity' in method else 0
    folder = f'{name}_{method}_ipc{ipc}_k{k}_lambda{weight}_s{seed}'
    stamp = group.parent.name + '_pilot' if group.name == 'pilot' else group.name
    run_id = f'{stamp}_{folder}'
    path = group / folder
    path.mkdir(parents=True, exist_ok=False)
    record = {**config, 'run_id': run_id, 'method': method, 'dataset': name, 'protocol': protocol,
              'info': info, 'seed_data': seed, 'seed_eval': config['eval_seeds'], 'split_seed': 42,
              'diversity_weight': weight, 'normalization': 'train statistics', 'lr_img': 0.1,
              'momentum_img': 0.5, 'lr_net': 0.01, 'lr_eval': 0.01, 'momentum_eval': 0.9,
              'weight_decay': 0.0005, 'batch_train': 256, 'augmentation': False,
              'extractor': str(source.relative_to(ROOT)), 'extractor_mean': ext_info['mean'],
              'extractor_std': ext_info['std'], 'extractor_train_seconds': ext_seconds,
              'feature_seconds': feature_seconds, 'selection_seconds': 0, 'prep_seconds': 0,
              'versions': {'python': platform.python_version(), 'torch': str(torch.__version__),
                           'numpy': np.__version__}, 'status': 'running'}
    write_json(path / 'config.json', record)
    np.savez(path / 'split.npz', train=train_ids, val=val_ids)
    indices = None
    if 'cluster' in method:
        start = time.perf_counter()
        with threadpool_limits(limits=4):
            indices = cluster_indices(features, train.tensors[1], ipc, seed)
        record['selection_seconds'] = time.perf_counter() - start
        record['prep_seconds'] = ext_seconds + feature_seconds + record['selection_seconds']
    elif method == 'gm_real_init':
        start = time.perf_counter()
        indices = random_indices(train.tensors[1], ipc, seed)
        record['selection_seconds'] = time.perf_counter() - start
        record['prep_seconds'] = record['selection_seconds']
    initial = initialize(train, info, ipc, seed) if indices is None else train.tensors[0][indices]
    labels = torch.arange(info['num_classes']).repeat_interleave(ipc)
    initial_data = {'images': initial, 'labels': labels}
    if indices is not None:
        initial_data.update(indices=indices, source_indices=torch.as_tensor(train_ids)[indices])
    torch.save(initial_data, path / 'initial.pt')
    engine = {**config, 'model_fn': get_model, 'diversity_weight': weight,
              'checkpoint_path': path / 'checkpoint.pt'}
    baseline = matching_baseline(info, train_ids, val_ids, config, seed) if method == 'gm' and reuse_a else None
    progress = []
    # A checkpoint can be resumed exactly, including momentum and RNG state.
    for budget in sorted(set(checkpoints) | {k}):
        if not 0 < budget <= k:
            continue
        if budget == k and baseline is not None:
            import pandas as pd
            saved = torch.load(baseline / 'synthetic.pt', weights_only=True)
            images, labels = saved['images'], saved['labels']
            history = pd.read_csv(baseline / 'history.csv').to_dict('records')
            original = pd.read_csv(baseline / 'metrics.csv')
            record['synth_seconds'] = float(original['synth_seconds'].iloc[0])
            record['baseline_source'] = str(baseline.relative_to(ROOT))
            original['run_id'] = run_id
            original.to_csv(path / 'metrics.csv', index=False)
            import shutil
            for filename in ('eval_history.csv', 'confusion.npy'):
                if (baseline / filename).exists():
                    shutil.copyfile(baseline / filename, path / filename)
            accuracy = float(original['accuracy'].mean())
        else:
            images, labels, history = condense(train, info, {**engine, 'k': budget}, seed,
                                               init_fn=lambda *args: initial,
                                               diversity_fn=diversity_loss if weight else None)
            seconds = sum(row['seconds'] for row in history if row['step'] == config['steps'] - 1)
            if budget == k:
                record['synth_seconds'] = seconds
                split = 'smoke_holdout' if protocol.startswith('smoke') else 'val'
                accuracy = evaluate_run(path, images, labels, val.tensors, record, split)
            else:
                intermediate = path / f'checkpoint_{budget}'
                intermediate.mkdir()
                torch.save({'images': images, 'labels': labels}, intermediate / 'synthetic.pt')
                accuracy = evaluate_run(intermediate, images, labels, val.tensors,
                                        {**record, 'k': budget, 'synth_seconds': seconds},
                                        'smoke_holdout' if protocol.startswith('smoke') else 'val')
        progress.append({'iteration': budget, 'accuracy': accuracy})
    torch.save({'images': images, 'labels': labels}, path / 'synthetic.pt')
    save_csv(path / 'history.csv', history)
    save_csv(path / 'checkpoints.csv', progress)
    initial_features, _ = extract_features(model, extractor_input(initial, info, ext_info), device)
    final_features, _ = extract_features(model, extractor_input(images, info, ext_info), device)
    record['initial_similarity'] = mean_similarity(initial_features, labels)
    record['final_similarity'] = mean_similarity(final_features, labels)
    record['status'] = 'done'
    write_json(path / 'config.json', record)
    print(name, method, seed, weight, accuracy, flush=True)
    return path, accuracy


def run_experiments(mode='debug', device=None, names=('FashionMNIST', 'CIFAR10'), include_cifar_combined=False):
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if mode == 'main' and device != 'cuda':
        raise ValueError('Main mode is intended for CUDA; use debug on CPU')
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    config = settings(mode, device)
    group = HERE / 'results' / f'{mode}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}'
    group.mkdir(parents=True)
    write_json(group / 'config.json', {**config, 'mode': mode, 'datasets': list(names)})
    # Select lambda only on Fashion validation, and keep it for CIFAR.
    fashion = load_research('FashionMNIST')
    extractor = prepare_extractor(fashion[0], fashion[2], fashion[4], device, HERE / 'cache')
    pilot_config = {**config, 'k': min(config['k'], 100), 'eval_epochs': min(config['eval_epochs'], 100),
                    'seeds': [42], 'eval_seeds': [100]}
    pilot = group / 'pilot'
    pilot.mkdir()
    scores = []
    for weight in (0.01, 0.1, 1.0):
        _, accuracy = run_method(pilot, 'gm_diversity', 42, weight, pilot_config, fashion, extractor)
        scores.append({'lambda': weight, 'accuracy': accuracy})
    save_csv(group / 'pilot.csv', scores)
    weight = max(scores, key=lambda row: row['accuracy'])['lambda']
    write_json(group / 'selection.json', {'lambda': weight, 'split': 'val', 'dataset': 'FashionMNIST'})
    for name in names:
        data = fashion if name == 'FashionMNIST' else load_research(name)
        ext = extractor if name == 'FashionMNIST' else prepare_extractor(data[0], data[2], data[4], device, HERE / 'cache')
        methods = METHODS if name == 'FashionMNIST' or include_cifar_combined else METHODS[:-1]
        for seed in config['seeds']:
            for method in methods:
                if name == 'FashionMNIST' and method == 'gm_diversity' and config == pilot_config:
                    continue  # identical selected pilot is reused by the analysis
                checkpoints = (1, 3) if mode == 'debug' else (50, 100)
                if method not in ('gm', 'gm_real_init', 'gm_cluster'):
                    checkpoints = ()
                run_method(group, method, seed, weight, config, data, ext, checkpoints)
    write_json(group / 'completed.json', {'status': 'done'})
    return group


def evaluate_test(group):
    """Run only after the team's configuration/combination is frozen."""
    from santalov.analysis import selected_runs
    group = Path(group)
    if not (group / 'completed.json').exists():
        raise ValueError('Complete validation experiments before test evaluation')
    if json.loads((group / 'config.json').read_text())['mode'] != 'main':
        raise ValueError('Test evaluation is reserved for the main protocol')
    datasets = {}
    for path in selected_runs(group):
        record = json.loads((path / 'config.json').read_text())
        name = record['dataset']
        if name not in datasets:
            datasets[name] = load_test(name, record['info'])
        saved = torch.load(path / 'synthetic.pt', weights_only=True)
        evaluate_run(path, saved['images'], saved['labels'], datasets[name], record, split='test')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['debug', 'main'], default='debug')
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    parser.add_argument('--fashion-only', action='store_true')
    parser.add_argument('--cifar-combined', action='store_true')
    parser.add_argument('--test', type=Path, help='Evaluate a frozen main results folder on test')
    args = parser.parse_args()
    if args.test:
        evaluate_test(args.test)
    else:
        names = ('FashionMNIST',) if args.fashion_only else ('FashionMNIST', 'CIFAR10')
        print(run_experiments(args.mode, args.device, names, args.cifar_combined))
