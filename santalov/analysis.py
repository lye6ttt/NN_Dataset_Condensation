import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent


def latest_group(mode='debug'):
    groups = sorted((HERE / 'results').glob(f'{mode}_*'))
    groups = [p for p in groups if (p / 'completed.json').exists()]
    if not groups:
        raise FileNotFoundError(f'No completed {mode} run; see README for launch instructions')
    return groups[-1]


def selected_runs(group):
    group = Path(group)
    paths = [p.parent for p in sorted(group.glob('*/config.json'))
             if json.loads(p.read_text()).get('status') == 'done']
    # In debug the selected pilot has exactly the same budget as the main run.
    selection = group / 'selection.json'
    if selection.exists() and not any('FashionMNIST_gm_diversity_' in p.name for p in paths):
        weight = json.loads(selection.read_text())['lambda']
        paths += [p.parent for p in group.glob('pilot/*/config.json')
                  if json.loads(p.read_text())['diversity_weight'] == weight
                  and json.loads(p.read_text()).get('status') == 'done']
    return paths


def load_metrics(group, split='val'):
    frames = []
    for path in selected_runs(group):
        record = json.loads((path / 'config.json').read_text())
        file = path / ('metrics.csv' if split == 'val' else 'test_metrics.csv')
        if not file.exists():
            continue
        frame = pd.read_csv(file)
        for key in ('initial_similarity', 'final_similarity', 'diversity_weight', 'eval_epochs', 'steps', 'inner_epochs', 'batch_real'):
            frame[key] = record[key]
        frames.append(frame)
    if not frames:
        raise ValueError(f'No {split} metrics in {group}')
    return pd.concat(frames, ignore_index=True)


def summarize(metrics):
    # Eval seeds are nested inside data seeds, not independent syntheses.
    keys = ['dataset', 'protocol', 'split', 'ipc', 'k', 'eval_epochs', 'steps', 'inner_epochs', 'batch_real', 'device', 'method']
    seeds = metrics.groupby(keys + ['seed_data'], as_index=False).agg(
        accuracy=('accuracy', 'mean'), macro_f1=('macro_f1', 'mean'),
        prep_seconds=('prep_seconds', 'first'), synth_seconds=('synth_seconds', 'first'),
        train_seconds=('train_seconds', 'mean'), initial_similarity=('initial_similarity', 'first'),
        final_similarity=('final_similarity', 'first'), evaluations=('seed_eval', 'nunique'))
    summary = seeds.groupby(keys, as_index=False).agg(
        accuracy=('accuracy', 'mean'), accuracy_std=('accuracy', 'std'), macro_f1=('macro_f1', 'mean'),
        data_seeds=('seed_data', 'nunique'), evaluations=('evaluations', 'sum'),
        prep_seconds=('prep_seconds', 'mean'), synth_seconds=('synth_seconds', 'mean'),
        train_seconds=('train_seconds', 'mean'), initial_similarity=('initial_similarity', 'mean'),
        final_similarity=('final_similarity', 'mean'))
    baseline = seeds[seeds.method == 'gm'].drop(columns='method')
    paired = seeds.merge(baseline[keys[:-1] + ['seed_data', 'accuracy']],
                         on=keys[:-1] + ['seed_data'], suffixes=('', '_gm'))
    paired['delta_pp'] = (paired['accuracy'] - paired['accuracy_gm']) * 100
    paired['better'] = paired.delta_pp > 0
    differences = paired.groupby(keys, as_index=False).agg(
        delta_pp=('delta_pp', 'mean'), better_seeds=('better', 'sum'), paired_seeds=('better', 'size'))
    return summary.merge(differences, on=keys, how='left')


def plot_scores(summary, methods):
    rows = summary[summary.method.isin(methods)]
    for name, data in rows.groupby('dataset'):
        data = data.set_index('method').reindex([m for m in methods if m in data.method.values])
        fig, ax = plt.subplots(figsize=(8, 3.5))
        errors = data.accuracy_std * 100 if data.accuracy_std.notna().any() else None
        ax.bar(data.index, data.accuracy * 100, yerr=errors.fillna(0) if errors is not None else None, capsize=3)
        ax.set(title=name, ylabel='Accuracy, %', ylim=(0, 100))
        ax.tick_params(axis='x', labelrotation=15)
        fig.tight_layout()
        plt.show()


def plot_progress(group, dataset, seed=42):
    for path in selected_runs(group):
        record = json.loads((path / 'config.json').read_text())
        if record['dataset'] != dataset or record['seed_data'] != seed:
            continue
        if record['method'] not in ('gm', 'gm_real_init', 'gm_cluster'):
            continue
        df = pd.read_csv(path / 'checkpoints.csv')
        plt.plot(df.iteration, df.accuracy * 100, marker='o', label=record['method'])
    plt.xlabel('K (new networks)')
    plt.ylabel('Accuracy, %')
    plt.title(dataset)
    plt.legend()
    plt.show()


def plot_images(group, dataset, methods, seed=42, class_id=None):
    for path in selected_runs(group):
        record = json.loads((path / 'config.json').read_text())
        if record['dataset'] != dataset or record['method'] not in methods or record['seed_data'] != seed:
            continue
        info = record['info']
        columns = info['num_classes'] if class_id is None else record['ipc']
        fig, axes = plt.subplots(2, columns, figsize=(12, 3), squeeze=False)
        for row, filename in enumerate(('initial.pt', 'synthetic.pt')):
            saved = torch.load(path / filename, weights_only=True)
            images = saved['images']
            images = (images * torch.tensor(info['std']).view(1, -1, 1, 1) +
                      torch.tensor(info['mean']).view(1, -1, 1, 1)).clamp(0, 1)
            for c, ax in enumerate(axes[row]):
                x = images[saved['labels'] == c][0] if class_id is None else images[saved['labels'] == class_id][c]
                ax.imshow(x[0], cmap='gray', vmin=0, vmax=1) if x.shape[0] == 1 else ax.imshow(x.permute(1, 2, 0))
                ax.set_xticks([])
                ax.set_yticks([])
                if row == 0:
                    ax.set_title(str(c))
                if c == 0:
                    ax.set_ylabel('start' if row == 0 else 'end')
        description = 'first image per class' if class_id is None else f'all images of class {class_id}'
        fig.suptitle(f'{dataset}: {record["method"]}, {description}')
        fig.tight_layout()
        plt.show()


def plot_similarity(summary, methods):
    for name, data in summary[summary.method.isin(methods)].groupby('dataset'):
        data.set_index('method')[['initial_similarity', 'final_similarity']].plot.bar(rot=15)
        plt.ylabel('Mean squared cosine (lower = more diverse)')
        plt.title(name)
        plt.tight_layout()
        plt.show()


def plot_time(summary, methods):
    for name, data in summary[summary.method.isin(methods)].groupby('dataset'):
        data.set_index('method')[['prep_seconds', 'synth_seconds']].plot.bar(stacked=True, rot=15)
        plt.ylabel('Seconds')
        plt.title(name + ': preparation + synthesis')
        plt.tight_layout()
        plt.show()


def plot_loss(group, dataset, methods, seed=42):
    for path in selected_runs(group):
        record = json.loads((path / 'config.json').read_text())
        if record['dataset'] != dataset or record['method'] not in methods or record['seed_data'] != seed:
            continue
        history = pd.read_csv(path / 'history.csv')
        plt.plot(history.gm_loss, marker='.' if len(history) < 10 else None, label=record['method'])
    plt.xlabel('GM step')
    plt.ylabel('GM loss')
    plt.legend()
    plt.title(dataset)
    plt.show()
