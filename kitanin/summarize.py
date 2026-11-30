import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def summarize(stamp='gpu_20261129'):
    root = Path(__file__).resolve().parent
    path = root / 'results/gpu' / stamp
    completed = json.loads((path / 'completed.json').read_text())
    frames = []
    for relative in completed.values():
        source = root / relative
        files = list(source.glob('metrics.csv')) + list(source.glob('*/metrics.csv'))
        for filename in files:
            config = json.loads((filename.parent / 'config.json').read_text())
            frame = pd.read_csv(filename, dtype={'ipc': str})
            frame['ipc'] = frame['ipc'].fillna('full')
            frame['eval_epochs'] = config['eval_epochs']
            frame['experiment'] = 'architectures' if 'models' in config else 'main'
            frames.append(frame)
    metrics = pd.concat(frames, ignore_index=True)
    keys = ['experiment', 'dataset', 'method', 'ipc', 'model', 'k', 'eval_epochs', 'device', 'split']
    seeds = metrics.groupby(keys + ['seed_data'], dropna=False).agg(
        accuracy=('accuracy', 'mean'), macro_f1=('macro_f1', 'mean'), evaluations=('seed_eval', 'nunique')
    )
    summary = seeds.groupby(keys).agg(
        accuracy=('accuracy', 'mean'), accuracy_std=('accuracy', 'std'),
        macro_f1=('macro_f1', 'mean'), data_seeds=('accuracy', 'count'), evaluations=('evaluations', 'sum')
    )
    model_std = metrics.groupby(keys)['accuracy'].std()
    for method in ['full', 'herding']:
        index = summary.index.get_level_values('method') == method
        summary.loc[index, 'accuracy_std'] = model_std
    times = metrics.drop_duplicates(keys + ['seed_data']).groupby(keys)[['prep_seconds', 'synth_seconds']].mean()
    times['train_seconds'] = metrics.groupby(keys)['train_seconds'].mean()
    summary = summary.join(times)
    metrics.to_csv(path / 'metrics.csv', index=False)
    seeds.to_csv(path / 'seed_scores.csv')
    summary.to_csv(path / 'summary.csv')
    scores = summary.reset_index()
    main = scores[scores['experiment'] == 'main']
    ipc = main[(main['dataset'] == 'FashionMNIST') & main['method'].isin(['gm', 'random'])].copy()
    ipc['ipc'] = ipc['ipc'].astype(int)
    mean = ipc.pivot(index='ipc', columns='method', values='accuracy') * 100
    std = ipc.pivot(index='ipc', columns='method', values='accuracy_std') * 100
    mean.plot(marker='o', yerr=std)
    plt.xlabel('IPC')
    plt.ylabel('validation accuracy, %')
    plt.tight_layout()
    plt.savefig(path / 'ipc.png')
    plt.close('all')
    selected = main[main['ipc'].isin(['10', 'full'])]
    mean = selected.pivot(index='dataset', columns='method', values='accuracy') * 100
    std = selected.pivot(index='dataset', columns='method', values='accuracy_std') * 100
    mean.plot.bar(yerr=std, rot=0)
    plt.ylabel('validation accuracy, %')
    plt.tight_layout()
    plt.savefig(path / 'methods.png')
    plt.close('all')
    architectures = scores[scores['experiment'] == 'architectures']
    mean = architectures.pivot(index='model', columns='method', values='accuracy') * 100
    std = architectures.pivot(index='model', columns='method', values='accuracy_std') * 100
    mean.plot.bar(yerr=std, rot=0)
    plt.ylabel('validation accuracy, %')
    plt.tight_layout()
    plt.savefig(path / 'architectures.png')
    plt.close('all')
    print(summary)
    return summary


if __name__ == '__main__':
    summarize()
