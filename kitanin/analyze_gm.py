import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
from torchvision.datasets import FashionMNIST

from kitanin.debug_gm import get_debug_model, save_csv
from kitanin.diagnostics import inspect_step, layer_distances

matplotlib.use('Agg')
from matplotlib import pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    path = args.run or sorted(Path('kitanin/results').glob('fashion_gm_ipc1_k20_*'))[-1]
    config = json.loads((path / 'config.json').read_text())
    info = config['info']
    initial = torch.load(path / 'initial.pt', weights_only=True)['images']
    saved = torch.load(path / 'synthetic.pt', weights_only=True)
    final, labels = saved['images'], saved['labels']
    dataset = FashionMNIST('data', train=True)
    indices = torch.from_numpy(np.load(path / 'split.npz')['train'])
    generator = torch.Generator().manual_seed(2026)
    real_batches = []
    for c in range(10):
        candidates = indices[dataset.targets[indices] == c]
        selected = candidates[torch.randperm(len(candidates), generator=generator)[:16]]
        images = dataset.data[selected].float().unsqueeze(1) / 255
        real_batches.append((images - info['mean'][0]) / info['std'][0])
    model = get_debug_model(info, 2026, 'cpu')
    report = inspect_step(model, initial, labels, real_batches)
    report.update({'probe_seed': 2026, 'real_per_class': 16, 'real_split': 'train',
                   'lr': 0.1, 'initialization': 'saved initial Gaussian noise'})
    (path / 'diagnostics.json').write_text(json.dumps(report, indent=2))
    model = get_debug_model(info, 2026, 'cpu')
    distances = layer_distances(model, initial, final, labels, real_batches)
    save_csv(path / 'layer_distances.csv', distances)
    names = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat',
             'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Boot']
    fig, axes = plt.subplots(3, 10, figsize=(15, 5), layout='constrained')
    for row, images in enumerate([initial, final, torch.stack([batch[0] for batch in real_batches])]):
        for c in range(10):
            pixels = images[c, 0] * info['std'][0] + info['mean'][0]
            axes[row, c].imshow(pixels.clamp(0, 1), cmap='gray', vmin=0, vmax=1)
            axes[row, c].set_xticks([])
            axes[row, c].set_yticks([])
            if row == 0:
                axes[row, c].set_title(names[c], fontsize=9)
        axes[row, 0].set_ylabel(['Initial noise', 'GM, K=20', 'Real train'][row])
    fig.savefig(path / 'before_after.png', dpi=160)
    plt.close(fig)
    layers = list(dict.fromkeys(row['layer'] for row in distances))
    fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
    x = np.arange(len(layers))
    for offset, stage in [(-0.18, 'initial'), (0.18, 'final')]:
        values = [np.mean([row['distance'] / row['channels'] for row in distances
                           if row['stage'] == stage and row['layer'] == layer]) for layer in layers]
        ax.bar(x + offset, values, width=0.36, label=stage)
    ax.set_xticks(x, ['Conv 1', 'Conv 2', 'Conv 3', 'Classifier'])
    ax.set(ylabel='Distance per output channel', title='Fixed unseen probe network, seed=2026')
    ax.legend()
    fig.savefig(path / 'layer_distances.png', dpi=160)
    plt.close(fig)
    print(json.dumps({'path': str(path), **report}, indent=2))


if __name__ == '__main__':
    main()
