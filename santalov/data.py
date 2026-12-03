import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

from utils.datasets import load_data
from utils.models import get_model
from utils.train import extract_features

ROOT = Path(__file__).resolve().parents[1]
A_RESULTS = ROOT / 'kitanin/results'
DATA = ROOT / 'kitanin/data'


def load_research(name, path=DATA):
    # Same split and train statistics as A's current run_gm.py.
    images, labels, train_ids, val_ids, info = load_data(path, name, split_seed=42)
    return (TensorDataset(images[train_ids], labels[train_ids]),
            TensorDataset(images[val_ids], labels[val_ids]), train_ids, val_ids, info)


def load_test(name, info, path=DATA):
    dataset = getattr(datasets, name)(path, train=False, download=True, transform=transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(info['mean'], info['std'])
    ]))
    return next(iter(DataLoader(dataset, batch_size=len(dataset))))


def find_extractor(name):
    # Prefer the trained extractor from the supplied archive (or a newer A run).
    candidates = []
    for path in (A_RESULTS / 'baselines').glob('*/extractor.pt'):
        config = json.loads((path.parent / 'config.json').read_text())
        if config['dataset'] == name and config.get('protocol') == 'research':
            candidates.append((config.get('full_epochs', 0), path))
    if not candidates:
        raise FileNotFoundError(f'No Student A extractor for {name}; run A baselines first')
    return max(candidates)[1]


def extractor_input(images, info, extractor_info):
    # Older A Fashion extractor uses the paper statistics, not train statistics.
    def stat(values):
        return images.new_tensor(values).view(1, -1, 1, 1)
    return ((images * stat(info['std']) + stat(info['mean']) - stat(extractor_info['mean']))
            / stat(extractor_info['std']))


def prepare_extractor(train, train_ids, info, device, cache, source=None):
    source = Path(source) if source else find_extractor(info['dataset'])
    config = json.loads((source.parent / 'config.json').read_text())
    split = np.load(source.parent / 'split.npz')
    if not np.array_equal(split['train'], train_ids) or config['dataset'] != info['dataset']:
        raise ValueError('Extractor and experiment must use the same train split')
    model = get_model(info, 100, device)
    model.load_state_dict(torch.load(source, map_location=device, weights_only=True))
    model.eval()
    model.requires_grad_(False)
    preparation = json.loads((source.parent / 'preparation.json').read_text())
    labels = train.tensors[1]
    # Include the source group and check the exact train order before reuse.
    cache = Path(cache) / source.parent.name / 'features.pt'
    candidates = [source.parent / 'features.pt', cache]
    for file in candidates:
        if file.exists():
            saved = torch.load(file, map_location='cpu', weights_only=True)
            if (torch.equal(saved['train_indices'], torch.as_tensor(train_ids)) and
                    torch.equal(saved['labels'], labels)):
                seconds = saved.get('feature_seconds', preparation.get('feature_seconds', 0))
                return model, saved['features'], config, source, preparation['extractor_train_seconds'], seconds
    images = extractor_input(train.tensors[0], info, config)
    features, seconds = extract_features(model, images, device)
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'features': features, 'labels': labels, 'train_indices': torch.as_tensor(train_ids),
                'feature_seconds': seconds}, cache)
    return model, features, config, source, preparation['extractor_train_seconds'], seconds
