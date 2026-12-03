"""Offline check on a saved A training subset, not a benchmark."""
import json
from datetime import datetime, timezone

import torch
from torch.utils.data import TensorDataset

from utils.models import get_model
from utils.train import extract_features
from utils.condensation import condense
from santalov.data import A_RESULTS, find_extractor, extractor_input
from santalov.run_experiments import HERE, METHODS, run_method, write_json
from santalov.initialization import cluster_indices
from santalov.diversity import diversity_loss


def saved_subset(name, ipc):
    for path in sorted((A_RESULTS / 'baselines').glob('*/random_s42/config.json')):
        record = json.loads(path.read_text())
        if record['dataset'] == name and record['ipc'] == ipc and record['normalization'] == 'train statistics':
            return torch.load(path.parent / 'synthetic.pt', weights_only=True), record
    raise FileNotFoundError(f'No saved {name} subset')


def fixed_extractor(name, info, images):
    source = find_extractor(name)
    config = json.loads((source.parent / 'config.json').read_text())
    model = get_model(info, 100, 'cpu')
    model.load_state_dict(torch.load(source, weights_only=True))
    model.eval().requires_grad_(False)
    features, seconds = extract_features(model, extractor_input(images, info, config), 'cpu')
    return model, features, config, source, 0, seconds


def run_smoke():
    torch.set_num_threads(4)
    saved, info = saved_subset('FashionMNIST', 50)
    # 40/10 per class; both parts were originally in A's train split.
    train_mask = torch.arange(len(saved['labels'])) % 50 < 40
    x, y, ids = saved['images'], saved['labels'], saved['source_indices']
    train = TensorDataset(x[train_mask], y[train_mask])
    holdout = TensorDataset(x[~train_mask], y[~train_mask])
    data = train, holdout, ids[train_mask].numpy(), ids[~train_mask].numpy(), info
    extractor = fixed_extractor('FashionMNIST', info, train.tensors[0])
    config = dict(ipc=10, k=1, steps=1, inner_epochs=1, batch_real=4, eval_epochs=2,
                  seeds=[42], eval_seeds=[100], device='cpu')
    group = HERE / 'results' / f'smoke_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}'
    group.mkdir(parents=True)
    write_json(group / 'config.json', {**config, 'mode': 'smoke', 'note': 'A train subset only; not research validation; extractor trained on original train including holdout'})
    for method in METHODS:
        run_method(group, method, 42, 0.1, config, data, extractor,
                   reuse_a=False, protocol='smoke_train_subset')
    # CIFAR has only 10 saved real samples/class, so check the combined hook
    # without reporting accuracy on those training images.
    saved, info = saved_subset('CIFAR10', 10)
    train = TensorDataset(saved['images'], saved['labels'])
    model, features, _, _, _, _ = fixed_extractor('CIFAR10', info, saved['images'])
    indices = cluster_indices(features, saved['labels'], 10)
    initial = saved['images'][indices]
    images, labels, history = condense(train, info, {**config, 'model_fn': get_model,
                                       'diversity_weight': 0.1}, init_fn=lambda *args: initial,
                                       diversity_fn=diversity_loss)
    assert torch.isfinite(images).all() and not torch.equal(initial, images)
    assert torch.equal(labels, torch.arange(10).repeat_interleave(10))
    write_json(group / 'cifar_check.json', {'shape': list(images.shape), 'finite': True,
                                           'images_changed': True, 'history': history})
    write_json(group / 'completed.json', {'status': 'done'})
    print(group)
    return group


if __name__ == '__main__':
    run_smoke()
