import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from utils.condensation import condense, matching_loss, train_network


def get_model(info, seed, device):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Flatten(), nn.Linear(16, 8), nn.Tanh(), nn.Linear(8, 2)).to(device)


def setup_data():
    torch.manual_seed(0)
    images = torch.randn(8, 1, 4, 4)
    labels = torch.arange(2).repeat_interleave(4)
    info = {'channels': 1, 'image_size': (4, 4), 'num_classes': 2}
    config = {'ipc': 1, 'k': 2, 'batch_real': 3, 'model_fn': get_model}
    return TensorDataset(images, labels), info, config


def test_gm_changes_images_only_and_network_step_changes_weights_only():
    _, info, _ = setup_data()
    model = get_model(info, 42, 'cpu')
    images = torch.randn(2, 1, 4, 4, requires_grad=True)
    labels = torch.arange(2)
    before_images = images.detach().clone()
    before_weights = [p.detach().clone() for p in model.parameters()]
    real = [torch.randn(3, 1, 4, 4) for _ in range(2)]
    loss, _ = matching_loss(model, images, labels, real)
    optimizer = torch.optim.SGD([images], lr=0.1)
    images.grad, = torch.autograd.grad(loss, images)
    assert torch.isfinite(loss) and torch.isfinite(images.grad).all()
    assert images.grad.norm() > 0
    optimizer.step()
    assert not torch.equal(images, before_images)
    assert all(torch.equal(a, b) for a, b in zip(before_weights, model.parameters()))
    before_images = images.detach().clone()
    train_network(model, images, labels, torch.optim.SGD(model.parameters(), lr=0.1), 1, 2)
    assert torch.equal(images, before_images)
    assert any(not torch.equal(a, b) for a, b in zip(before_weights, model.parameters()))


def test_zero_weight_hooks_are_not_called_and_seed_is_reproducible():
    train, info, config = setup_data()
    def inactive(*args):
        pytest.fail('Zero-weight hook was called')
    first = condense(train, info, config)
    second = condense(train, info, config, diversity_fn=inactive, mixed_fn=inactive)
    torch.testing.assert_close(first[0], second[0], rtol=0, atol=0)
    assert first[1].tolist() == [0, 1]
    assert len(first[2]) == 2


def test_active_hooks_initialization_and_inner_training():
    train, info, config = setup_data()
    config.update(steps=2, inner_epochs=1, diversity_weight=0.1, mixed_weight=0.2)
    calls = []
    def init(train, info, ipc, seed):
        return torch.ones(2, 1, 4, 4)
    def diversity(model, images):
        calls.append('diversity')
        return images.square().mean()
    def mixed(model, real, real_labels, images, labels, match_fn):
        calls.append('mixed')
        assert real.shape[0] == 6
        assert real_labels.bincount().tolist() == [3, 3]
        return images.square().mean()
    images, labels, history = condense(train, info, config, init_fn=init,
                                      diversity_fn=diversity, mixed_fn=mixed)
    assert torch.isfinite(images).all()
    assert not torch.equal(images, torch.ones_like(images))
    assert len(history) == 4
    assert calls.count('diversity') == 8 and calls.count('mixed') == 4
    assert all(row['diversity_loss'] > 0 and row['mixed_loss'] > 0 for row in history)


@pytest.mark.parametrize('ipc, expected_steps', [(1, 1), (10, 10)])
def test_ipc_balance_and_default_matching_steps(ipc, expected_steps):
    train, info, config = setup_data()
    config.update(ipc=ipc, k=1, inner_epochs=1)
    images, labels, history = condense(train, info, config)
    assert images.shape == (2 * ipc, 1, 4, 4)
    assert labels.bincount().tolist() == [ipc, ipc]
    assert len(history) == expected_steps
    assert torch.isfinite(images).all()


def test_custom_matching_hook():
    train, info, config = setup_data()
    calls = []
    def matching(syn, real):
        calls.append(1)
        assert all(not g.requires_grad for g in real)
        assert all(g.requires_grad for g in syn)
        return sum((a - b).square().sum() for a, b in zip(syn, real))
    images, _, _ = condense(train, info, config, match_fn=matching)
    assert len(calls) == 4
    assert torch.isfinite(images).all()
