import torch

from utils.matching import distance_wb, match_loss


def test_metric_uses_output_channels_and_ignores_vectors():
    real = torch.tensor([[1., 0.], [0., 1.]])
    syn = torch.tensor([[0., 1.], [0., 1.]], requires_grad=True)
    expected = 1 + 1 - 1 / (1 + 1e-6)
    loss = match_loss([syn, torch.ones(2)], [real, torch.zeros(2)])
    torch.testing.assert_close(loss, torch.tensor(expected))
    assert torch.isfinite(torch.autograd.grad(loss, syn)[0]).all()


def test_identical_and_zero_gradients():
    weights = torch.ones(3, 2, 3, 3)
    assert distance_wb(weights, weights).abs() < 1e-5
    assert distance_wb(torch.zeros_like(weights), weights) == 3
    assert distance_wb(torch.ones(3), torch.zeros(3)) == 0


def test_conv_distance_matches_manual_rows():
    real = torch.arange(1., 17.).reshape(2, 2, 2, 2)
    syn = real.flip(0)
    expected = sum(1 - (a * b).sum() / (a.norm() * b.norm() + 1e-6)
                   for a, b in zip(real.flatten(1), syn.flatten(1)))
    torch.testing.assert_close(distance_wb(real, syn), expected)
