import unittest

import torch
from torch.utils.data import TensorDataset
from threadpoolctl import threadpool_limits

from kitanin.run_gm import initialize
from utils.condensation import condense
from utils.models import get_model
from santalov.initialization import cluster_indices
from santalov.diversity import diversity_loss, pairwise_penalty


class StudentBTests(unittest.TestCase):
    def test_clusters(self):
        features = torch.tensor([[0., 0.], [1., 0.], [10., 0.], [11., 0.]] * 2)
        labels = torch.arange(2).repeat_interleave(4)
        with threadpool_limits(limits=1):
            indices = cluster_indices(features, labels, 2)
            self.assertTrue(torch.equal(indices, cluster_indices(features, labels, 2)))
            duplicate_indices = cluster_indices(torch.zeros_like(features), labels, 3)
        self.assertEqual(len(indices.unique()), 4)
        self.assertTrue(torch.equal(labels[indices], torch.tensor([0, 0, 1, 1])))
        for block in indices.reshape(2, 2):
            self.assertEqual(len((block % 4 // 2).unique()), 2)
        self.assertEqual(len(duplicate_indices.unique()), 6)
        with self.assertRaises(ValueError):
            cluster_indices(features, labels, 5)

    def test_penalty(self):
        self.assertAlmostEqual(pairwise_penalty(torch.eye(3)).item(), 0)
        self.assertAlmostEqual(pairwise_penalty(torch.ones(3, 2)).item(), 1, places=6)
        self.assertEqual(pairwise_penalty(torch.ones(1, 2)).item(), 0)
        self.assertTrue(torch.isfinite(pairwise_penalty(torch.zeros(3, 2))))

    def test_hook(self):
        torch.set_num_threads(2)
        info = dict(channels=1, image_size=[4, 4], num_classes=2)
        generator = torch.Generator().manual_seed(7)
        train = TensorDataset(torch.randn(24, 1, 4, 4, generator=generator), torch.arange(2).repeat_interleave(12))
        model_fn = lambda info, seed, device: get_model(info, seed, device, 'MLP')
        model = model_fn(info, 42, 'cpu')
        images = train.tensors[0][:10].clone().requires_grad_()
        grad, = torch.autograd.grad(diversity_loss(model, images), images)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0)
        config = dict(ipc=10, k=1, steps=1, batch_real=4, model_fn=model_fn)
        base, labels, _ = condense(train, info, config, init_fn=initialize)
        zero, _, _ = condense(train, info, config, init_fn=initialize, diversity_fn=diversity_loss)
        changed, _, history = condense(train, info, {**config, 'diversity_weight': 0.1}, init_fn=initialize, diversity_fn=diversity_loss)
        self.assertTrue(torch.equal(base, zero))
        self.assertFalse(torch.equal(base, changed))
        self.assertTrue(torch.isfinite(changed).all())
        self.assertGreater(history[0]['diversity_loss'], 0)
        self.assertTrue(torch.equal(labels, torch.arange(2).repeat_interleave(10)))
        indices = cluster_indices(train.tensors[0].flatten(1), train.tensors[1], 10)
        combined, _, _ = condense(train, info, {**config, 'diversity_weight': 0.1},
                                  init_fn=lambda *args: train.tensors[0][indices], diversity_fn=diversity_loss)
        self.assertTrue(torch.isfinite(combined).all())
        self.assertFalse(torch.equal(combined, train.tensors[0][indices]))


if __name__ == '__main__':
    unittest.main()
