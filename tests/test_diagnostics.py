import torch

from kitanin.diagnostics import inspect_step
from tests.test_condensation import get_model, setup_data
from utils.condensation import matching_loss


def test_image_derivative_matches_finite_differences():
    _, info, _ = setup_data()
    model = get_model(info, 42, 'cpu').double()
    images = torch.randn(2, 1, 4, 4, dtype=torch.float64, requires_grad=True)
    labels = torch.arange(2)
    real = [torch.randn(3, 1, 4, 4, dtype=torch.float64) for _ in range(2)]
    assert torch.autograd.gradcheck(
        lambda x: matching_loss(model, x, labels, real)[0], (images,), eps=1e-6, atol=1e-4
    )


def test_step_report_observes_independent_updates():
    _, info, _ = setup_data()
    model = get_model(info, 42, 'cpu')
    images = torch.randn(2, 1, 4, 4)
    report = inspect_step(model, images, torch.arange(2), [torch.randn(3, 1, 4, 4) for _ in range(2)])
    assert report['finite_image_gradient']
    assert report['image_update_norm'] > 0
    assert not report['weights_changed_by_gm']
    assert report['weights_changed_by_training']
    assert not report['images_changed_by_training']
