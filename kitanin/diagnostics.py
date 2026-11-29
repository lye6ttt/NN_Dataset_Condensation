import torch
from torch.nn import functional as F

from utils.condensation import matching_loss, train_network
from utils.matching import distance_wb


def inspect_step(model, images, labels, real_batches, lr=0.1):
    images = images.detach().clone().requires_grad_(True)
    original_images = images.detach().clone()
    original_weights = [p.detach().clone() for p in model.parameters()]
    loss_before, _ = matching_loss(model, images, labels, real_batches)
    gradient, = torch.autograd.grad(loss_before, images)
    with torch.no_grad():
        images -= lr * gradient
    loss_after, _ = matching_loss(model, images, labels, real_batches)
    report = {
        'loss_before': loss_before.item(), 'loss_after': loss_after.item(),
        'image_gradient_norm': gradient.norm().item(),
        'image_update_norm': (images.detach() - original_images).norm().item(),
        'weights_changed_by_gm': any(not torch.equal(a, b) for a, b in zip(original_weights, model.parameters())),
        'finite_image_gradient': torch.isfinite(gradient).all().item(),
    }
    updated_images = images.detach().clone()
    train_network(model, images, labels, torch.optim.SGD(model.parameters(), lr=0.01), 1, len(images))
    report['weights_changed_by_training'] = any(
        not torch.equal(a, b) for a, b in zip(original_weights, model.parameters())
    )
    report['images_changed_by_training'] = not torch.equal(updated_images, images)
    return report


def layer_distances(model, initial, final, labels, real_batches):
    parameters = list(model.parameters())
    names = [name for name, _ in model.named_parameters()]
    rows = []
    for c, real in enumerate(real_batches):
        target = torch.full((len(real),), c, dtype=torch.long, device=real.device)
        g_real = torch.autograd.grad(F.cross_entropy(model(real), target), parameters)
        for stage, images in [('initial', initial), ('final', final)]:
            g_syn = torch.autograd.grad(
                F.cross_entropy(model(images[labels == c]), labels[labels == c]), parameters
            )
            for name, real_grad, syn_grad in zip(names, g_real, g_syn):
                if real_grad.ndim > 1:
                    rows.append({'class': c, 'stage': stage, 'layer': name,
                                 'distance': distance_wb(real_grad, syn_grad).item(),
                                 'channels': real_grad.shape[0]})
    return rows
