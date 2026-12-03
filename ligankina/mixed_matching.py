import torch
from torch.nn.functional import cross_entropy

from utils.matching import match_loss


def mixed_gradient_loss(
    model,
    images_real,
    labels_real,
    images_syn,
    labels_syn,
    match_fn
):
    parameters = tuple(model.parameters())
    real_loss = cross_entropy(model(images_real), labels_real)
    real_gradients = torch.autograd.grad(real_loss, parameters)
    real_gradients = [gradient.detach() for gradient in real_gradients]

    syn_loss = cross_entropy(model(images_syn), labels_syn)
    syn_gradients = torch.autograd.grad(syn_loss, parameters, create_graph=True)
    return match_fn(syn_gradients, real_gradients)


def zero_class_loss(g_syn, g_real):
    return g_syn[0].new_zeros(())


def original_mixed_gradient_loss(
    model,
    images_real,
    labels_real,
    images_syn,
    labels_syn,
    match_fn
):
    return mixed_gradient_loss(
        model,
        images_real,
        labels_real,
        images_syn,
        labels_syn,
        match_loss
    )
