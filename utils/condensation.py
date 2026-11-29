import random
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from utils.matching import match_loss


def matching_loss(model, images, labels, real_batches, match_fn=match_loss,
                  diversity_fn=None, mixed_fn=None,
                  diversity_weight=0.0, mixed_weight=0.0):
    parameters = list(model.parameters())
    gm = images.new_zeros(())
    diversity = images.new_zeros(())
    mixed = images.new_zeros(())
    for c, real in enumerate(real_batches):
        syn = images[labels == c]
        real_labels = torch.full((len(real),), c, device=images.device, dtype=torch.long)
        syn_labels = labels[labels == c]
        g_real = torch.autograd.grad(F.cross_entropy(model(real), real_labels), parameters)
        g_real = [g.detach() for g in g_real]
        g_syn = torch.autograd.grad(
            F.cross_entropy(model(syn), syn_labels), parameters, create_graph=True
        )
        gm = gm + match_fn(g_syn, g_real)
        if diversity_fn is not None and diversity_weight != 0:
            diversity = diversity + diversity_fn(model, syn)
    if mixed_fn is not None and mixed_weight != 0:
        real_mix = torch.cat(real_batches)
        real_labels = torch.cat([
            torch.full((len(x),), c, device=images.device, dtype=torch.long)
            for c, x in enumerate(real_batches)
        ])
        mixed = mixed_fn(model, real_mix, real_labels, images, labels, match_fn)
    loss = gm + diversity_weight * diversity + mixed_weight * mixed
    return loss, {'gm_loss': gm.item(), 'diversity_loss': diversity.item(),
                  'mixed_loss': mixed.item(), 'total_loss': loss.item()}


def train_network(model, images, labels, optimizer, epochs, batch_size):
    loader = DataLoader(TensorDataset(images.detach(), labels.detach()),
                        batch_size=batch_size, shuffle=True)
    model.train()
    for _ in range(epochs):
        for x, y in loader:
            optimizer.zero_grad()
            F.cross_entropy(model(x), y).backward()
            optimizer.step()


def condense(train, info, config, seed=42, init_fn=None, match_fn=None,
             diversity_fn=None, mixed_fn=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(config.get('device', 'cpu'))
    ipc = config['ipc']
    steps, inner_epochs = {1: (1, 1), 10: (10, 50), 50: (50, 10)}[ipc]
    steps = config.get('steps', steps)
    inner_epochs = config.get('inner_epochs', inner_epochs)
    real_images, real_labels = next(iter(DataLoader(train, batch_size=len(train))))
    real_classes = [real_images[real_labels == c] for c in range(info['num_classes'])]
    if init_fn is None:
        initial = torch.randn(info['num_classes'] * ipc, info['channels'], *info['image_size'])
    else:
        initial = init_fn(train, info, ipc, seed)
    images = initial.detach().to(device).clone().requires_grad_(True)
    labels = torch.arange(info['num_classes'], device=device).repeat_interleave(ipc)
    optimizer_img = torch.optim.SGD([images], lr=config.get('lr_img', 0.1), momentum=0.5)
    history = []
    for iteration in range(config.get('k', 1000)):
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        model = config['model_fn'](info, seed + iteration, device)
        model.train()
        optimizer_net = torch.optim.SGD(model.parameters(), lr=config.get('lr_net', 0.01))
        for step in range(steps):
            real_batches = [
                x[torch.randperm(len(x))[:config.get('batch_real', 256)]].to(device)
                for x in real_classes
            ]
            loss, values = matching_loss(
                model, images, labels, real_batches, match_fn or match_loss,
                diversity_fn, mixed_fn, config.get('diversity_weight', 0.0),
                config.get('mixed_weight', 0.0),
            )
            optimizer_img.zero_grad()
            images.grad, = torch.autograd.grad(loss, images)
            before = images.detach().clone()
            values['image_grad_norm'] = images.grad.norm().item()
            optimizer_img.step()
            values['image_update_norm'] = (images.detach() - before).norm().item()
            if step < steps - 1:
                train_network(model, images, labels, optimizer_net, inner_epochs,
                              config.get('batch_train', 256))
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            history.append({'iteration': iteration, 'step': step, **values,
                            'seconds': time.perf_counter() - start})
    return images.detach().cpu(), labels.detach().cpu(), history
