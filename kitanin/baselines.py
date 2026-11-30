import torch


def random_indices(labels, ipc, seed):
    generator = torch.Generator().manual_seed(seed)
    selected = []
    for c in labels.unique(sorted=True):
        indices = (labels == c).nonzero().flatten()
        selected.append(indices[torch.randperm(len(indices), generator=generator)[:ipc]])
    return torch.cat(selected)


def herding_indices(features, labels, ipc):
    selected = []
    for c in labels.unique(sorted=True):
        indices = (labels == c).nonzero().flatten()
        points = features[indices]
        distances = (points - points.mean(0)).square().sum(1)
        selected.append(indices[distances.argsort(stable=True)[:ipc]])
    return torch.cat(selected)


def kcenter_indices(features, labels, ipc, seed):
    generator = torch.Generator().manual_seed(seed)
    selected = []
    for c in labels.unique(sorted=True):
        indices = (labels == c).nonzero().flatten()
        points = features[indices]
        center = torch.randint(len(points), (1,), generator=generator).item()
        chosen = [center]
        distances = (points - points[center]).square().sum(1)
        for _ in range(ipc - 1):
            distances[chosen] = -1
            center = distances.argmax().item()
            chosen.append(center)
            distances = torch.minimum(distances, (points - points[center]).square().sum(1))
        selected.append(indices[chosen])
    return torch.cat(selected)
