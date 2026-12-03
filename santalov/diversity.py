import torch
from torch.nn import functional as F


def pairwise_penalty(features):
    """Mean squared cosine similarity, without self-pairs."""
    if len(features) <= 1:
        return features.sum() * 0
    z = F.normalize(features.flatten(1), dim=1, eps=1e-8)
    similarity = z @ z.T
    mask = ~torch.eye(len(z), dtype=torch.bool, device=z.device)
    return similarity[mask].square().mean()


def diversity_loss(model, images_class):
    if len(images_class) <= 1:
        return images_class.sum() * 0
    penalty = pairwise_penalty(model.features(images_class))
    # GM sums distances across output channels; use the same scale.
    channels = sum(p.shape[0] for p in model.parameters() if p.ndim > 1)
    return channels * penalty


def mean_similarity(features, labels):
    """Unscaled penalty, averaged over classes, for a fixed extractor."""
    return torch.stack([
        pairwise_penalty(features[labels == c]) for c in labels.unique(sorted=True)
    ]).mean().item()
