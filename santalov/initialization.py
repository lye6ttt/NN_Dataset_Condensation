import warnings

import torch
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning


def cluster_indices(features, labels, ipc, seed=42):
    """Select IPC different real images per class, nearest to cluster centers."""
    selected = []
    for c in labels.unique(sorted=True):
        indices = torch.where(labels == c)[0]
        if len(indices) < ipc:
            raise ValueError(f'Class {c.item()} has fewer than {ipc} images')
        points = features[indices].float().cpu()
        with warnings.catch_warnings():
            # Equal feature vectors can leave some clusters empty.
            warnings.simplefilter('ignore', ConvergenceWarning)
            kmeans = KMeans(n_clusters=ipc, random_state=seed, n_init=10).fit(points.numpy())
        assignments = torch.from_numpy(kmeans.labels_)
        centers = torch.from_numpy(kmeans.cluster_centers_)
        chosen = torch.zeros(len(points), dtype=torch.bool)
        # First choose from non-empty clusters; then fill empty ones.
        representatives = {}
        for cluster in range(ipc):
            candidates = torch.where(assignments == cluster)[0]
            if len(candidates):
                distances = (points[candidates] - centers[cluster]).square().sum(1)
                index = candidates[distances.argmin()]
                representatives[cluster] = index
                chosen[index] = True
        for cluster in range(ipc):
            if cluster not in representatives:
                distances = (points - centers[cluster]).square().sum(1)
                distances[chosen] = float('inf')
                index = distances.argmin()
                representatives[cluster] = index
                chosen[index] = True
        selected.extend(indices[representatives[i]] for i in range(ipc))
    return torch.stack(selected)
