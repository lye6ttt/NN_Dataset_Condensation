def distance_wb(g_real, g_syn):
    if g_real.ndim == 1:
        return g_syn.sum() * 0
    real = g_real.flatten(1)
    syn = g_syn.flatten(1)
    cosine = (real * syn).sum(dim=1) / (
        real.norm(dim=1) * syn.norm(dim=1) + 1e-6
    )
    return (1 - cosine).sum()


def match_loss(g_syn, g_real):
    return sum(distance_wb(real, syn) for syn, real in zip(g_syn, g_real))
