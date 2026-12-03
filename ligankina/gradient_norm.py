import torch

from utils.matching import match_loss


def gradient_norm_loss(g_syn, g_real, mode="logarithmic", level="channel", eps=1e-6):
    if mode not in ("absolute", "relative", "logarithmic"):
        raise ValueError(f"Неизвестный вид штрафа норм: {mode}")
    if level not in ("layer", "channel"):
        raise ValueError(f"Неизвестный уровень сопоставления норм: {level}")
    if not eps > 0:
        raise ValueError("eps должен быть положительным")

    penalties = []
    for syn_gradient, real_gradient in zip(g_syn, g_real):
        if real_gradient.ndim < 2:
            continue

        real_gradient = real_gradient.detach()
        if syn_gradient.dtype in (torch.float16, torch.bfloat16):
            syn_gradient = syn_gradient.float()
        if real_gradient.dtype in (torch.float16, torch.bfloat16):
            real_gradient = real_gradient.float()

        if level == "channel":
            syn_squared_norm = syn_gradient.flatten(1).square().sum(dim=1)
            real_squared_norm = real_gradient.flatten(1).square().sum(dim=1)
        else:
            syn_squared_norm = syn_gradient.square().sum()
            real_squared_norm = real_gradient.square().sum()

        syn_norm = (syn_squared_norm + eps ** 2).sqrt()
        real_norm = (real_squared_norm + eps ** 2).sqrt()
        difference = syn_norm - real_norm
        if mode == "relative":
            difference = difference / real_norm
        elif mode == "logarithmic":
            difference = syn_norm.log() - real_norm.log()

        penalties.append(difference.square().mean())

    if not penalties:
        raise ValueError("Для сопоставления норм нужен хотя бы один многомерный градиент")
    return torch.stack(penalties).mean()


def hybrid_match_loss(
    g_syn,
    g_real,
    alpha=0.1,
    mode="logarithmic",
    level="channel",
    eps=1e-6
):
    if alpha == 0:
        return match_loss(g_syn, g_real)

    g_real = [gradient.detach() for gradient in g_real]
    original_loss = match_loss(g_syn, g_real)
    norm_loss = gradient_norm_loss(g_syn, g_real, mode, level, eps)
    return original_loss + alpha * norm_loss
