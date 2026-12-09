import math

import torch


def group_advantages(rewards, group_size, epsilon):
    groups = rewards.to(torch.float32).reshape(-1, group_size)
    centered = groups - groups.mean(dim=1, keepdim=True)
    scale = groups.std(dim=1, correction=0, keepdim=True) + epsilon
    return (centered / scale).flatten()


def select_mask(arm, old, fraction, generator, *, entropy=None, anchor=None):
    # Inputs have already been flattened in rollout order and contain only valid tokens.
    if old.ndim != 1 or old.numel() == 0 or not 0 < fraction <= 1:
        raise ValueError("Expected a nonempty vector of valid log-probs and a valid fraction")
    size = old.numel()
    if arm == "ALL":
        return torch.ones(size, dtype=torch.bool)
    k = max(1, math.floor(fraction * size))
    permutation = torch.randperm(size, generator=generator)
    if arm == "RAND":
        indices = permutation[:k]
    else:
        if arm == "ENT":
            scores = entropy
        elif arm == "LOWP":
            scores = -old
        elif arm in {"BASE", "LAG", "POS", "NEG"} and anchor is not None:
            difference = old - anchor
            scores = {"POS": difference, "NEG": -difference}.get(arm)
            if scores is None:
                scores = difference.abs()
        else:
            raise ValueError(f"Unknown arm or missing anchor: {arm}")
        if scores is None or scores.shape != old.shape or not torch.isfinite(scores).all():
            raise ValueError(f"Invalid score vector for {arm}")
        ranking = torch.argsort(scores[permutation], descending=True, stable=True)
        indices = permutation[ranking[:k]]
    mask = torch.zeros(size, dtype=torch.bool)
    mask[indices] = True
    return mask


def select_direction(absolute_mask, difference, advantages, generator, *, align=True):
    """Rerank within each nonzero-advantage stratum at the LAG mask's quota."""
    mask = absolute_mask & (advantages == 0)
    permutation = torch.randperm(advantages.numel(), generator=generator)
    scores = advantages.sign() * difference
    if not align:
        scores = -scores
    for group in (advantages > 0, advantages < 0):
        count = int((absolute_mask & group).sum())
        candidates = permutation[group[permutation]]
        ranking = torch.argsort(scores[candidates], descending=True, stable=True)
        mask[candidates[ranking[:count]]] = True
    return mask


def grpo_loss(actor, old, advantages, selected, denominator, epsilon):
    ratio = (actor - old.detach()).exp()
    weighted = ratio * advantages.detach()
    clipped = ratio.clamp(1 - epsilon, 1 + epsilon) * advantages.detach()
    return -torch.minimum(weighted, clipped)[selected].sum() / denominator
