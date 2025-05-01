import torch
import torch.nn.functional as F


def focal_loss(inputs, targets, alpha=1.0, gamma=2.0, reduction='mean'):
    ce_loss = F.cross_entropy(inputs, targets, reduction='none')
    pt = torch.exp(-ce_loss)
    focal = alpha * ((1 - pt) ** gamma) * ce_loss

    if reduction == 'mean':
        return focal.mean()
    elif reduction == 'sum':
        return focal.sum()
    return focal
