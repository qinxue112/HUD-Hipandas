# -*- coding: utf-8 -*-
"""Noise-strength helpers for the NoiseNet conditioned GDN experiment."""

import torch
import torch.nn.functional as F


def local_std_map(noisy, clean, kernel_size=7, eps=1e-12):
    """Build Sigma_gt = local std(noisy - clean), independently per band."""
    if noisy.shape != clean.shape:
        raise ValueError("noisy and clean must have the same shape")
    if kernel_size % 2 != 1:
        raise ValueError("kernel_size must be odd")

    residual = noisy - clean
    padding = kernel_size // 2
    mean = F.avg_pool2d(residual, kernel_size=kernel_size, stride=1, padding=padding)
    mean_sq = F.avg_pool2d(residual * residual, kernel_size=kernel_size, stride=1, padding=padding)
    var = torch.clamp(mean_sq - mean * mean, min=0.0)
    return torch.sqrt(var + eps)


def sigma_log_l1_loss(sigma_hat, sigma_gt, eps=1e-6):
    return torch.mean(torch.abs(torch.log(sigma_hat + eps) - torch.log(sigma_gt + eps)))


def sigma_l1_loss(sigma_hat, sigma_gt):
    return torch.mean(torch.abs(sigma_hat - sigma_gt))


def sigma_tensor_corr(sigma_hat, sigma_gt, eps=1e-12):
    x = sigma_hat.detach().float().reshape(-1)
    y = sigma_gt.detach().float().reshape(-1)
    x = x - x.mean()
    y = y - y.mean()
    denom = torch.sqrt(torch.sum(x * x) * torch.sum(y * y) + eps)
    return torch.sum(x * y) / denom
