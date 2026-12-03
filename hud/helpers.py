import numpy as np
import torch
import torch.nn.functional as F
from . import ops as utils
from .frozen.noise_estimation import sigma_log_l1_loss, sigma_l1_loss, sigma_tensor_corr

def noise_sigma(noise_name):
    if noise_name.startswith("g"):
        try:
            return int(noise_name[1:])
        except ValueError:
            return 30
    if noise_name.startswith("mix"):
        return 0.5 * int(noise_name[3:]) + 15
    return 30

def compute_sigma_loss(loss_name, sigma_hat, sigma_gt):
    if loss_name == "log_l1":
        return sigma_log_l1_loss(sigma_hat, sigma_gt)
    if loss_name == "l1":
        return sigma_l1_loss(sigma_hat, sigma_gt)
    raise ValueError("Unsupported sigma loss: %s" % loss_name)

def tensor_stats(x):
    x = x.detach().float()
    return {
        "mean": float(x.mean().cpu()),
        "std": float(x.std(unbiased=False).cpu()),
        "min": float(x.min().cpu()),
        "max": float(x.max().cpu()),
    }

def masked_sign_accuracy(pred, target, threshold=0.01):
    pred = pred.detach().float()
    target = target.detach().float()
    mask = target.abs() > threshold
    if int(mask.sum().cpu()) == 0:
        return float("nan")
    return float((torch.sign(pred[mask]) == torch.sign(target[mask])).float().mean().cpu())

def sign_mask_fraction(target, threshold=0.01):
    target = target.detach().float()
    return float((target.abs() > threshold).float().mean().cpu())

def abs_mean_ratio(pred, target, eps=1e-12):
    pred_abs = pred.detach().float().abs().mean()
    target_abs = target.detach().float().abs().mean()
    return float((pred_abs / (target_abs + eps)).cpu())

def saturation_ratio(x, scale, ratio=0.98):
    if scale <= 0:
        return float("nan")
    return float((x.detach().float().abs() >= scale * ratio).float().mean().cpu())

def matched_low_high(x, ratio):
    """Split a tensor with the same degradation operators used by Hipandas."""
    low = utils.imresize(utils.downsample_hsi(x, ratio), ratio)
    if low.shape[-2:] != x.shape[-2:]:
        low = F.interpolate(low, size=x.shape[-2:], mode="bicubic", align_corners=True)
    return low, x - low

def pan_low_high(pan_hr, pan_lr, ratio):
    """Use the PAN resize path already used to construct the GDN guidance."""
    low = utils.imresize(pan_lr, ratio)
    if low.shape[-2:] != pan_hr.shape[-2:]:
        low = F.interpolate(low, size=pan_hr.shape[-2:], mode="bicubic", align_corners=True)
    return low, pan_hr - low

def normalized_pan_carrier(pan_high, eps=1e-6):
    """Match the fixed PAN carrier used inside ObservableResidualPriorNet."""
    pan_rms = torch.sqrt(torch.mean(pan_high * pan_high, dim=(-2, -1), keepdim=True) + eps)
    return torch.tanh(pan_high / (pan_rms + eps))

def pan_rms_transfer_gain(native_pan_high, rr_pan_high, eps=1e-12):
    """Transfer RR amplitudes without discarding the PAN scale-space energy change."""
    native_rms = torch.sqrt(
        torch.mean(native_pan_high * native_pan_high, dim=(-2, -1), keepdim=True) + eps
    )
    rr_rms = torch.sqrt(
        torch.mean(rr_pan_high * rr_pan_high, dim=(-2, -1), keepdim=True) + eps
    )
    return torch.clamp(native_rms / (rr_rms + eps), 0.0, 1.0).detach()

def cosine_activation_ramp(epoch, start_epoch, ramp_epochs):
    """Return a smooth zero-to-one activation after a completed warmup."""
    if epoch < start_epoch:
        return 0.0
    if ramp_epochs <= 0:
        return 1.0
    progress = min(max((epoch - start_epoch + 1) / float(ramp_epochs), 0.0), 1.0)
    return float(0.5 * (1.0 - np.cos(np.pi * progress)))

def scale_gradient(x, scale):
    """Keep the forward value unchanged while scaling only its backward gradient."""
    return x.detach() + float(scale) * (x - x.detach())

def reduced_residual_reliability(pred, target, eps=1e-12):
    """Calibrate native prior strength from observable reduced-scale fit quality."""
    with torch.no_grad():
        corr = torch.clamp(sigma_tensor_corr(pred, target), 0.0, 1.0)
        target_abs = target.detach().float().abs().mean()
        nmae = torch.mean(torch.abs(pred.detach().float() - target.detach().float())) / (
            target_abs + eps
        )
        fit_fraction = torch.clamp(1.0 - nmae, 0.0, 1.0)
        gain = torch.clamp(corr * fit_fraction, 0.0, 1.0)
    return gain.detach(), float(corr.cpu()), float(nmae.cpu())

def heteroscedastic_laplace_loss(mean, uncertainty, target, eps=1e-6):
    if mean.shape != target.shape or uncertainty.shape != target.shape:
        raise ValueError("OSRP mean, uncertainty and target must have the same shape")
    scale = torch.clamp(uncertainty, min=eps)
    return torch.mean(torch.abs(target - mean) / scale + torch.log(scale))

def empirical_bayes_confidence(mean, uncertainty, eps=1e-12):
    """Shrink uncertain residuals using their predicted band-wise signal energy."""
    signal_var = torch.mean(mean * mean, dim=(-2, -1), keepdim=True)
    noise_var = uncertainty * uncertainty
    return torch.clamp(signal_var / (signal_var + noise_var + eps), 0.0, 1.0)
