"""Observation-only Gaussian pseudo-reference for NIE; not a clean reference.

Only spatial axes are filtered. The NIE local standard deviation and loss stay
identical to the archived Jingtian implementation. No noise-category or ground
truth values enter this function.
"""
import math
import numpy as np
from scipy.ndimage import gaussian_filter


def gaussian_proxy(noisy, sigma=1.0, truncate=3.0):
    sigma, truncate = float(sigma), float(truncate)
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError('Gaussian sigma must be finite and positive (LR pixels)')
    if not math.isfinite(truncate) or truncate <= 0:
        raise ValueError('Gaussian truncate must be finite and positive')
    if int(truncate * sigma + .5) < 1:
        raise ValueError('Gaussian kernel radius must be at least one pixel')
    noisy = np.asarray(noisy, dtype=np.float32)
    if noisy.ndim != 3 or not np.isfinite(noisy).all():
        raise ValueError('Expected a finite HWC observation')
    # sigma=0 on the last axis explicitly preserves spectral channels. The
    # long-standing truncate API works in the existing Linux SciPy environment.
    return gaussian_filter(noisy, sigma=(sigma, sigma, 0.0),
                           mode='reflect', truncate=truncate, output=np.float32)

