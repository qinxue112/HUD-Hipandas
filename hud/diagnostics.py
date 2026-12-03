"""Evaluation only: none of these measurements influences model updates."""
import numpy as np
from .frozen.metrics import HSI_metrics

def metrics(gt, pred):
    if gt is None:
        return {}
    gt=np.clip(gt,0,1); pred=np.clip(pred,0,1)
    legacy=dict(zip(('PSNR','SSIM','ERGAS_legacy','SAM'),map(float,HSI_metrics(gt,pred))))
    mse=np.mean((gt.astype(np.float64)-pred)**2,axis=(0,1))
    legacy['PSNR_float']=float(np.mean(-10*np.log10(np.maximum(mse,1e-15))))
    return legacy
