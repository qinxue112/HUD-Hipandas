"""Image-specific Gaussian-NIE HUD-Hipandas training loop."""
import json
import os
import platform
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import kornia as K
from scipy.io import loadmat, savemat
from . import ops as U, helpers as H
from .models import build, unique_parameters
from .frozen.noise_estimation import local_std_map
from .diagnostics import metrics
from .gaussian import gaussian_proxy

def atomic_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    def clean(v):
        if isinstance(v,dict): return {k:clean(x) for k,x in v.items()}
        if isinstance(v,(list,tuple)): return [clean(x) for x in v]
        if isinstance(v,(np.integer,np.floating)): v=v.item()
        if isinstance(v,float) and not np.isfinite(v): return None
        return v
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(temp,path)

def read_input(job):
    data=loadmat(job['input']); scale=float(job['input_scale'])
    if scale<=0: raise ValueError('input_scale must be positive')
    arrays={k:np.asarray(data[k],dtype=np.float32)/scale for k in ('N_LRHS','I_PAN','I_GT') if k in data}
    for k in ('N_LRHS','I_PAN'):
        if k not in arrays: raise ValueError(f'Missing {k} in {job["input"]}')
    n=arrays['N_LRHS']; p=arrays['I_PAN'].squeeze()
    if n.ndim!=3 or p.ndim!=2 or n.shape[2]!=32:
        raise ValueError('Expected HWC HSI (32 Dongying bands) and HW PAN')
    r=job['config']['ratio']
    if p.shape!=(n.shape[0]*r,n.shape[1]*r): raise ValueError('PAN and HSI ratio mismatch')
    for k,a in arrays.items():
        if not np.isfinite(a).all() or a.min() < -1e-5 or a.max()>1.00001:
            raise ValueError(f'{k} must be finite and normalized to [0,1]; check input_scale')
    if 'I_GT' in arrays and arrays['I_GT'].shape!=(*p.shape,n.shape[-1]):
        raise ValueError('I_GT dimensions do not match reconstructed HSI')
    arrays['I_PAN']=p
    arrays['wavelengths']=np.asarray(data['Wavelengths']).reshape(-1) if 'Wavelengths' in data else None
    if 'wavelength_mode' in data and 'surrogate' in str(data['wavelength_mode']):
        arrays['wavelengths']=None
    if arrays['wavelengths'] is not None and len(arrays['wavelengths'])!=n.shape[-1]:
        raise ValueError('Wavelength count does not match bands')
    return arrays

def synchronize(device):
    if str(device).startswith('cuda'): torch.cuda.synchronize(device)

def train(job, output_root, device='cuda:0'):
    c=dict(job['config'])
    if str(device).startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; use --device cpu only for a smoke test')
    if str(device).startswith('cuda'): torch.cuda.set_device(torch.device(device))
    out=Path(output_root)/job['id']; out.mkdir(parents=True,exist_ok=True)
    start_all=time.perf_counter(); arrays=read_input(job); r=c['ratio']
    torch.backends.cudnn.enabled=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    U.setup_seed(c['seed'])
    x=U.array2tensor(arrays['N_LRHS'],device)
    pan=U.array2tensor(arrays['I_PAN'][...,None],device); pan_lr=U.imresize(pan,1/r)
    proxy = gaussian_proxy(arrays['N_LRHS'], c['nie_gaussian_sigma'], c['nie_gaussian_truncate'])
    sigma_target = local_std_map(x, U.array2tensor(proxy, device), kernel_size=c['sigma_kernel_size'])
    net, capacity = build(c, x.shape[1], device)
    params = unique_parameters([net[k] for k in ('nie','gdn','sr','pan','srp')])
    capacity['parameters_optimized_unique']=sum(p.numel() for p in params)
    optimizer=torch.optim.Adam(params,lr=c['lr'])
    for m in net.values(): m.train()
    l1=nn.L1Loss(); mse=nn.MSELoss()
    _,pan_high=H.pan_low_high(pan,pan_lr,r); pan_high=pan_high.detach()
    _,rr_pan_high=H.pan_low_high(pan_lr,U.imresize(pan_lr,1/r),r); rr_pan_high=rr_pan_high.detach()
    gain=H.pan_rms_transfer_gain(pan_high,rr_pan_high)
    teacher=sigma_ema=None; output=None; history=[]; endpoints=[]
    train_seconds=0.; diagnostic_seconds=0.; phase_seconds={}
    if str(device).startswith('cuda'):
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(c['epochs']):
        synchronize(device); tick=time.perf_counter()
        optimizer.zero_grad()
        sig_hat = net['nie'](x)
        sig_cond = c['alpha_gdn'] * torch.clamp((sig_hat / c['sigma_max']).detach(), 0, 1)
        loss_nie = H.compute_sigma_loss(c['sigma_loss'], sig_hat, sigma_target)
        loss_srp = torch.zeros((), device=device)
        noisy = (x + torch.randn_like(x) * c['reg_sigma']).clip(0, 1)
        lr, _, _ = net['gdn'](noisy, pan_lr, sigma_hat=sig_cond)
        ushs = U.imresize(lr, r)
        s_low,_=H.matched_low_high(ushs.detach(),r)
        active=epoch>=c['rr_teacher_warmup_epochs']
        if active:
            if teacher is None:
                teacher=lr.detach().clone(); sigma_ema=sig_cond.detach().clone()
            else:
                decay=c['rr_teacher_ema_decay']
                teacher=(teacher*decay+lr.detach()*(1-decay)).detach()
                sigma_ema=(sigma_ema*decay+sig_cond.detach()*(1-decay)).detach()
            rr_teacher=teacher; rr_sigma=sigma_ema
        else:
            rr_teacher=lr.detach(); rr_sigma=sig_cond.detach()
        rr_low,rr_raw=H.matched_low_high(rr_teacher,r)
        rr_target=rr_raw.detach().clamp(-c['residual2_scale'],c['residual2_scale'])
        sigma_hr=F.interpolate(rr_sigma,size=ushs.shape[-2:],mode='bilinear',align_corners=False).clamp(0,1)
        if active:
            rr_mean,rr_b,_,_=net['srp'](rr_low.detach(),rr_pan_high,rr_sigma)
            _,rr_hf=H.matched_low_high(rr_mean,r)
            rr_hat=c['residual2_scale']*torch.tanh(rr_hf/c['residual2_scale'])
            loss_srp=H.heteroscedastic_laplace_loss(rr_hat,rr_b,rr_target)
            native_mean,native_b_unscaled,_,_=net['srp'](s_low.detach(),pan_high,sigma_hr.detach())
            _,native_hf=H.matched_low_high(native_mean,r)
            native_hat=gain*(c['residual2_scale']*torch.tanh(native_hf/c['residual2_scale']))
            native_b=gain*native_b_unscaled
            confidence=H.empirical_bayes_confidence(native_hat,native_b)
        else:
            rr_hat=torch.zeros_like(rr_target); rr_b=torch.full_like(rr_target,c['osrp_uncertainty_init'])
            native_hat=torch.zeros_like(ushs); native_b=gain*torch.full_like(ushs,c['osrp_uncertainty_init'])
            confidence=torch.zeros_like(ushs)
        ramp=H.cosine_activation_ramp(epoch,c['rr_teacher_warmup_epochs'],c['rr_prior_ramp_epochs'])
        prior=c['alpha_gsrn']*torch.clamp(ramp*confidence*native_hat/c['residual2_scale'],-1,1)
        prior=H.scale_gradient(prior,c['rr_task_grad_scale'])
        hr,_,_=net['sr'](ushs,pan,prior_map=prior)
        task = l1(lr, x) + mse(lr, U.downsample_hsi(hr, r))
        task = task + l1(K.filters.sobel(net['pan'](hr)), K.filters.sobel(pan))
        task = task + l1(K.filters.sobel(net['pan'](lr)), K.filters.sobel(pan_lr))
        loss = task + c['lambda_sigma1'] * loss_nie + c['lambda_residual2'] * loss_srp
        if not torch.isfinite(loss): raise FloatingPointError(f'Nonfinite loss at epoch {epoch+1}')
        loss.backward(); optimizer.step()
        if c['empty_cache'] and str(device).startswith('cuda'): torch.cuda.empty_cache()
        raw=U.tensor2array(hr,clip=True)
        output = raw.copy() if output is None else c['smooth_coef'] * output + (1 - c['smooth_coef']) * raw
        synchronize(device); elapsed=time.perf_counter()-tick
        train_seconds+=elapsed
        phase='warmup' if epoch<c['rr_teacher_warmup_epochs'] else 'joint_active'
        phase_seconds[phase]=phase_seconds.get(phase,0.)+elapsed
        # Everything below is detached evaluation; not a source of gradients or selection.
        dt=time.perf_counter()
        diagnostic=(epoch+1)%c['diagnostic_stride']==0 or epoch+1 in c['epoch_endpoints'] or epoch+1==c['epochs']
        if diagnostic:
            row={'epoch':epoch+1,'phase':phase,'train_seconds_cumulative':train_seconds,
                 'loss':float(loss.detach().cpu()),'task_loss':float(task.detach().cpu()),
                 'nie_loss':float(loss_nie.detach().cpu()),'srp_loss':float(loss_srp.detach().cpu())}
            if output is not None:
                quantized=(1023*np.clip(output,0,1)).astype('uint16').astype('float32')/1023
                row.update(metrics(arrays.get('I_GT'),quantized))
            history.append(row)
            print(f"[{job['id']}] {epoch+1}/{c['epochs']} loss={row['loss']:.6f}",flush=True)
            atomic_json(out/'progress.json',{'job':job['id'],'epoch':epoch+1,'total':c['epochs'],'updated_unix':time.time()})
        if epoch+1 in c['epoch_endpoints'] and output is not None:
            endpoints.append({'epoch':epoch+1,'metrics':metrics(arrays.get('I_GT'),
                             (1023*np.clip(output,0,1)).astype('uint16').astype('float32')/1023),
                              'train_seconds':train_seconds})
        diagnostic_seconds+=time.perf_counter()-dt
    synchronize(device)
    timing={'optimization_seconds':train_seconds,'diagnostic_seconds':diagnostic_seconds,
            'phases_seconds':phase_seconds,'seconds_per_update':train_seconds/c['epochs'],
            'peak_allocated_bytes':torch.cuda.max_memory_allocated(device) if str(device).startswith('cuda') else None,
            'peak_reserved_bytes':torch.cuda.max_memory_reserved(device) if str(device).startswith('cuda') else None,
            'device':str(device),'gpu_name':torch.cuda.get_device_name(device) if str(device).startswith('cuda') else None,
            'torch':torch.__version__,'cuda':torch.version.cuda,'python':platform.python_version(),
            'note':'Optimization includes output EMA and original cache clearing; evaluation/I/O reported separately.'}
    capacity['nondivisible_rr_alignment']=bool(x.shape[-2]%r or x.shape[-1]%r)
    output_u16=(1023*np.clip(output,0,1)).astype('uint16')
    savemat(out/'reconstruction.mat',{'output':output_u16,'seed':c['seed'],'epochs':c['epochs']},do_compression=True)
    prediction=output_u16.astype('float32')/1023
    result={'job':job,'output_shape':list(output_u16.shape),'capacity':capacity,'timing':timing,'metrics':metrics(arrays.get('I_GT'),prediction),
            'raw_final_metrics':metrics(arrays.get('I_GT'),(1023*raw).astype('uint16').astype('float32')/1023),
            'epoch_endpoints':endpoints,'training_history':history}
    timing['total_job_seconds']=time.perf_counter()-start_all
    result['status']='complete'
    atomic_json(out/'result.json',result)
    return result
