import torch
from torch import nn
from .frozen import model as M

def nparams(*modules):
    return sum(p.numel() for p in {id(p):p for m in modules for p in m.parameters()}.values())

def unique_parameters(modules):
    return list({id(p):p for m in modules for p in m.parameters() if p.requires_grad}.values())

def build(c, bands, device):
    common = dict(hsi_c=bands, pan_c=1, n_feat=128, layerU=2,
                  act=nn.ReLU(True), bias=True, sigmoid_V=True, softmax_U=True)
    net = {
        'nie': M.NoiseNet(bands, feat_channels=64, num_blocks=4, sigma_max=c['sigma_max']).to(device),
        'gdn': M.GDN(rank=int(3/32*bands), use_sigma_v=True, **common).to(device),
        'sr': M.GSRN(rank=int(12/32*bands), use_prior_v=True, prior_channels=bands,
                     use_v_resunet=False, v_resunet_channels=32, v_resunet_scale=.1, **common).to(device),
        'pan': M.PRN(hsi_c=bands,pan_c=1,n_feat=128,layer=5,act=nn.ReLU(True)).to(device),
        'srp': M.ObservableResidualPriorNet(bands, feat_channels=64, num_blocks=4,
            residual_max=c['residual2_scale'], uncertainty_min=c['osrp_uncertainty_min'],
            uncertainty_max=c['osrp_uncertainty_max'], uncertainty_init=c['osrp_uncertainty_init']).to(device),
    }
    return net, {'parameters_total_unique': nparams(*net.values())}
