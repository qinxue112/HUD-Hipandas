"""Generate the six Dongying simulated observation sets from the authorized source cube."""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat
import torch

from hud import noise_model as noise
from hud.ops import array2tensor, downsample_hsi, setup_seed, tensor2array


ROOT = Path(__file__).resolve().parent
OVERLAP = [23,26,29,34,37,40,43,46,49,52,55,58,61,64,67,70,74,76,79,82,85,88,91,94,97,100,103,106,109,112,115,118]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw', type=Path, help='Authorized Dongying_1_1.mat containing HSI')
    p.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--cases', nargs='+', choices=('g10', 'g30', 'gni', 'mix15', 'mix35', 'mix55'))
    p.add_argument('--patches', nargs='+', choices=[f'{i}_{j}' for i in range(9) for j in range(9)])
    a = p.parse_args()
    candidates = (ROOT / 'data/Dongying_1_1.mat', ROOT.parent / 'data/Dongying_1_1.mat')
    raw = a.raw or next((path for path in candidates if path.is_file()), candidates[0])
    if not raw.is_file():
        p.error(f'Source cube missing: {raw}. See README.md.')
    if a.device.startswith('cuda') and not torch.cuda.is_available():
        p.error('CUDA unavailable')
    torch.set_num_threads(2)
    cube = loadmat(raw, variable_names=['HSI'])['HSI'].astype(np.float32) / 1023.0
    if cube.ndim != 3 or cube.shape[2] != 32 or tuple(length // 256 for length in cube.shape[:2]) != (9, 9):
        p.error(f'Dongying input must support the original 9x9 grid of 256px patches: {cube.shape}')
    w = 9 * 256
    row, col = (length // 2 - w // 2 for length in cube.shape[:2])
    cube = cube[row:row+w, col:col+w]
    srf = loadmat(ROOT / 'data_assets/ikonos_spec_resp.mat')['ikonos_sp'][OVERLAP, 1]
    pan = np.sum(cube * (srf / sum(srf)).reshape(1, 1, 32), axis=-1)
    models = {'g10': noise.AddGauss(10), 'g30': noise.AddGauss(30),
              'gni': noise.AddGaussNoniid(10, 50), 'mix15': noise.AddNoiseComplex(.15),
              'mix35': noise.AddNoiseComplex(.35), 'mix55': noise.AddNoiseComplex(.55)}
    if a.cases:
        models = {name: model for name, model in models.items() if name in a.cases}
    a.data_dir.mkdir(parents=True, exist_ok=True)
    for name in models:
        (a.data_dir / name).mkdir(exist_ok=True)
    for i in range(9):
        for j in range(9):
            if a.patches and f'{i}_{j}' not in a.patches:
                continue
            patch = (slice(i*256, (i+1)*256), slice(j*256, (j+1)*256))
            gt, p = cube[patch], pan[patch]
            lr = tensor2array(downsample_hsi(array2tensor(gt, a.device), 4))
            for case, model in models.items():
                target = a.data_dir / case / f'Dongying_{i}_{j}.mat'
                if target.exists():
                    continue
                setup_seed(i*10+j)
                observed = model(lr.copy().transpose(2,0,1)).transpose(1,2,0)
                arrays = {'I_GT': gt, 'I_PAN': p, 'I_LRHS': lr, 'N_LRHS': observed}
                temp = target.with_suffix('.tmp.mat')
                savemat(temp, {k:(a * 1023).astype(np.uint16) for k,a in arrays.items()}, do_compression=True)
                temp.replace(target)
            print(f'Prepared Dongying_{i}_{j}', flush=True)


if __name__ == '__main__':
    main()
