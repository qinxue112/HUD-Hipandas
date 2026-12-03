"""Run only the six simulated HUD-Hipandas Gaussian-NIE main experiments."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

import numpy as np
from PIL import Image
from scipy.io import loadmat, savemat, whosmat
import torch

from hud.engine import atomic_json, read_input, train
from hud.gaussian import gaussian_proxy
from hud.ops import array2tensor, downsample_hsi, tensor2array


ROOT = Path(__file__).resolve().parent
CONFIGS = json.loads((ROOT / 'main_config.json').read_text(encoding='utf-8'))
GRID = tuple(f'{r}_{c}' for r in range(9) for c in range(9))
METRICS = ('PSNR', 'SSIM', 'SAM', 'ERGAS_legacy')


def sha(path):
    digest = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def smoke_input(root):
    path = root / 'demo_input.mat'
    if not path.is_file():
        y, x, band = np.ogrid[:64, :64, :32]
        gt = np.broadcast_to(.34 + .12 * np.sin(y / 8) + .11 * (x >= 30)
                             + .09 * np.cos((x + y) / 5 + band / 16) + .004 * band,
                             (64, 64, 32)).astype(np.float32)
        lr = tensor2array(downsample_hsi(array2tensor(gt, 'cpu'), 4))
        noise = np.random.default_rng(8888).normal(0, 10 / 255, lr.shape)
        fields = {'N_LRHS': np.clip(lr + noise, 0, 1), 'I_PAN': gt.mean(-1), 'I_GT': gt}
        temp = path.with_suffix('.tmp.mat')
        savemat(temp, {k: (v * 1023).astype(np.uint16) for k, v in fields.items()}, do_compression=True)
        temp.replace(path)
    return path


def write_preview(job, folder):
    arrays = read_input(job)
    output = loadmat(folder / 'reconstruction.mat', variable_names=['output'])['output'] / 1023.0
    bands = [31, 16, 3]
    if 'I_GT' in arrays:
        lo, hi = np.percentile(arrays['I_GT'][..., bands], [1, 99], axis=(0, 1))
    else:
        lo, hi = 0.0, 1.0
    canvas = Image.new('RGB', (output.shape[1] * (5 if 'I_GT' in arrays else 4), output.shape[0]))
    noisy = arrays['N_LRHS']
    panels = [noisy, arrays['I_PAN'], gaussian_proxy(noisy, 1.5, 2), output]
    if 'I_GT' in arrays:
        panels.append(arrays['I_GT'])
    for i, panel in enumerate(panels):
        v = panel if panel.ndim == 2 else (panel[..., bands] - lo) / np.maximum(hi - lo, 1e-6)
        image = Image.fromarray(np.round(np.clip(v, 0, 1) * 255).astype(np.uint8))
        canvas.paste(image.convert('RGB').resize((output.shape[1], output.shape[0]), Image.Resampling.NEAREST),
                     (i * output.shape[1], 0))
    temp = folder / 'comparison.tmp.png'
    canvas.save(temp)
    temp.replace(folder / 'comparison.png')


def save_table(path, rows, fields):
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases', nargs='+', choices=tuple(CONFIGS), help='Default: all six noise cases')
    p.add_argument('--patches', nargs='+', choices=GRID, help='Default: all 81 patches in row-major order')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--data-dir', type=Path, help='Folder containing g10/, g30/, etc.')
    p.add_argument('--output', type=Path)
    p.add_argument('--smoke', action='store_true', help='Run four updates on a small generated sample')
    a = p.parse_args()
    if a.smoke and (a.cases or a.patches or a.data_dir):
        p.error('--smoke generates its own g10 sample')
    if a.device == 'cpu' and not a.smoke:
        p.error('Use CUDA for the formal experiment. CPU is supported for --smoke.')
    device = torch.device(a.device)
    if device.type == 'cuda' and (not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count()):
        p.error(f'{a.device} is unavailable in this Python environment')
    if device.type not in ('cpu', 'cuda'):
        p.error('Use cpu or a CUDA device')
    torch.set_num_threads(2)
    cases = ['g10'] if a.smoke else list(dict.fromkeys(a.cases or CONFIGS))
    patches = ['0_0'] if a.smoke else sorted(set(a.patches or GRID), key=GRID.index)
    output = (a.output or ROOT / 'result' / ('smoke' if a.smoke else 'main')).resolve()
    output.mkdir(parents=True, exist_ok=True)
    exe_source = [Path(__file__), ROOT / 'main_config.json', *sorted((ROOT / 'hud').rglob('*.py'))]
    source_digest = sha256(''.join(sha(path) for path in exe_source).encode()).hexdigest()
    if a.smoke:
        paths = {('g10', '0_0'): smoke_input(output)}
    else:
        candidates = [a.data_dir] if a.data_dir else [ROOT / 'data', ROOT.parent / 'data']
        candidates = [folder.expanduser().resolve() for folder in candidates]
        data_dir = next((folder for folder in candidates if all((folder / case).is_dir() for case in cases)),
                        candidates[-1])
        paths = {(case, patch): data_dir / case / f'Dongying_{patch}.mat' for case in cases for patch in patches}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        p.error('Missing input files. First example: ' + missing[0] + f' ({len(missing)} missing). See README.md.')
    rows = []
    for (case, patch), path in paths.items():
        config = dict(CONFIGS[case])
        if a.smoke:
            config.update(epochs=4, rr_teacher_warmup_epochs=1, rr_prior_ramp_epochs=1,
                          epoch_endpoints=[4], diagnostic_stride=1)
        job = dict(case=case, patch=patch, seed=8888, id=f'{case}/Dongying_{patch}',
                   input=str(path), input_scale=1023., input_sha256=sha(path),
                   source_sha256=source_digest, smoke_only=a.smoke, config=config)
        folder = output / job['id']
        record = folder / 'result.json'
        reconstruction = folder / 'reconstruction.mat'
        try:
            result = json.loads(record.read_text(encoding='utf-8'))
            complete = (result.get('status') == 'complete' and result['job'] == job
                        and ('output', tuple(result['output_shape']), 'uint16') in whosmat(reconstruction))
        except (FileNotFoundError, ValueError, KeyError, OSError):
            complete = False
        if complete:
            print(f'{job["id"]}: reused', flush=True)
        else:
            print(f'{job["id"]}: running {config["epochs"]} epochs', flush=True)
            result = train(job, output, str(device))
        write_preview(job, folder)
        rows.append(dict(case=case, patch=patch, **{k: result['metrics'].get(k) for k in METRICS}))
    save_table(output / 'per_patch.csv', rows, ('case', 'patch', *METRICS))
    summary = []
    for case in cases:
        group = [row for row in rows if row['case'] == case]
        means = {key: fmean(row[key] for row in group) if all(row[key] is not None for row in group) else None
                 for key in METRICS}
        summary.append(dict(case=case, count=len(group), **means))
    save_table(output / 'summary.csv', summary, ('case', 'count', *METRICS))
    print(f'Results: {output}')


if __name__ == '__main__':
    main()
