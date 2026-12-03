# HUD-Hipandas

Official implementation of **Hierarchical Uncertainty Decomposition for Single-Stage
PAN-Guided Hyperspectral Image Denoising and Super-Resolution** (AAAI 2027).

HUD-Hipandas estimates observation-level noise intensity and predicts a signed
reconstruction residual with uncertainty. The two priors guide joint denoising
and super-resolution with a registered high-resolution panchromatic image.

## Setup

Install [PyTorch](https://pytorch.org/get-started/locally/) for your device and
then run:

```bash
python -m pip install -r requirements.txt
python setup_upstream.py
```

The setup script retrieves the pinned Hipandas dependencies from their original
repository. For offline setup, pass --checkout PATH to a local checkout of
revision 7daede585c918496f1b6e3361b331c5f9c02592d.

## Run

Use the built-in synthetic 32-band input to check the pipeline:

```bash
python main.py --smoke --device cpu
```

For the simulated Dongying experiments, place the prepared noise-case directories
under data/ or provide their parent directory with --data-dir. To generate
the input patches from a separately obtained source scene:

```bash
python prepare_data.py --raw /path/to/Dongying_1_1.mat
python main.py --device cuda:0 --cases g30 mix55 --patches 4_4
python main.py --device cuda:0
```

The six settings are g10, g30, gni, mix15, mix35, and mix55. Each patch is
optimized independently from random initialization. The reported method uses
neither a shared pretrained checkpoint nor external training data. The default
method reproduces the 7 × 7, sigma 1.5, per-band Gaussian proxy for noise-intensity
estimation. Restored images, patch metrics, and aggregate CSVs are written under
result/. The smoke run is only an execution check.

## Citation

If you use HUD-Hipandas in your research, please cite:

```bibtex
@inproceedings{zhang2027hudhipandas,
  title     = {Hierarchical Uncertainty Decomposition for Single-Stage {PAN}-Guided Hyperspectral Image Denoising and Super-Resolution},
  author    = {Zhang, Fangzhou and Cao, Yue and Zhang, Liguo and Li, Sizhao and Zhang, Yu and Zhou, Wei and Chen, Zhenghao},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  url       = {https://github.com/qinxue112/HUD-Hipandas}
}
```
