# Global Colour Modulation for Lightweight Underwater Image Enhancement on Edge Devices: code and trained weights

Code, trained weights, data splits and training logs of the manuscript "Global Colour Modulation for Lightweight Underwater Image Enhancement on Edge Devices" (Zhiqiang Chen, Zhi Zeng, Zhichun Fan, Jianfeng Huang, Zirui Han and
Jiaqing Wang; Huizhou University and Shanghai Jiao Tong University). Project page: https://panzerjagerwang.github.io/GCM-UIE/

## Description

Global colour modulation (GCM) gives a lightweight underwater enhancement network the colour cast of the whole image. It
maps the channel means and standard deviations of the input and the channel means of the first feature map with a
two-layer perceptron to a scale and a shift of each feature channel (about six thousand parameters) and leaves the image
unchanged. The repository also contains the baselines of the manuscript: wavelet-domain physical compensation (WPC), a
front end of 6,203 parameters that inverts a simplified underwater image formation model in the Haar approximation
band, a learned colour correction with the same estimator and no physical form, a global colour correction, a generic
convolutional front end, a grey-world white balance, and a learned condition network in the style of CSRNet.

Results (PSNR in dB on the paired test sets, mean over the released seeds, 40 epochs):

| Configuration | UIEB | EUVP | LSUI |
|---|---|---|---|
| Shallow-UWNet alone | 18.81 | 24.16 | 22.16 |
| Shallow-UWNet + WPC | 19.53 | 23.69 | 22.25 |
| Shallow-UWNet + learned colour correction | 19.63 | 23.46 | 22.47 |
| Shallow-UWNet + GCM | 20.48 | 24.47 | 23.73 |
| UWCNN alone | 18.67 | 23.60 | 21.69 |
| UWCNN + WPC | 19.27 | 23.14 | 21.84 |
| UWCNN + learned colour correction | 19.57 | 22.95 | 22.10 |
| UWCNN + GCM | 20.33 | 23.71 | 23.28 |
| Hybrid network alone | 22.22 | 23.67 | 24.04 |
| Hybrid network + WPC | 22.01 | 23.75 | 23.76 |

GCM raised the PSNR of both lightweight networks on all three test sets, and by about 1.4 dB on 1,548 unseen LSUI pairs.
WPC and the learned colour correction raised fidelity on UIEB, whose images have the strongest red attenuation, and
lowered it on EUVP. See the manuscript and the project page for the statistics, the controls and the limitations.

## Dataset Information

The networks were trained and tested on the benchmark compilation of Guo et al.
(https://www.kaggle.com/datasets/xuhangc/underwaterbenchmarkdataset), which draws paired images from UIEB, EUVP and
LSUI. The unseen test pairs come from the original LSUI release. No dataset image is redistributed here, apart from three
example test images on the project page; obtain the data from the original sources and respect their terms (UIEB:
non-commercial academic use; LSUI: academic use; EUVP: partly derived from ImageNet, non-commercial research).

| Item | Content | Count |
|---|---|---|
| `splits/split_dev_rel.json` | Relative paths of the training, validation and test pairs in the compilation | 5040 training, 480 validation, 90 UIEB + 200 EUVP + 200 LSUI test pairs |
| `splits/fresh_lsui_ids.json` | Ids of the unseen LSUI test pairs and of the excluded near-duplicates | 1548 unseen pairs, 2731 excluded of 4279 |
| `splits/fresh_lsui_split.json` | Summary of the near-duplicate search | 1 file |
| `splits/fresh_lsui_prediction.md` | Predictions written before the evaluation on the unseen pairs | 1 file |
| `training_logs/<run>.jsonl` | Per-epoch training loss and validation scores of every run of the manuscript | 300 runs |
| `training_logs/<run>.meta.json` | Arguments, parameter count, GPU and PyTorch version of each run | 300 runs |
| `weights/<config>_s<seed>.pth` | Trained checkpoints (configuration name and state dict) | 35 files |

Released weights:

| File | Configuration (seeds) |
|---|---|
| `weights/suw_no_detail_s{0,1,2,3,4}.pth` | Shallow-UWNet + WPC (seeds 0, 1, 2, 3, 4) |
| `weights/uw_detail_none_s{0,1,2,3,4}.pth` | UWCNN + WPC (seeds 0, 1, 2, 3, 4) |
| `weights/hyb_detail_none_s{0,1,2,3,4}.pth` | Hybrid network + WPC (seeds 0, 1, 2, 3, 4) |
| `weights/suw_affine_none_s{0,1,2,3,4}.pth` | Shallow-UWNet + learned colour correction (seeds 0, 1, 2, 3, 4) |
| `weights/uw_affine_none_s{0,1,2,3,4}.pth` | UWCNN + learned colour correction (seeds 0, 1, 2, 3, 4) |
| `weights/suw_film_s{0,1,2,3,4}.pth` | Shallow-UWNet + GCM (seeds 0, 1, 2, 3, 4) |
| `weights/uw_film_s{0,1,2,3,4}.pth` | UWCNN + GCM (seeds 0, 1, 2, 3, 4) |

## Code Information

| File | Purpose |
|---|---|
| `code/model.py` | GCM, the front ends (WPC, colour corrections, generic front end) and the restoration networks; `CONFIGS` lists every configuration |
| `code/physics.py` | Haar transform and the underwater image formation model used by WPC |
| `code/enhance.py` | Inference on an image or a folder with a released checkpoint |
| `code/cache.py` | Resizes the images of a split to 256 x 256 pixels and stores them as arrays |
| `code/cache_all.py` | Caches all training pairs and the unpaired test images (called by make_cache_from_rel.py) |
| `code/make_cache_from_rel.py` | Builds the caches from the dataset folder and splits/split_dev_rel.json |
| `code/fresh_lsui.py` | Builds the 1,548 unseen LSUI test pairs by removing near-duplicates of benchmark images |
| `code/train.py` | Trains one configuration with one seed (40 epochs, 128 x 128 crops, AdamW, cosine schedule) |
| `code/eval_test.py` | Evaluates trained runs on the UIEB, EUVP and LSUI test sets (PSNR, SSIM, LPIPS) |
| `code/eval_fresh.py` | Evaluates trained runs on the unseen LSUI pairs (PSNR, SSIM) |
| `code/seedstats.py` | Seed-level paired test with seeds and images as crossed random factors |
| `code/aggregate.py` | Means over seeds, paired differences and Holm-corrected p values for a group of runs |
| `code/timing.py` | Inference latency on a desktop GPU or CPU |
| `code/export_onnx.py` | ONNX export of the timed configurations for TensorRT on the Jetson Orin NX |
| `code/requirements.txt` | Python packages |

Configuration names in the code: `*_backbone` network alone; `*_film` GCM; `*_filmimg` GCM from image statistics only;
`*_shift` GCM with a shift only; `*_inmod6` the same statistics applied to the image; `*_cond` learned condition
network; `suw_no_detail` and `*_detail_none` WPC; `*_affine_none` learned colour correction; `*_gaffine` global colour
correction; `*_generic` generic front end; `*_gw` grey-world white balance; `*_wpc_film` WPC with GCM. Prefixes: `suw`
Shallow-UWNet, `uw` UWCNN, `un` compact U-Net, `fa` FA+Net, `hyb` and no prefix the prior-guided hybrid network.

## Usage Instructions

Inference with a released checkpoint:

```bash
pip install -r code/requirements.txt
cd code
python enhance.py --weights ../weights/suw_film_s0.pth --input /path/to/images --output enhanced
```

Images are resized to 256 x 256 pixels as in the evaluation; `--keep-size` keeps the original size. With the WPC weights
(`suw_no_detail_*`, `*_detail_none_*`), `--save-j0` also saves the compensated image of the front end.

Reproducing a training run (here Shallow-UWNet with GCM, seed 0) and its evaluation:

```bash
cd code
# 1. cache the compilation at 256 x 256 (DATA is the unpacked Kaggle folder with train/ and test/)
python make_cache_from_rel.py DATA ../splits/split_dev_rel.json ../cache
# 2. train for 40 epochs (the other configurations change --config and --seed)
python train.py --config suw_film --seed 0 --epochs 40 --bf16 --cuda_graph --val_every 5 --workers 4 --cache ../cache --out ../runs/main/suw_film_s0
# 3. evaluate on the three test sets, then summarize the seeds of a group of runs
python eval_test.py ../cache ../runs/main/suw_film_s0
python aggregate.py ../runs/main suw
```

The unseen LSUI pairs are cached with `python fresh_lsui.py LSUI_DIR DATA ../cache fresh_report.json` and evaluated with
`python eval_fresh.py ../cache RUN_DIR`. The hybrid network (`hyb_detail_none_*`) needs the code of Guo et al. (MIT
licence): clone https://github.com/CXH-Research/GuidedHybSensUIR into the repository root, next to `code/`, as
`GuidedHybSensUIR`.

## Requirements

- Python 3.10 or later; the runs of the manuscript used Python 3.12, PyTorch 2.15 with CUDA 13.2, torchvision 0.29,
  torchmetrics 1.9, OpenCV 5.0, NumPy 2.5 and SciPy 1.18 on Ubuntu 24.04.
- Training: an NVIDIA GPU (the manuscript used a GeForce RTX 5070 and an RTX 4070 Ti SUPER); one 40-epoch run of
  Shallow-UWNet with GCM took about 17 minutes on the RTX 5070.
- Inference runs on a CPU or a GPU; `enhance.py` needs only PyTorch, OpenCV and NumPy.

## Methodology

1. Data: the benchmark compilation was split by `splits/split_dev_rel.json`; every image was resized to 256 x 256 pixels
   by bilinear interpolation and scaled to the range 0 to 1, without further normalization.
2. Training: random 128 x 128 crops with flips, rotations by multiples of 90 degrees and transposition; AdamW with a
   learning rate decayed from 2e-4 to 1e-6 by a cosine schedule, batch size 16, 40 epochs; loss: smooth L1 + 0.3 (1 - SSIM) + 0.7 LPIPS. The
   checkpoint of the last epoch is evaluated; the validation split is only monitored.
3. Seeds: three or five seeds per configuration; the seed fixes the initialization, the sample order and the crops.
4. Evaluation: PSNR, SSIM and LPIPS (AlexNet) in RGB on the paired test sets; paired differences between configurations
   are tested at the seed level with seeds and test images as crossed random factors, and the p values of the three test
   sets are Holm-corrected (`seedstats.py`, `aggregate.py`).
5. Timing: median GPU compute time on a desktop GPU and, after ONNX export, with TensorRT in FP16 on a Jetson Orin NX.

## Citations

If you use this code or these weights, please cite the manuscript (under review) and this repository (`CITATION.cff`):

Z. Chen, Z. Zeng, Z. Fan, J. Huang, and Z. Han, "Global Colour Modulation for Lightweight Underwater Image Enhancement on Edge Devices," manuscript under review, 2026.
Code: https://github.com/panzerjagerWang/GCM-UIE, archived on Zenodo: https://doi.org/10.5281/zenodo.25011690.

The networks Shallow-UWNet (Naik et al., AAAI 2021), UWCNN (Li et al., Pattern Recognition 2020), FA+Net (Jiang et al.,
2023) and the prior-guided hybrid network (Guo et al., IEEE TCSVT 2025) were re-implemented or used as described in the
manuscript; see `THIRD_PARTY_NOTICES.md`.

## License & Contribution Guidelines

- Code: MIT licence (`LICENSE`).
- Weights: Creative Commons Attribution-NonCommercial 4.0 International (`WEIGHTS_LICENSE.md`), because the training
  data are licensed for non-commercial academic use only.
- Questions and bug reports are welcome as GitHub issues; contributions as pull requests that keep the released
  checkpoints and the results of the manuscript reproducible.
