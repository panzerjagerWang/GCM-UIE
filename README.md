---
license: cc-by-nc-4.0
library_name: pytorch
pipeline_tag: image-to-image
tags:
- underwater-image-enhancement
- image-restoration
- feature-modulation
---

# GCM: global colour modulation for lightweight underwater image enhancement

Code and trained weights of the manuscript "Global Colour Modulation for Lightweight Underwater Image Enhancement on Edge Devices" (Zhiqiang Chen, Zhi Zeng, Zhichun Fan, Jianfeng Huang and Zirui Han; Huizhou University).

Project page: https://panzerjagerwang.github.io/GCM-UIE/

Global colour modulation (GCM) gives a lightweight enhancement network the colour cast of the whole image. It maps the
channel means and standard deviations of the input and the channel means of the first feature map with a two-layer
perceptron to a scale and a shift of each feature channel (about six thousand parameters) and leaves the image unchanged.
The repository also contains the baselines of the manuscript: wavelet-domain physical compensation (WPC), a front end of
6,203 parameters that inverts a simplified underwater image formation model in the Haar approximation band, and a
learned colour correction with the same estimator and no physical form. The range map of WPC acts as a correction map
and should not be used as a depth estimate.

## Files

| File | Content |
|---|---|
| `weights/suw_no_detail_s{0,1,2,3,4}.pth` | Shallow-UWNet + WPC (seeds 0, 1, 2, 3, 4) |
| `weights/uw_detail_none_s{0,1,2,3,4}.pth` | UWCNN + WPC (seeds 0, 1, 2, 3, 4) |
| `weights/hyb_detail_none_s{0,1,2,3,4}.pth` | Hybrid network + WPC (seeds 0, 1, 2, 3, 4) |
| `weights/suw_affine_none_s{0,1,2,3,4}.pth` | Shallow-UWNet + learned colour correction (seeds 0, 1, 2, 3, 4) |
| `weights/uw_affine_none_s{0,1,2,3,4}.pth` | UWCNN + learned colour correction (seeds 0, 1, 2, 3, 4) |
| `weights/suw_film_s{0,1,2,3,4}.pth` | Shallow-UWNet + GCM (seeds 0, 1, 2, 3, 4) |
| `weights/uw_film_s{0,1,2,3,4}.pth` | UWCNN + GCM (seeds 0, 1, 2, 3, 4) |
| `code/model.py`, `code/physics.py` | GCM, the front ends, and the lightweight restoration networks |
| `code/enhance.py` | Inference on an image or a folder |
| `splits/split_dev_rel.json` | File names of the training and validation split (no images) |
| `splits/fresh_lsui_ids.json` | Ids of the 1,548 fresh LSUI test pairs and of the 2,731 excluded near-duplicate pairs (no images) |
| `splits/fresh_lsui_split.json` | Summary of the near-duplicate search |
| `splits/fresh_lsui_prediction.md` | Predictions recorded before the evaluation on the fresh pairs |
| `training_logs/*.jsonl` | Per-epoch training and validation logs of every run of the paper |
| `SHA256SUMS.txt` | Checksums of all files |

## Use

```bash
pip install -r code/requirements.txt
cd code
python enhance.py --weights ../weights/suw_film_s0.pth --input /path/to/images --output enhanced
```

The GCM weights are `suw_film_*` and `uw_film_*`. With the WPC weights (`*_no_detail_*`, `*_detail_none_*`), `--save-j0` also
saves the compensated image of the front end.

Images are resized to 256 x 256 pixels as in the evaluation; `--keep-size` keeps the original size. The hybrid network
(`hyb_detail_none_*`) needs the code of Guo et al. (MIT licence): clone https://github.com/CXH-Research/GuidedHybSensUIR
into the repository root, next to `code/`, as `GuidedHybSensUIR`.

## Results (PSNR in dB on the paired test sets, mean over the seeds listed above, 40 epochs)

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
lowered it on EUVP. With the hybrid network, which already conditions on global image statistics, WPC did not raise
fidelity. See the manuscript and the project page for the statistics, the controls and the limitations.

## Data

The weights were trained on the benchmark compilation of Guo et al.
(https://www.kaggle.com/datasets/xuhangc/underwaterbenchmarkdataset), which contains images of UIEB, EUVP, LSUI and
RUIE. Apart from three example test images on the project page, no dataset image is redistributed here; obtain the data from the original sources and respect their terms.

## Licence

- Code: MIT licence (`LICENSE`).
- Weights: Creative Commons Attribution-NonCommercial 4.0 International (`WEIGHTS_LICENSE.md`), because the training
  data are licensed for non-commercial academic use only.

## Citation

The manuscript is under review. Until it is published, please cite this repository (`CITATION.cff`).
