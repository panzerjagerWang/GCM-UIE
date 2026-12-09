"""Enhance underwater images with released WPC weights.

    python enhance.py --weights suw_no_detail_s0.pth --input images/ --output enhanced/ [--keep-size] [--save-j0]

The checkpoint stores its configuration name, so the same script loads every released file (WPC with Shallow-UWNet or
UWCNN, the learned colour correction, and, if GuidedHybSensUIR is cloned next to this folder, the hybrid network).
By default images are resized to 256 x 256 pixels as in the paper's evaluation; --keep-size keeps the original size
(padded to a multiple of 4 for the two-level Haar transform and cropped back).
"""
import argparse
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from model import Enhancer

EXT = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')


def load_model(path, device):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = Enhancer(ck['config'])
    m.load_state_dict(ck['state_dict'])
    return m.eval().to(device), ck['config']


@torch.no_grad()
def enhance(m, rgb, device, keep_size=False):
    h, w = rgb.shape[:2]
    im = rgb if keep_size else cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_LINEAR)
    x = torch.from_numpy(im.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(device)
    ph, pw = (-x.shape[2]) % 4, (-x.shape[3]) % 4
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode='reflect')
    y, j0, _ = m(x)
    y = y[..., :im.shape[0], :im.shape[1]].clamp(0, 1)
    j0 = None if j0 is None else j0[..., :im.shape[0], :im.shape[1]].clamp(0, 1)
    to_u8 = lambda t: (t[0].permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    return to_u8(y), (None if j0 is None else to_u8(j0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--input', required=True, help='an image file or a folder of images')
    ap.add_argument('--output', required=True)
    ap.add_argument('--keep-size', action='store_true')
    ap.add_argument('--save-j0', action='store_true', help='also save the compensated image J0 of the front end')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    m, cfg = load_model(a.weights, a.device)
    files = [a.input] if os.path.isfile(a.input) else sorted(
        os.path.join(a.input, f) for f in os.listdir(a.input) if f.lower().endswith(EXT))
    os.makedirs(a.output, exist_ok=True)
    for f in files:
        rgb = cv2.cvtColor(cv2.imread(f, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        y, j0 = enhance(m, rgb, a.device, a.keep_size)
        stem = os.path.splitext(os.path.basename(f))[0]
        cv2.imwrite(os.path.join(a.output, stem + '.png'), cv2.cvtColor(y, cv2.COLOR_RGB2BGR))
        if a.save_j0 and j0 is not None:
            cv2.imwrite(os.path.join(a.output, stem + '_J0.png'), cv2.cvtColor(j0, cv2.COLOR_RGB2BGR))
    print(f'{cfg}: {len(files)} image(s) written to {a.output}')


if __name__ == '__main__':
    main()
