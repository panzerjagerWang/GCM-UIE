"""Evaluate frozen runs (last checkpoint, fp32 as in eval_test.py) on the fresh LSUI test set (test_LSUIF in the cache):
per-image PSNR and SSIM, computed in batches (LPIPS is not computed for this set).
python eval_fresh.py CACHE RUN_DIR ...   (writes RUN_DIR/test_LSUIF.json)"""
import json
import os
import sys

import numpy as np
import torch
from torchmetrics.functional.image import structural_similarity_index_measure

from model import Enhancer

cache = sys.argv[1]
X = torch.from_numpy(np.load(os.path.join(cache, 'test_LSUIF_in.npy')))   # N,H,W,3 uint8, kept on the CPU
Y = torch.from_numpy(np.load(os.path.join(cache, 'test_LSUIF_gt.npy')))
names = json.load(open(os.path.join(cache, 'test_LSUIF_names.json')))
f = lambda a: a.cuda().permute(0, 3, 1, 2).float() / 255
for run in sys.argv[2:]:
    out = os.path.join(run, 'test_LSUIF.json')
    if os.path.exists(out) or not os.path.exists(os.path.join(run, 'last.pth')):
        continue
    ck = torch.load(os.path.join(run, 'last.pth'), map_location='cpu')
    m = Enhancer(ck['config']).cuda().eval(); m.load_state_dict(ck['state_dict'])
    ps, ss = [], []
    with torch.no_grad():
        for i in range(0, len(names), 8):
            o = m(f(X[i:i + 8]))[0].clamp(0, 1); t = f(Y[i:i + 8])
            ps.append(-10 * torch.log10(((o - t) ** 2).mean((1, 2, 3))))
            ss.append(structural_similarity_index_measure(o, t, data_range=1.0, reduction='none'))
    ps, ss = torch.cat(ps).cpu().numpy(), torch.cat(ss).cpu().numpy()
    json.dump([{'name': n, 'psnr': float(p), 'ssim': float(s)} for n, p, s in zip(names, ps, ss)], open(out, 'w'))
    print(run, f'psnr {ps.mean():.4f} ssim {ss.mean():.4f}', flush=True)
    del m; torch.cuda.empty_cache()
