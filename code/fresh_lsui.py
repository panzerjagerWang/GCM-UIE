"""Fresh paired test set: the LSUI pairs of the original release that the benchmark compilation did not use.
Every LSUI input and reference is compared with every image of the benchmark (training, validation and test inputs and
targets of UIEB, EUVP and LSUI) by the correlation of 32 x 32 grey thumbnails; a pair is excluded when either of its
images correlates above THR with any benchmark image. The remaining pairs are resized to 256 x 256 like the other test
sets and written to the cache as test_LSUIF.
python fresh_lsui.py LSUI_DIR BENCHMARK_DIR CACHE_DIR OUT_REPORT.json"""
import glob
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

cv2.setNumThreads(1)
THR = 0.95
lsui, bench, cache, report = sys.argv[1:5]


def thumb(p):
    im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    t = cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    t -= t.mean()
    return t / (np.linalg.norm(t) + 1e-6)


def thumbs(paths):
    with ThreadPoolExecutor(16) as ex:
        return np.stack(list(ex.map(thumb, paths)))


bpaths = sorted(glob.glob(os.path.join(bench, 'train', '*', '*.*')) + glob.glob(os.path.join(bench, 'testset(ref)', '*', '*', '*.*')))
B = thumbs(bpaths)
ids = sorted(int(os.path.splitext(f)[0]) for f in os.listdir(os.path.join(lsui, 'input')))
pin = [os.path.join(lsui, 'input', f'{i}.jpg') for i in ids]
pgt = [os.path.join(lsui, 'GT', f'{i}.jpg') for i in ids]
Ti, Tg = thumbs(pin), thumbs(pgt)
mi = (Ti @ B.T).max(1); mg = (Tg @ B.T).max(1)
dup = (mi > THR) | (mg > THR)
# consistency check: benchmark files named lsui_<id> should be among the duplicates
named = {int(os.path.splitext(os.path.basename(p))[0].split('_')[1]) for p in bpaths
         if os.path.basename(p).startswith('lsui_') and os.path.splitext(os.path.basename(p))[0].split('_')[1].isdigit()}
dup_ids = {i for i, d in zip(ids, dup) if d}
fresh = [k for k, d in enumerate(dup) if not d]


def load(p, size=256):
    im = cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return cv2.resize(im, (size, size), interpolation=cv2.INTER_LINEAR)


with ThreadPoolExecutor(16) as ex:
    a = np.stack(list(ex.map(lambda k: load(pin[k]), fresh)))
    b = np.stack(list(ex.map(lambda k: load(pgt[k]), fresh)))
np.save(os.path.join(cache, 'test_LSUIF_in.npy'), a); np.save(os.path.join(cache, 'test_LSUIF_gt.npy'), b)
json.dump([f'lsuif_{ids[k]}.jpg' for k in fresh], open(os.path.join(cache, 'test_LSUIF_names.json'), 'w'))
rep = {'n_release': len(ids), 'n_benchmark_images': len(bpaths), 'threshold': THR, 'n_excluded': int(dup.sum()),
       'n_fresh': len(fresh), 'n_named_in_benchmark': len(named), 'named_found_as_duplicates': len(named & dup_ids),
       'max_corr_fresh_input': float(mi[~dup].max()), 'max_corr_fresh_gt': float(mg[~dup].max()),
       'corr_hist_input': np.histogram(mi, bins=[0, 0.8, 0.9, 0.95, 0.98, 0.99, 1.01])[0].tolist()}
json.dump(rep, open(report, 'w'), indent=1)
print(json.dumps(rep))
