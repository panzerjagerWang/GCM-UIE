"""Resize every image of a split once to 256 x 256 (bilinear, as in the benchmark) and store uint8 arrays."""
import json, os, sys
import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)

def load(p, size=256):
    im = cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return cv2.resize(im, (size, size), interpolation=cv2.INTER_LINEAR)

def build(pairs, out):
    with ThreadPoolExecutor(16) as ex:
        a = np.stack(list(ex.map(lambda p: load(p[0]), pairs)))
        b = np.stack(list(ex.map(lambda p: load(p[1]), pairs)))
    np.save(out + '_in.npy', a); np.save(out + '_gt.npy', b)
    json.dump([os.path.basename(p[1]) for p in pairs], open(out + '_names.json', 'w'))

split = json.load(open(sys.argv[1])); od = sys.argv[2]; os.makedirs(od, exist_ok=True)
for k in ('train', 'val'):
    build(split[k], os.path.join(od, k)); print(k, len(split[k]))
for k, v in split['test'].items():
    build(v, os.path.join(od, 'test_' + k)); print(k, len(v))
