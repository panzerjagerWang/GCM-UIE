"""Cache of all 5600 training pairs (final runs) and of the unpaired test sets, 256 x 256 bilinear."""
import json, os, sys
import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
root, od = sys.argv[1], sys.argv[2]
def load(p):
    im = cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return cv2.resize(im, (256, 256), interpolation=cv2.INTER_LINEAR)
names = sorted(os.listdir(os.path.join(root, 'train/input')))
with ThreadPoolExecutor(16) as ex:
    a = np.stack(list(ex.map(lambda n: load(os.path.join(root, 'train/input', n)), names)))
    b = np.stack(list(ex.map(lambda n: load(os.path.join(root, 'train/target', n)), names)))
np.save(os.path.join(od, 'trainall_in.npy'), a); np.save(os.path.join(od, 'trainall_gt.npy'), b)
json.dump(names, open(os.path.join(od, 'trainall_names.json'), 'w')); print('trainall', len(names))
for t in ['UIEB', 'EUVP', 'RUIE']:
    d = os.path.join(root, 'testset(non-ref)', f'test-{t}-unpaired')
    d = os.path.join(d, 'input') if os.path.isdir(os.path.join(d, 'input')) else d
    ns = sorted(n for n in os.listdir(d) if n.lower().endswith(('png', 'jpg', 'jpeg', 'bmp')))
    with ThreadPoolExecutor(16) as ex:
        a = np.stack(list(ex.map(lambda n: load(os.path.join(d, n)), ns)))
    np.save(os.path.join(od, f'unpaired_{t}_in.npy'), a); json.dump(ns, open(os.path.join(od, f'unpaired_{t}_names.json'), 'w'))
    print(t, len(ns))
