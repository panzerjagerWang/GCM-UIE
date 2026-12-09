"""Build the caches on another machine from the relative split (same file lists)."""
import json, os, subprocess, sys
root = os.path.abspath(sys.argv[1]); rel = json.load(open(sys.argv[2])); od = sys.argv[3]
ab = lambda L: [[os.path.join(root, a), os.path.join(root, b)] for a, b in L]
split = {'train': ab(rel['train']), 'val': ab(rel['val']), 'test': {k: ab(v) for k, v in rel['test'].items()}}
tmp = os.path.join(od + '_split_abs.json'); os.makedirs(od, exist_ok=True)
json.dump(split, open(tmp, 'w'))
here = os.path.dirname(os.path.abspath(__file__))
subprocess.check_call([sys.executable, os.path.join(here, 'cache.py'), tmp, od])
subprocess.check_call([sys.executable, os.path.join(here, 'cache_all.py'), root, od])
