"""Evaluate frozen runs on the paired test sets (last checkpoint) and save predictions."""
import json, os, sys
import torch
from torch.utils.data import DataLoader
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from model import Enhancer
from train import CacheSet, evaluate, summarize

cache = sys.argv[1]
lp = LearnedPerceptualImagePatchSimilarity(net_type='alex', normalize=True).cuda()
for run in sys.argv[2:]:
    if os.path.exists(os.path.join(run, 'test_summary.json')) or not os.path.exists(os.path.join(run, 'last.pth')):
        continue
    ck = torch.load(os.path.join(run, 'last.pth'), map_location='cpu')
    m = Enhancer(ck['config']).cuda().eval(); m.load_state_dict(ck['state_dict'])
    res = {}
    for name in ('UIEB', 'EUVP', 'LSUI'):
        sd = os.path.join(run, 'pred', name); os.makedirs(sd, exist_ok=True)
        rows = evaluate(m, DataLoader(CacheSet(cache, ['test_' + name], False), batch_size=8, num_workers=1), lp, 'cuda', sd)
        json.dump(rows, open(os.path.join(run, f'test_{name}.json'), 'w'))
        res[name] = summarize(rows)
    json.dump(res, open(os.path.join(run, 'test_summary.json'), 'w'), indent=1)
    print(run, json.dumps(res), flush=True)
