"""Inference latency of the configurations, interleaved so that load from other processes affects all alike.
python timing.py OUT.json [cuda|cpu] [threads]"""
import json
import sys
import time

import numpy as np
import torch

from model import Enhancer

dev = sys.argv[2] if len(sys.argv) > 2 else 'cuda'
if dev == 'cpu':
    torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 4)
torch.backends.cudnn.benchmark = True
configs = ['backbone', 'hyb_detail_none', 'suw_backbone', 'suw_no_detail', 'uw_backbone', 'uw_detail_none',
           'fa_backbone', 'fa_detail_none', 'suw_gaffine', 'suw_film', 'uw_gaffine', 'uw_film', 'un_backbone', 'un_detail_none']
PAIRS = [('backbone', 'hyb_detail_none'), ('suw_backbone', 'suw_no_detail'), ('uw_backbone', 'uw_detail_none'),
         ('fa_backbone', 'fa_detail_none'), ('suw_backbone', 'suw_gaffine'), ('suw_backbone', 'suw_film'),
         ('uw_backbone', 'uw_gaffine'), ('uw_backbone', 'uw_film'), ('un_backbone', 'un_detail_none')]
sizes = [(256, 256), (576, 1024)] if dev == 'cuda' else [(256, 256)]
reps = 200
models = {c: Enhancer(c).to(dev).eval() for c in configs}
res = {}
with torch.no_grad():
    for h, w in sizes:
        x = torch.rand(1, 3, h, w, device=dev)
        for c in configs:  # warm-up
            for _ in range(3):
                models[c](x)
        t = {c: [] for c in configs}
        for _ in range(reps):
            for c in configs:
                if dev == 'cuda':
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                models[c](x)
                if dev == 'cuda':
                    torch.cuda.synchronize()
                t[c].append(1000 * (time.perf_counter() - t0))
        res[f'{h}x{w}'] = {c: {'median_ms': float(np.median(v)), 'p10': float(np.percentile(v, 10)),
                               'p90': float(np.percentile(v, 90))} for c, v in t.items()}
        # added time of WPC: median of the differences within each interleaved repetition, and the front end alone
        for a, b in PAIRS:
            d = np.array(t[b]) - np.array(t[a])
            res[f'{h}x{w}'][b]['added_median_ms'] = float(np.median(d))
            res[f'{h}x{w}'][b]['added_q25_ms'] = float(np.percentile(d, 25))
            res[f'{h}x{w}'][b]['added_q75_ms'] = float(np.percentile(d, 75))
        fr = models['suw_no_detail'].front
        for _ in range(3):
            fr(x)
        tf = []
        for _ in range(reps):
            if dev == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter(); fr(x)
            if dev == 'cuda':
                torch.cuda.synchronize()
            tf.append(1000 * (time.perf_counter() - t0))
        res[f'{h}x{w}']['front_alone'] = {'median_ms': float(np.median(tf)), 'p10': float(np.percentile(tf, 10)),
                                          'p90': float(np.percentile(tf, 90))}
        print(h, w, {c: round(res[f'{h}x{w}'][c]['median_ms'], 2) for c in configs}, flush=True)
if dev == 'cuda':
    # GPU time without launch overhead: the forward pass captured once in a CUDA graph and replayed
    for h, w in sizes:
        gres = {}
        for c in configs:
            x = torch.rand(1, 3, h, w, device=dev)
            with torch.no_grad():
                st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(st):
                    for _ in range(3):
                        models[c](x)
                torch.cuda.current_stream().wait_stream(st)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    y = models[c](x)
            ts = []
            for _ in range(reps):
                torch.cuda.synchronize(); t0 = time.perf_counter(); g.replay(); torch.cuda.synchronize()
                ts.append(1000 * (time.perf_counter() - t0))
            gres[c] = {'median_ms': float(np.median(ts)), 'p10': float(np.percentile(ts, 10)), 'p90': float(np.percentile(ts, 90))}
            del g
        res[f'{h}x{w}_graph'] = gres
        print('graph', h, w, {c: round(v['median_ms'], 2) for c, v in gres.items()}, flush=True)
res['device'] = torch.cuda.get_device_name(0) if dev == 'cuda' else f'cpu, {torch.get_num_threads()} threads'
json.dump(res, open(sys.argv[1], 'w'), indent=1)
