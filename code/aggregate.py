"""Aggregate the final runs: mean and standard deviation over seeds, and paired per-image tests.

runs/<group>/<config>_s<seed>/test_<SET>.json  ->  analysis/<group>_summary.json and printed tables.
Paired test (round 8): the mean paired difference over the shared seeds and the test images is tested with the
seed-level t test of seedstats.py (seeds and images as crossed random factors, S - 1 degrees of freedom);
p values are Holm-corrected over the three test sets for each comparison and measure.
"""
import glob
import json
import os
import re
import sys

import numpy as np
from seedstats import seed_level

SETS = ('UIEB', 'EUVP', 'LSUI')
METRICS = ('psnr', 'ssim', 'lpips')


def load(group_dir, family):
    data = {}
    for d in sorted(glob.glob(os.path.join(group_dir, '*_s[0-9]*'))):
        m = re.match(r'(.+)_s(\d+)$', os.path.basename(d))
        if not m or not os.path.exists(os.path.join(d, 'test_summary.json')):
            continue
        cfg, seed = m.group(1), int(m.group(2))
        fam = next((f for f in ('suw', 'uw', 'fa', 'un') if cfg.startswith(f + '_')), 'guo')
        if fam != family:
            continue
        for s in SETS:
            rows = json.load(open(os.path.join(d, f'test_{s}.json')))
            rows.sort(key=lambda r: r['name'])
            data.setdefault(cfg, {}).setdefault(s, {})[seed] = {k: np.array([r[k] for r in rows]) for k in METRICS}
    return data


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def compare(data, a, b, seeds):
    """a minus b over common seeds, per image averaged over seeds."""
    out = {}
    ps, keys = [], []
    for s in SETS:
        for k in METRICS:
            xa = np.mean([data[a][s][sd][k] for sd in seeds], 0)
            xb = np.mean([data[b][s][sd][k] for sd in seeds], 0)
            d = xa - xb
            better = (d > 0) if k != 'lpips' else (d < 0)
            D = np.array([data[a][s][sd][k] - data[b][s][sd][k] for sd in seeds])
            p = seed_level(D)[3] if len(seeds) > 1 else 1.0   # seed-level t test (seedstats.py)
            seed_d = [float(data[a][s][sd][k].mean() - data[b][s][sd][k].mean()) for sd in seeds]
            out[f'{s}/{k}'] = {'mean_diff': float(d.mean()), 'frac_better': float(better.mean()), 'p': float(p),
                               'seed_diffs': seed_d}
            ps.append(p)
            keys.append(f'{s}/{k}')
    for k in METRICS:   # Holm over the three test sets for each measure (error control per comparison and measure)
        idx = [i for i, key in enumerate(keys) if key.endswith('/' + k)]
        for i, padj in zip(idx, holm(np.array([ps[i] for i in idx]))):
            out[keys[i]]['p_holm'] = float(padj)
    return out


FINAL = {'suw': 'suw_no_detail', 'uw': 'uw_detail_none', 'guo': 'hyb_detail_none', 'fa': 'fa_detail_none', 'un': 'un_detail_none'}  # WPC as selected (design_rule.md)


def main(group_dir, family='guo'):
    data = load(group_dir, family)
    pre = {'suw': 'suw_', 'uw': 'uw_', 'fa': 'fa_', 'un': 'un_'}.get(family, '')
    ref, full = pre + 'backbone', FINAL[family]
    summary = {'configs': {}, 'paired': {}}
    for cfg, sets in data.items():
        summary['configs'][cfg] = {}
        for s, seeds in sets.items():
            per_seed = {k: [float(v[k].mean()) for v in seeds.values()] for k in METRICS}
            summary['configs'][cfg][s] = {k: {'mean': float(np.mean(x)), 'std': float(np.std(x, ddof=1)) if len(x) > 1 else 0.0,
                                              'n_seeds': len(x), 'per_seed': x, 'seed_ids': [int(z) for z in seeds]} for k, x in per_seed.items()}
    print(f'{"config":16s}' + ''.join(f'{s + " " + k:>18s}' for s in SETS for k in METRICS))
    for cfg in summary['configs']:
        line = f'{cfg:16s}'
        for s in SETS:
            for k in METRICS:
                v = summary['configs'][cfg].get(s, {}).get(k)
                line += f'{v["mean"]:11.4f}±{v["std"]:.3f}' if v else ' ' * 18
        print(line)
    comps = [(c, ref) for c in data if c != ref] + [(full, c) for c in data if c not in (full, ref)]
    # the learned colour correction in the approximation band against its pixel-domain and global-only versions
    comps += [(pre + 'affine_none', pre + 'pixaffine'), (pre + 'affine_none', pre + 'gaffine')] if pre else []
    # factorial: a front end on top of the in-network branch, and the branch against the global-only correction
    comps += [(pre + 'wpc_film', pre + 'film'), (pre + 'affine_film', pre + 'film'), (pre + 'film', pre + 'gaffine')] if pre else []
    # round 8: the branch against its controls (global-only correction without the loss on its output, the branch moved
    # to the image, a linear shift by the input statistics), and the other regimes (full 256 x 256 training, 120 epochs)
    comps += [(pre + 'film', pre + 'gaffine_aux0'), (pre + 'gaffine_aux0', pre + 'gaffine'), (pre + 'film', pre + 'inmod'),
              (pre + 'film', pre + 'shift')] if pre else []
    for sfx in ('_p256', '_e120'):
        comps += [(pre + x + sfx, pre + 'backbone' + sfx) for x in ('none', 'gaffine', 'film')] + [(pre + 'film' + sfx, pre + 'none' + sfx)] if pre else []
    for a, b in comps:
        if a not in data or b not in data:
            continue
        seeds = sorted(set(data[a]['UIEB']) & set(data[b]['UIEB']))
        if not seeds:
            continue
        r = compare(data, a, b, seeds)
        summary['paired'][f'{a}-vs-{b}'] = r | {'seeds': seeds}
        print(f'\n{a} vs {b} (seeds {seeds})')
        for key, v in r.items():
            print(f'  {key:12s} diff {v["mean_diff"]:+.4f} better {v["frac_better"]:.2f} p_holm {v["p_holm"]:.2g} seeds {np.round(v["seed_diffs"], 3)}')
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analysis'), exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    json.dump(summary, open(os.path.join(here, '..', 'analysis', f'{family}_summary.json'), 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'guo')
