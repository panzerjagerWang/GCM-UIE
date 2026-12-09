"""Train one configuration with one seed under the common protocol.

Protocol: every image resized to 256 x 256 (cache.py); training on random 128 x 128 crops
with flips, 90-degree rotations and transposition; fixed schedule; the checkpoint of the
last epoch is the one evaluated. The validation split (held out from the training pairs)
is only monitored and never used to pick a checkpoint for the test sets.
"""
import argparse
import math
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchmetrics.functional import peak_signal_noise_ratio, structural_similarity_index_measure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from model import Enhancer, count_params


class CacheSet(Dataset):
    def __init__(self, cache, parts, train, ps=128):
        self.src = []
        for p in parts:
            a = np.load(os.path.join(cache, p + '_in.npy'), mmap_mode='r')
            b = np.load(os.path.join(cache, p + '_gt.npy'), mmap_mode='r')
            names = json.load(open(os.path.join(cache, p + '_names.json')))
            self.src += [(a, b, i, names[i]) for i in range(len(names))]
        self.train, self.ps = train, ps

    def __len__(self):
        return len(self.src)

    def __getitem__(self, i):
        A, B, j, name = self.src[i]
        a, b = np.asarray(A[j]), np.asarray(B[j])
        if self.train:
            if random.random() < 0.5:
                ax = random.choice([(0,), (1,), (0, 1)])
                a, b = np.flip(a, ax), np.flip(b, ax)
            if random.random() < 0.5:
                k = random.randint(1, 3)
                a, b = np.rot90(a, k), np.rot90(b, k)
            if random.random() < 0.5:
                a, b = a.transpose(1, 0, 2), b.transpose(1, 0, 2)
            s = a.shape[0]
            y, x = random.randint(0, s - self.ps), random.randint(0, s - self.ps)
            a, b = a[y:y + self.ps, x:x + self.ps], b[y:y + self.ps, x:x + self.ps]
        a = torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float() / 255
        b = torch.from_numpy(np.ascontiguousarray(b)).permute(2, 0, 1).float() / 255
        return a, b, name


class GPUBatches:
    """Training pairs resident on the GPU; flips, 90-degree rotations, transposition and crops on the GPU.
    Same augmentation distribution as CacheSet, without CPU workers."""

    def __init__(self, cache, parts, ps, bs, seed, dev):
        a, b = [], []
        for p in parts:
            a.append(torch.from_numpy(np.load(os.path.join(cache, p + '_in.npy'))))
            b.append(torch.from_numpy(np.load(os.path.join(cache, p + '_gt.npy'))))
        self.a = torch.cat(a).to(dev).permute(0, 3, 1, 2).contiguous()  # uint8 N,3,256,256
        self.b = torch.cat(b).to(dev).permute(0, 3, 1, 2).contiguous()
        self.n, self.ps, self.bs, self.dev = self.a.shape[0], ps, bs, dev
        self.g = torch.Generator().manual_seed(seed)

    def __len__(self):
        return self.n // self.bs

    def __iter__(self):
        """Vectorized: one gather per batch. Same transform distribution as CacheSet:
        flip (p=0.5; vertical, horizontal or both), rot90 by k in {1,2,3} (p=0.5), transpose (p=0.5), crop."""
        perm = torch.randperm(self.n, generator=self.g)
        S, P, B = self.a.shape[-1], self.ps, self.bs
        dev = self.dev
        ii = torch.arange(P, device=dev)
        for k in range(len(self)):
            idx = perm[k * B:(k + 1) * B].to(dev)
            r = torch.rand(B, 3, generator=self.g).to(dev)
            fl = torch.randint(0, 3, (B,), generator=self.g).to(dev)
            rk = torch.randint(1, 4, (B,), generator=self.g).to(dev)
            off = torch.randint(0, S - P + 1, (B, 2), generator=self.g).to(dev)
            # output coordinates in the final transformed image
            R = (off[:, 0, None, None] + ii[None, :, None]).expand(B, P, P)
            C = (off[:, 1, None, None] + ii[None, None, :]).expand(B, P, P)
            # undo transpose
            t = (r[:, 2] < 0.5)[:, None, None]
            R, C = torch.where(t, C, R), torch.where(t, R, C)
            # undo rot90 (counterclockwise by k): result[r,c] = src[c, S-1-r] (k=1), src[S-1-r, S-1-c] (k=2), src[S-1-c, r] (k=3)
            kk = torch.where(r[:, 1] < 0.5, rk, torch.zeros_like(rk))[:, None, None]
            R1, C1 = C, S - 1 - R
            R2, C2 = S - 1 - R, S - 1 - C
            R3, C3 = S - 1 - C, R
            R, C = (torch.where(kk == 1, R1, torch.where(kk == 2, R2, torch.where(kk == 3, R3, R))),
                    torch.where(kk == 1, C1, torch.where(kk == 2, C2, torch.where(kk == 3, C3, C))))
            # undo flip: 0 vertical (axis 0), 1 horizontal (axis 1), 2 both
            f = torch.where(r[:, 0] < 0.5, fl, torch.full_like(fl, -1))[:, None, None]
            R = torch.where((f == 0) | (f == 2), S - 1 - R, R)
            C = torch.where((f == 1) | (f == 2), S - 1 - C, C)
            bi = idx[:, None, None].expand(B, P, P)
            xa = self.a[bi, :, R, C].permute(0, 3, 1, 2)
            xb = self.b[bi, :, R, C].permute(0, 3, 1, 2)
            yield xa.float() / 255, xb.float() / 255, None


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def worker_init(wid):
    s = torch.initial_seed() % 2 ** 32
    random.seed(s + wid)
    np.random.seed((s + wid) % 2 ** 32)


@torch.no_grad()
def evaluate(model, loader, lpips_fn, dev, save_dir=None):
    import cv2
    model.eval()
    rows = []
    for inp, tar, names in loader:
        inp, tar = inp.to(dev), tar.to(dev)
        out = model(inp)[0].clamp(0, 1)
        for k in range(out.shape[0]):
            o, t = out[k:k + 1], tar[k:k + 1]
            rows.append({'name': names[k],
                         'psnr': peak_signal_noise_ratio(o, t, data_range=1).item(),
                         'ssim': structural_similarity_index_measure(o, t, data_range=1).item(),
                         'lpips': lpips_fn(o, t).item()})
            if save_dir:
                im = (o[0].permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
                cv2.imwrite(os.path.join(save_dir, os.path.splitext(names[k])[0] + '.png'),
                            cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
    model.train()
    return rows


def summarize(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in ('psnr', 'ssim', 'lpips')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='full')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--ps', type=int, default=128)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--aux', type=float, default=0.0, help='weight of the L1 loss on the compensated image')
    ap.add_argument('--cache', required=True)
    ap.add_argument('--val_every', type=int, default=10)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--out', required=True)
    ap.add_argument('--use_val_for_train', action='store_true', help='final runs: train on train+val')
    ap.add_argument('--save_pred', action='store_true')
    ap.add_argument('--eval_test', action='store_true', help='evaluate the test sets after training (off: done later by eval_test.py)')
    ap.add_argument('--cuda_graph', action='store_true', help='capture the whole training step in a CUDA graph')
    ap.add_argument('--gpu_data', action='store_true', help='keep training pairs on the GPU (no CPU workers)')
    ap.add_argument('--bf16', action='store_true', help='bf16 autocast for the backbone and losses (front end stays fp32)')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = 'cuda'
    parts = ['trainall'] if args.use_val_for_train else ['train']
    if args.gpu_data:
        tl = GPUBatches(args.cache, parts, args.ps, args.bs, args.seed, dev)
        n_train = tl.n
    else:
        tset = CacheSet(args.cache, parts, True, args.ps)
        n_train = len(tset)
        tl = DataLoader(tset, batch_size=args.bs, shuffle=True, num_workers=args.workers, drop_last=True,
                        pin_memory=True, worker_init_fn=worker_init, persistent_workers=True,
                        generator=torch.Generator().manual_seed(args.seed))
    vl = DataLoader(CacheSet(args.cache, ['val'], False), batch_size=8, shuffle=False, num_workers=1)

    model = Enhancer(args.config).to(dev)
    lpips_fn = LearnedPerceptualImagePatchSimilarity(net_type='alex', normalize=True).to(dev)
    for p in lpips_fn.parameters():
        p.requires_grad_(False)
    if args.cuda_graph:
        opt = torch.optim.AdamW(model.parameters(), lr=torch.tensor(args.lr, device=dev), betas=(0.9, 0.999),
                                eps=1e-8, capturable=True)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=1e-6) if not args.cuda_graph else None
    lr_at = lambda ep: 1e-6 + (args.lr - 1e-6) * (1 + math.cos(math.pi * (ep - 1) / args.epochs)) / 2

    def loss_fn(inp, tar):
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.bf16, cache_enabled=not args.cuda_graph):
            out, j0, aux = model(inp)
        out = out.float()
        loss = (F.smooth_l1_loss(out, tar) + 0.3 * (1 - structural_similarity_index_measure(out, tar, data_range=1))
                + 0.7 * lpips_fn.net(out.clamp(0, 1), tar, normalize=True).mean())
        if args.aux > 0 and j0 is not None:
            loss = loss + args.aux * F.l1_loss(j0.float(), tar)
        return loss
    meta = vars(args) | {'params': count_params(model),
                         'front_params': count_params(model.front) if model.front is not None else 0,
                         'n_train': n_train, 'gpu': torch.cuda.get_device_name(0),
                         'torch': torch.__version__}
    json.dump(meta, open(os.path.join(args.out, 'meta.json'), 'w'), indent=1)
    start = 1
    ck_path = os.path.join(args.out, 'ckpt_resume.pth')
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'])
        if not args.cuda_graph:
            opt.load_state_dict(ck['opt'])
        if sch is not None:
            sch.load_state_dict(ck['sch'])
        start = ck['epoch'] + 1
        if args.gpu_data and 'gen' in ck:
            tl.g.set_state(ck['gen'])
        torch.set_rng_state(ck['cpu_rng'])
        print('resumed at epoch', start, flush=True)
    log = open(os.path.join(args.out, 'log.jsonl'), 'a')
    t0 = time.time()
    graph = None
    if args.cuda_graph:
        sx = torch.zeros(args.bs, 3, args.ps, args.ps, device=dev)
        sy = torch.zeros(args.bs, 3, args.ps, args.ps, device=dev)
        first = next(iter(tl))
        sx.copy_(first[0]); sy.copy_(first[1])
        snap_p = [p.detach().clone() for p in model.parameters()]
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                loss_fn(sx, sy).backward()
                opt.step()
        torch.cuda.current_stream().wait_stream(st)
        graph = torch.cuda.CUDAGraph()
        opt.zero_grad(set_to_none=True)
        with torch.cuda.graph(graph):
            s_loss = loss_fn(sx, sy)
            s_loss.backward()
            opt.step()
        # undo the warm-up updates so that training starts from the initial (or resumed) state
        with torch.no_grad():
            for p, q in zip(model.parameters(), snap_p):
                p.copy_(q)
            for stt in opt.state.values():
                for kk, vv in stt.items():
                    if torch.is_tensor(vv):
                        vv.zero_()
        if start > 1:
            opt_state = ck['opt']['state']
            with torch.no_grad():
                for i, p in enumerate(model.parameters()):
                    for kk, vv in opt.state[p].items():
                        if torch.is_tensor(vv) and kk in opt_state[i]:
                            vv.copy_(opt_state[i][kk].to(vv.device))
        del snap_p
    for ep in range(start, args.epochs + 1):
        tot, n = 0.0, 0
        if graph is not None:
            opt.param_groups[0]['lr'].fill_(lr_at(ep))
            accl = torch.zeros((), device=dev)
            for inp, tar, _ in tl:
                sx.copy_(inp, non_blocking=True); sy.copy_(tar, non_blocking=True)
                graph.replay()
                accl += s_loss.detach()
                n += inp.shape[0]
            tot = float(accl) * args.bs
        else:
            for inp, tar, _ in tl:
                inp, tar = inp.to(dev, non_blocking=True), tar.to(dev, non_blocking=True)
                loss = loss_fn(inp, tar)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tot += loss.item() * inp.shape[0]
                n += inp.shape[0]
            sch.step()
        rec = {'epoch': ep, 'loss': tot / n, 'time': round(time.time() - t0, 1)}
        if model.front is not None and hasattr(model.front, 'band_factor'):
            rec['k'] = model.front.band_factor().detach().cpu().numpy().round(4).tolist()
        if ep % args.val_every == 0 or ep == args.epochs:
            rec['val'] = summarize(evaluate(model, vl, lpips_fn, dev))
        log.write(json.dumps(rec) + '\n')
        log.flush()
        print(json.dumps(rec), flush=True)
        ck = {'model': model.state_dict(), 'opt': opt.state_dict(), 'sch': sch.state_dict() if sch else None, 'epoch': ep,
              'cpu_rng': torch.get_rng_state()}
        if args.gpu_data:
            ck['gen'] = tl.g.get_state()
        torch.save(ck, ck_path + '.tmp')
        os.replace(ck_path + '.tmp', ck_path)
    torch.save({'state_dict': model.state_dict(), 'config': args.config}, os.path.join(args.out, 'last.pth'))
    open(os.path.join(args.out, 'done'), 'w').write('trained\n')
    if not args.eval_test:
        return
    res = {}
    for name in ('UIEB', 'EUVP', 'LSUI'):
        sd = None
        if args.save_pred:
            sd = os.path.join(args.out, 'pred', name)
            os.makedirs(sd, exist_ok=True)
        rows = evaluate(model, DataLoader(CacheSet(args.cache, ['test_' + name], False), batch_size=8, num_workers=2),
                        lpips_fn, dev, sd)
        json.dump(rows, open(os.path.join(args.out, f'test_{name}.json'), 'w'))
        res[name] = summarize(rows)
    json.dump(res, open(os.path.join(args.out, 'test_summary.json'), 'w'), indent=1)
    print('TEST', json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
