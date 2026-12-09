"""Wavelet-domain inversion of the revised underwater image formation model.

Image formation (Akkaynak and Treibitz, 2018):
    I_c(x) = J_c(x) exp(-bD_c z(x)) + B_c (1 - exp(-bB_c z(x)))
With an orthonormal 2-D Haar transform of L levels and a range map z that is constant over a
2^L x 2^L block, the approximation band carries the additive backscatter term, while the detail
bands of level l and orientation o carry the attenuated detail of the scene only:
    A_L(I_c) = exp(-tau_c) A_L(J_c) + 2^L B_c (1 - exp(-bB_c z))
    D_lo(I_c) = exp(-k_lo tau_c) D_lo(J_c),   tau_c = bD_c z
k_lo describes how much faster detail of band (l, o) fades with range than the mean signal
(Wells' modulation transfer function of water predicts k to grow with the radial frequency).
Measurements on the training pairs (diagnose.py) show that the detail loss depends on the band
but hardly on the colour channel, whereas the approximation-band loss depends on the channel. The
default detail model is therefore channel-shared and driven by forward scattering:
    D_lo(I_c) = exp(-s * phi_lo * z) D_lo(J_c)
with a per-image scattering strength s and a learned band profile phi_lo >= 0.
detail='channel' keeps the channel-wise form exp(-k_lo tau_c) for the ablation study.
The module estimates z, bD, bB, B, s (and phi) from the degraded image and inverts both relations.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Haar(nn.Module):
    """Orthonormal 2-D Haar analysis and synthesis, applied per channel."""

    def __init__(self):
        super().__init__()
        ll = torch.tensor([[1., 1.], [1., 1.]]) / 2
        lh = torch.tensor([[1., -1.], [1., -1.]]) / 2   # horizontal change -> vertical edges
        hl = torch.tensor([[1., 1.], [-1., -1.]]) / 2   # vertical change -> horizontal edges
        hh = torch.tensor([[1., -1.], [-1., 1.]]) / 2   # diagonal
        self.register_buffer('k', torch.stack([ll, lh, hl, hh]).unsqueeze(1), persistent=False)

    def dwt(self, x):
        c = x.shape[1]
        y = F.conv2d(x, self.k.repeat(c, 1, 1, 1), stride=2, groups=c)
        y = y.view(x.shape[0], c, 4, y.shape[-2], y.shape[-1])
        return y[:, :, 0], y[:, :, 1], y[:, :, 2], y[:, :, 3]

    def idwt(self, a, h, v, d):
        b, c, hh_, ww_ = a.shape
        y = torch.stack([a, h, v, d], dim=2).reshape(b, c * 4, hh_, ww_)
        return F.conv_transpose2d(y, self.k.repeat(c, 1, 1, 1), stride=2, groups=c)


class RangeEstimator(nn.Module):
    """Small network on the coarsest grid: range map(s) and global water parameters."""

    def __init__(self, in_ch, width=16, n_range=1):
        super().__init__()
        act = lambda: nn.LeakyReLU(0.1, inplace=True)
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, width, 3, padding=1), act(),
            nn.Conv2d(width, width, 3, padding=2, dilation=2), act(),
            nn.Conv2d(width, width, 3, padding=4, dilation=4), act(),
        )
        self.range_head = nn.Conv2d(width, n_range, 3, padding=1)
        self.water_head = nn.Sequential(nn.Linear(width + 6, width), act(), nn.Linear(width, 10))
        nn.init.zeros_(self.range_head.weight)
        nn.init.constant_(self.range_head.bias, -3.0)
        nn.init.zeros_(self.water_head[-1].weight)
        nn.init.zeros_(self.water_head[-1].bias)

    def forward(self, feat, img):
        f = self.body(feat)
        r = self.range_head(f)
        stats = torch.cat([img.mean((2, 3)), img.std((2, 3))], 1)
        w = self.water_head(torch.cat([f.mean((2, 3)), stats], 1))
        return r, w


class WaveletPhysicalCompensation(nn.Module):
    """Physics-based pre-compensation of the degraded image in the Haar domain.

    Options switch single physical assumptions off for the ablation study:
      veil=False          -> no backscatter term (B = 0)
      band_factors=False  -> k_lo = 1 for every band (frequency-independent attenuation)
      shared_range=False  -> one free optical-depth map per channel instead of bD_c * z
    """

    def __init__(self, levels=2, width=16, tau_max=2.0, veil=True, detail='shared',
                 shared_range=True, control=None, split='haar'):
        super().__init__()
        assert detail in ('shared', 'channel', 'none', 'phys')
        assert control in (None, 'affine', 'fixed', 'gaffine', 'pixaffine')
        assert split in ('haar', 'smooth')
        self.levels, self.tau_max = levels, tau_max
        self.veil, self.detail, self.shared_range, self.control = veil, detail, shared_range, control
        # split='smooth' (with detail='none'): the inversion acts on an antialiased bilinear low-pass of the image and
        # its correction is added back with bilinear upsampling, instead of the block-constant Haar approximation band
        self.split = split
        self.haar = Haar()
        if control == 'fixed':
            # image-independent parameters: one constant range and constant water parameters, learned from data
            self.est = None
            self.r0 = nn.Parameter(torch.full((1, 1, 1, 1), -3.0))
            self.w0 = nn.Parameter(torch.zeros(1, 10))
        elif control in ('affine', 'gaffine', 'pixaffine'):
            # gaffine: only the global branch (one gain and offset per channel and image, the spatial maps are discarded)
            # pixaffine: the gain and offset maps are upsampled and applied to the image in the pixel domain (all bands)
            # same estimator and Haar structure, free per-channel gain and offset maps instead of the physics
            self.est = RangeEstimator(6, width, 6)
            nn.init.zeros_(self.est.range_head.bias)
        else:
            self.est = RangeEstimator(6, width, 1 if shared_range else 3)
        # one log band parameter per (level, orientation); level 1 is the finest
        self.log_k = nn.Parameter(torch.zeros(levels, 3), requires_grad=(detail != 'none'))

    def band_factor(self):
        return torch.exp(self.log_k)

    def forward(self, x):
        bands = []  # finest first
        a = x
        for _ in range(self.levels):
            a, h, v, d = self.haar.dwt(a)
            bands.append((h, v, d))
        scale = 2 ** self.levels
        mean_img = a / scale  # local mean colour on the coarsest grid
        energy = 0
        for lvl, (h, v, d) in enumerate(bands):
            e = (h.abs() + v.abs() + d.abs()) / (2 ** (lvl + 1))
            energy = energy + F.adaptive_avg_pool2d(e, a.shape[-2:])
        feat = torch.cat([mean_img, torch.log(energy + 1e-3)], 1)
        if self.control == 'fixed':
            r = self.r0.expand(a.shape[0], 1, a.shape[-2], a.shape[-1])
            w = self.w0.expand(a.shape[0], 10)
        else:
            r, w = self.est(feat, x)
        if self.control in ('affine', 'gaffine', 'pixaffine'):
            return self._affine(a, bands, r, w, scale, x)
        bD = F.softplus(w[:, 0:3] + 0.5413)[..., None, None]   # softplus(0.5413) = 1
        bB = F.softplus(w[:, 3:6] + 0.5413)[..., None, None]
        B = torch.sigmoid(w[:, 6:9])[..., None, None]
        s_sc = F.softplus(w[:, 9:10] - 2.0)[..., None, None]  # scattering strength, small at start
        z = F.softplus(r)
        if self.shared_range:
            tau_raw = bD * z            # (b,3,h,w): channels share one range map
            veil_depth = bB * z
        else:
            tau_raw = z                 # three free optical-depth maps
            veil_depth = z * (bB / bD)
        tau = self.tau_max * torch.tanh(tau_raw / self.tau_max)
        if self.veil:
            V = B * (1 - torch.exp(-veil_depth))
        else:
            V = torch.zeros_like(tau)
        if self.split == 'smooth':
            assert self.detail == 'none'
            a_s = scale * F.interpolate(x, size=a.shape[-2:], mode='bilinear', align_corners=False, antialias=True)
            delta = (a_s - scale * V) * torch.exp(tau) - a_s
            out = x + F.interpolate(delta / scale, size=x.shape[-2:], mode='bilinear', align_corners=False)
            aux = {'z': z, 'tau': tau, 'V': V, 'bD': bD.flatten(1), 'bB': bB.flatten(1), 'B': B.flatten(1),
                   's': s_sc.flatten(1), 'k': self.band_factor().detach()}
            return out, aux
        a_j = (a - scale * V) * torch.exp(tau)
        k = self.band_factor()
        zs = z.mean(1, keepdim=True) if not self.shared_range else z
        out = a_j
        for lvl in reversed(range(self.levels)):
            h, v, d = bands[lvl]
            if self.detail == 'none':
                out = self.haar.idwt(out, h, v, d)
                continue
            if self.detail == 'phys':
                # consistent with the image formation model: attenuation of the channel plus forward scattering
                up = lambda t: F.interpolate(t, size=h.shape[-2:], mode='bilinear', align_corners=False)
                gain = [torch.exp(self.tau_max * torch.tanh(up(tau_raw + k[lvl, o] * s_sc * zs) / self.tau_max))
                        for o in range(3)]
                out = self.haar.idwt(out, h * gain[0], v * gain[1], d * gain[2])
                continue
            if self.detail == 'shared':
                depth = F.interpolate(s_sc * zs, size=h.shape[-2:], mode='bilinear', align_corners=False)
            else:
                depth = F.interpolate(tau, size=h.shape[-2:], mode='bilinear', align_corners=False)
            gain = [torch.exp(self.tau_max * torch.tanh(k[lvl, o] * depth / self.tau_max)) for o in range(3)]
            out = self.haar.idwt(out, h * gain[0], v * gain[1], d * gain[2])
        aux = {'z': z, 'tau': tau, 'V': V, 'bD': bD.flatten(1), 'bB': bB.flatten(1), 'B': B.flatten(1),
               's': s_sc.flatten(1), 'k': k.detach()}
        return out, aux

    def _affine(self, a, bands, r, w, scale, x=None):
        if self.control == 'gaffine':
            r = torch.zeros_like(r)
        g = r[:, 0:3] + w[:, 0:3, None, None]
        G = torch.exp(self.tau_max * torch.tanh(g / self.tau_max))
        O = torch.sigmoid(r[:, 3:6] + w[:, 3:6, None, None] - 6.0)
        if self.control == 'pixaffine':
            up = lambda t: F.interpolate(t, size=x.shape[-2:], mode='bilinear', align_corners=False)
            return (x - up(O)) * up(G), {'G': G, 'O': O}
        out = (a - scale * O) * G
        for lvl in reversed(range(self.levels)):
            h, v, d = bands[lvl]
            if self.detail != 'none':
                Gu = F.interpolate(G, size=h.shape[-2:], mode='bilinear', align_corners=False)
                h, v, d = h * Gu, v * Gu, d * Gu
            out = self.haar.idwt(out, h, v, d)
        return out, {'G': G, 'O': O}


class GreyWorldFront(nn.Module):
    """Classical fixed front end without parameters: grey-world white balance."""

    def forward(self, x):
        m = x.mean((2, 3), keepdim=True)
        return (x * (m.mean(1, keepdim=True) / (m + 1e-3))).clamp(0, 1), {}


class GenericFrontEnd(nn.Module):
    """Capacity control: a residual CNN front end of similar size without the physical model."""

    def __init__(self, width=16, levels=2):
        super().__init__()
        act = lambda: nn.LeakyReLU(0.1, inplace=True)
        s = 2 ** levels
        self.down = nn.PixelUnshuffle(s)
        self.body = nn.Sequential(
            nn.Conv2d(3 * s * s, width, 3, padding=1), act(),
            nn.Conv2d(width, width, 3, padding=2, dilation=2), act(),
            nn.Conv2d(width, width, 3, padding=4, dilation=4), act(),
            nn.Conv2d(width, 3 * s * s, 3, padding=1))
        self.up = nn.PixelShuffle(s)
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, x):
        return x + self.up(self.body(self.down(x))), {}
