import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, '..', 'GuidedHybSensUIR'))
try:   # the hybrid network of Guo et al. is only needed for the 'guo' backbone; the lightweight networks run without it
    from models.model import Model as Backbone  # noqa: E402
except ImportError:
    Backbone = None

from physics import WaveletPhysicalCompensation, GenericFrontEnd, GreyWorldFront  # noqa: E402

class GlobalFiLM(nn.Module):
    """In-network global branch (control): the channel means and standard deviations of the input image and the
    channel means of the first feature map pass through a two-layer perceptron that predicts a per-channel scale and
    shift of that feature map. The last layer starts at zero, so training starts from the plain network."""

    def __init__(self, ch, width):
        super().__init__()
        self.fc1 = nn.Linear(6 + ch, width)
        self.fc2 = nn.Linear(width, 2 * ch)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x, f):
        s = torch.cat([x.mean((2, 3)), x.std((2, 3)), f.mean((2, 3))], 1)
        g, b = self.fc2(F.leaky_relu(self.fc1(s), 0.1)).chunk(2, 1)
        return f * (1 + g[..., None, None]) + b[..., None, None]


class StatShift(nn.Module):
    """Control for the in-network branch: adds a linear function of the channel means and standard deviations of the
    input to the first feature map (after its activation). Starts at zero."""

    def __init__(self, ch):
        super().__init__()
        self.fc = nn.Linear(6, ch)
        nn.init.zeros_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x, f):
        s = torch.cat([x.mean((2, 3)), x.std((2, 3))], 1)
        return f + self.fc(s)[..., None, None]


class GlobalFiLMImg(nn.Module):
    """GCM variant (method paper, 2026-12-09): the scale and shift of the first feature map are predicted from the six
    image statistics only (channel means and standard deviations of the input), without the feature means."""

    def __init__(self, ch, width):
        super().__init__()
        self.fc1 = nn.Linear(6, width)
        self.fc2 = nn.Linear(width, 2 * ch)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x, f):
        s = torch.cat([x.mean((2, 3)), x.std((2, 3))], 1)
        g, b = self.fc2(F.leaky_relu(self.fc1(s), 0.1)).chunk(2, 1)
        return f * (1 + g[..., None, None]) + b[..., None, None]


class CondNet(nn.Module):
    """Learned condition network in the style of CSRNet (He et al., ECCV 2020), used as a baseline for GCM: three
    stride-2 3x3 convolutions on the image, global average pooling, and a linear layer that predicts the per-channel
    scale and shift of the first feature map. It learns its global features instead of using fixed statistics.
    The last layer starts at zero."""

    def __init__(self, ch, nc):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(3, nc, 3, stride=2, padding=1), nn.LeakyReLU(0.1),
                                  nn.Conv2d(nc, nc, 3, stride=2, padding=1), nn.LeakyReLU(0.1),
                                  nn.Conv2d(nc, nc, 3, stride=2, padding=1), nn.LeakyReLU(0.1))
        self.fc = nn.Linear(nc, 2 * ch)
        nn.init.zeros_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x, f):
        g, b = self.fc(self.conv(x).mean((2, 3))).chunk(2, 1)
        return f * (1 + g[..., None, None]) + b[..., None, None]


def _size_matched(n_of, target=6100):
    return min(range(4, 400), key=lambda k: abs(n_of(k) - target))


def make_cond(film, ch, width):
    """film=True: GlobalFiLM; 'shift': StatShift; 'img': GlobalFiLMImg; 'cond': CondNet; otherwise none. The two
    variants of 2026-12-09 are sized to about 6.1 K parameters like GlobalFiLM."""
    if film == 'shift':
        return StatShift(ch)
    if film == 'img':
        return GlobalFiLMImg(ch, _size_matched(lambda h: 7 * h + 2 * ch * h + 2 * ch))
    if film == 'cond':
        return CondNet(ch, _size_matched(lambda k: 28 * k + 2 * (9 * k * k + k) + 2 * ch * k + 2 * ch))
    return GlobalFiLM(ch, width) if film else None


class InputModulation(nn.Module):
    """Control front end: the in-network branch moved to the image. A two-layer perceptron reads the channel means and
    standard deviations of the input and predicts one gain and one offset per colour channel, applied to the image.
    Trained without a loss on its output. Starts as the identity."""

    def __init__(self, width=380, use_max=True):
        super().__init__()
        self.use_max = use_max
        self.fc1 = nn.Linear(9 if use_max else 6, width)
        self.fc2 = nn.Linear(width, 6)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        s = [x.mean((2, 3)), x.std((2, 3))] + ([x.amax((2, 3))] if self.use_max else [])
        s = torch.cat(s, 1)
        g, b = self.fc2(F.leaky_relu(self.fc1(s), 0.1)).chunk(2, 1)
        return x * (1 + g[..., None, None]) + b[..., None, None], {}


class ShallowUWNet(nn.Module):
    """Shallow-UWNet (Naik et al., AAAI 2021): an initial convolution, three convolution blocks whose
    outputs are concatenated with the network input, and a final convolution."""

    def __init__(self, ch=64, blocks=3, p_drop=0.2, film=False):
        super().__init__()
        self.film = make_cond(film, ch, 30)
        self.head = nn.Sequential(nn.Conv2d(3, ch, 3, padding=1), nn.ReLU(inplace=True))
        self.blocks = nn.ModuleList([nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1), nn.Dropout(p_drop), nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(inplace=True)) for _ in range(blocks)])
        self.fuse = nn.ModuleList([nn.Conv2d(ch + 3, ch, 1) for _ in range(blocks)])
        self.tail = nn.Conv2d(ch, 3, 3, padding=1)

    def forward(self, x):
        f = self.head(x)
        if self.film is not None:
            f = self.film(x, f)
        for blk, fu in zip(self.blocks, self.fuse):
            f = fu(torch.cat([blk(f), x], 1))
        return self.tail(f)


class UWCNN(nn.Module):
    """UWCNN (Li, Anwar, and Porikli, Pattern Recognit. 2020): three blocks of three 3x3 convolutions with 16 filters;
    the outputs of the three convolutions of a block are concatenated with the input image and passed to the next
    block; a final convolution predicts a residual that is added to the input."""

    def __init__(self, ch=16, blocks=3, film=False):
        super().__init__()
        self.film = make_cond(film, ch, 112)
        self.blocks = nn.ModuleList()
        cin = 3
        for _ in range(blocks):
            self.blocks.append(nn.ModuleList([nn.Conv2d(cin, ch, 3, padding=1), nn.Conv2d(ch, ch, 3, padding=1),
                                              nn.Conv2d(ch, ch, 3, padding=1)]))
            cin = 3 + 3 * ch
        self.tail = nn.Conv2d(cin, 3, 3, padding=1)

    def forward(self, x):
        f = x
        for i, (c1, c2, c3) in enumerate(self.blocks):
            a = F.relu(c1(f))
            if i == 0 and self.film is not None:
                a = self.film(x, a)
            b = F.relu(c2(a)); c = F.relu(c3(b))
            f = torch.cat([x, a, b, c], 1)
        return x + self.tail(f)


class CompactUNet(nn.Module):
    """Compact U-Net (control network): five levels with two 3x3 convolutions each, max pooling, bilinear upsampling
    with skip connections, and a residual output. Its receptive field exceeds the training crop, and it has no global
    pooling or normalization, so it sees the whole crop only through its convolutions."""

    def __init__(self, chs=(16, 32, 48, 64, 64), film=False):
        super().__init__()
        self.film = make_cond(film, chs[0], 112)
        blk = lambda a, b: nn.ModuleList([nn.Conv2d(a, b, 3, padding=1), nn.Conv2d(b, b, 3, padding=1)])
        self.enc = nn.ModuleList([blk(3 if i == 0 else chs[i - 1], c) for i, c in enumerate(chs)])
        self.dec = nn.ModuleList([blk(chs[i + 1] + chs[i], chs[i]) for i in range(len(chs) - 1)])
        self.tail = nn.Conv2d(chs[0], 3, 1)

    def forward(self, x):
        skips, f = [], x
        for i, (c1, c2) in enumerate(self.enc):
            if i > 0:
                f = F.max_pool2d(f, 2)
            f = F.relu(c1(f))
            if i == 0 and self.film is not None:
                f = self.film(x, f)
            f = F.relu(c2(f))
            skips.append(f)
        for i in range(len(self.dec) - 1, -1, -1):
            c1, c2 = self.dec[i]
            f = F.interpolate(f, size=skips[i].shape[-2:], mode='bilinear', align_corners=False)
            f = F.relu(c2(F.relu(c1(torch.cat([f, skips[i]], 1)))))
        return x + self.tail(f)


class _ColourBranch(nn.Module):
    """Multi-branch colour module of FA+Net: the features are split into four groups; three groups are expanded,
    instance-normalized and projected back, and the fourth group receives their sum."""

    def __init__(self, nf):
        super().__init__()
        g = nf // 4
        self.expand = nn.ModuleList([nn.Conv2d(g, 4 * g, 1, bias=False) for _ in range(3)])
        self.norm = nn.ModuleList([nn.InstanceNorm2d(4 * g, affine=True) for _ in range(3)])
        self.reduce = nn.ModuleList([nn.Conv2d(4 * g, g, 1, bias=False) for _ in range(3)])

    def forward(self, x):
        parts = x.chunk(4, 1)
        ys = [r(n(e(p))) for p, e, n, r in zip(parts[:3], self.expand, self.norm, self.reduce)]
        return torch.cat(ys + [ys[0] + ys[1] + ys[2] + parts[3]], 1)


class _PyramidBranch(nn.Module):
    """Multi-scale pyramid module of FA+Net: average pooling with windows of 128, 64 and 32 pixels, one map per
    scale, concatenated with the features and fused by a 3x3 convolution with tanh."""

    def __init__(self, nf):
        super().__init__()
        self.conv = nn.Conv2d(nf, nf, 3, padding=1)
        self.scales = nn.ModuleList([nn.Conv2d(nf, 1, 1) for _ in range(3)])
        self.fuse = nn.Conv2d(nf + 3, nf, 3, padding=1)

    def forward(self, x):
        d = F.relu(self.conv(x))
        maps = [F.interpolate(F.relu(c(F.avg_pool2d(d, k))), size=d.shape[-2:], mode='nearest')
                for c, k in zip(self.scales, (128, 64, 32))]
        return torch.tanh(self.fuse(torch.cat(maps + [d], 1)))


class _SpectralMix(nn.Module):
    """Fusion module of FA+Net: the sum of both branches is split into magnitude and sign phase, each is passed
    through a pointwise perceptron, recombined, transformed by an inverse real FFT as in the released model, and mixed
    with the sum (weight 0.1)."""

    def __init__(self, nf):
        super().__init__()
        mlp = lambda: nn.Sequential(nn.Conv2d(nf, 2 * nf, 1), nn.LeakyReLU(0.1, inplace=True), nn.Conv2d(2 * nf, nf, 1))
        self.mag, self.pha = mlp(), mlp()
        self.out = nn.Conv2d(nf, nf, 1)

    def forward(self, a, b):
        m = a + b
        with torch.autocast('cuda', enabled=False):
            mf = m.float() + 1e-8
            mag, pha = self.mag(mf.abs()), self.pha(torch.atan2(torch.zeros_like(mf), mf))
            spec = torch.complex(mag * torch.cos(pha), mag * torch.sin(pha))
            sp = torch.fft.irfft2(spec, s=mf.shape[-2:], norm='backward').abs() + 1e-8
            y = self.out(0.1 * sp + 0.9 * mf)
        return y.to(m.dtype)


class FAPlusNet(nn.Module):
    """FA+Net (Jiang et al., BMVC 2023; about 9K parameters), written for this study from the paper and the
    architecture of the released model: a pointwise input layer, a colour branch with instance normalization and a
    multi-scale pyramid branch, a spectral fusion, a second colour module, pixel attention, and a pointwise output
    layer. The auxiliary output head of the original, used only by its training loss, is omitted."""

    def __init__(self, nf=16, film=False):
        super().__init__()
        self.film = make_cond(film, nf, 112)
        self.inp = nn.Conv2d(3, nf, 1)
        self.colour1, self.pyramid, self.mix = _ColourBranch(nf), _PyramidBranch(nf), _SpectralMix(nf)
        self.mid = nn.Conv2d(nf, nf, 1)
        self.colour2 = _ColourBranch(nf)
        self.pa = nn.Sequential(nn.Conv2d(nf, nf // 8, 1), nn.ReLU(inplace=True), nn.Conv2d(nf // 8, 1, 1), nn.Sigmoid())
        self.out = nn.Conv2d(nf, 3, 1)

    def forward(self, x):
        f = self.inp(x)
        if self.film is not None:
            f = self.film(x, f)
        m = F.relu(self.mix(self.colour1(f), self.pyramid(f)))
        g = self.colour2(self.mid(m))
        return self.out(F.relu(g * self.pa(g)))


CONFIGS = {
    # name: (front end, kwargs)
    'backbone': (None, {}),
    'full': ('physics', {}),
    'no_veil': ('physics', {'veil': False}),
    'no_detail': ('physics', {'detail': 'none'}),
    'detail_channel': ('physics', {'detail': 'channel'}),
    'free_range': ('physics', {'shared_range': False}),
    'generic': ('generic', {}),
    'suw_backbone': (None, {'backbone': 'suw'}),
    'suw_full': ('physics', {'backbone': 'suw'}),
    'suw_generic': ('generic', {'backbone': 'suw'}),
    'uw_backbone': (None, {'backbone': 'uw'}),
    'uw_full': ('physics', {'backbone': 'uw'}),
    'uw_generic': ('generic', {'backbone': 'uw'}),
    'suw_full_l3': ('physics', {'backbone': 'suw', 'levels': 3}),
    'suw_no_veil': ('physics', {'backbone': 'suw', 'veil': False}),
    'suw_no_detail': ('physics', {'backbone': 'suw', 'detail': 'none'}),
    'suw_detail_channel': ('physics', {'backbone': 'suw', 'detail': 'channel'}),
    'suw_free_range': ('physics', {'backbone': 'suw', 'shared_range': False}),
}
# second round (design_rule.md, second amendment): detail candidates, controls and a classical front end
for _bb in ('suw', 'uw'):
    for _d in ('none', 'channel', 'phys', 'shared'):
        CONFIGS[f'{_bb}_detail_{_d}'] = ('physics', {'backbone': _bb, 'detail': _d})
        CONFIGS[f'{_bb}_affine_{_d}'] = ('physics', {'backbone': _bb, 'detail': _d, 'control': 'affine'})
        CONFIGS[f'{_bb}_fixed_{_d}'] = ('physics', {'backbone': _bb, 'detail': _d, 'control': 'fixed'})
    CONFIGS[f'{_bb}_gw'] = ('greyworld', {'backbone': _bb})
for _d in ('none', 'channel', 'phys', 'shared'):
    CONFIGS[f'hyb_detail_{_d}'] = ('physics', {'detail': _d})
# third round of controls: global-only correction, correction in the pixel domain, smooth low-pass instead of Haar
for _bb in ('suw', 'uw'):
    CONFIGS[f'{_bb}_gaffine'] = ('physics', {'backbone': _bb, 'detail': 'none', 'control': 'gaffine'})
    CONFIGS[f'{_bb}_pixaffine'] = ('physics', {'backbone': _bb, 'detail': 'none', 'control': 'pixaffine'})
    CONFIGS[f'{_bb}_smooth'] = ('physics', {'backbone': _bb, 'detail': 'none', 'split': 'smooth'})
# fourth round: an in-network global branch for the lightweight networks, and FA+Net (2023) as a recent compact network
for _bb in ('suw', 'uw'):
    CONFIGS[f'{_bb}_film'] = (None, {'backbone': _bb, 'film': True})
# compact U-Net with a large receptive field (sixth round)
CONFIGS['un_backbone'] = (None, {'backbone': 'un'})
CONFIGS['un_film'] = (None, {'backbone': 'un', 'film': True})
CONFIGS['un_detail_none'] = ('physics', {'backbone': 'un', 'detail': 'none'})
CONFIGS['un_gaffine'] = ('physics', {'backbone': 'un', 'detail': 'none', 'control': 'gaffine'})
# factorial: a front end and the in-network branch together (sixth round)
for _bb, _wpc in (('suw', 'suw_wpc_film'), ('uw', 'uw_wpc_film')):
    CONFIGS[_wpc] = ('physics', {'backbone': _bb, 'detail': 'none', 'film': True})
    CONFIGS[f'{_bb}_affine_film'] = ('physics', {'backbone': _bb, 'detail': 'none', 'control': 'affine', 'film': True})
CONFIGS['fa_backbone'] = (None, {'backbone': 'fa'})
CONFIGS['fa_film'] = (None, {'backbone': 'fa', 'film': True})
# round 8: the branch moved to the image (input-level modulation, no loss on its output) and a linear shift of the
# first feature map by the input statistics (constant input channels)
for _bb in ('suw', 'uw'):
    CONFIGS[f'{_bb}_inmod'] = ('inmod', {'backbone': _bb})
    CONFIGS[f'{_bb}_shift'] = (None, {'backbone': _bb, 'film': 'shift'})
# method paper (2026-12-09): GCM from the six image statistics only, a CSRNet-style learned condition network, and the
# statistics applied to the image without the channel maxima
for _bb in ('suw', 'uw'):
    CONFIGS[f'{_bb}_filmimg'] = (None, {'backbone': _bb, 'film': 'img'})
    CONFIGS[f'{_bb}_cond'] = (None, {'backbone': _bb, 'film': 'cond'})
    CONFIGS[f'{_bb}_inmod6'] = ('inmod6', {'backbone': _bb})
CONFIGS['fa_detail_none'] = ('physics', {'backbone': 'fa', 'detail': 'none'})
CONFIGS['fa_affine_none'] = ('physics', {'backbone': 'fa', 'detail': 'none', 'control': 'affine'})
CONFIGS['fa_gaffine'] = ('physics', {'backbone': 'fa', 'detail': 'none', 'control': 'gaffine'})
# ablations of the selected variant (detail='none')
CONFIGS['suw_none_noveil'] = ('physics', {'backbone': 'suw', 'detail': 'none', 'veil': False})
CONFIGS['suw_none_freerange'] = ('physics', {'backbone': 'suw', 'detail': 'none', 'shared_range': False})


class Enhancer(nn.Module):
    def __init__(self, config='full'):
        super().__init__()
        front, kw = CONFIGS[config]
        kw = dict(kw)
        bb = kw.pop('backbone', 'guo')
        film = kw.pop('film', False)
        if front == 'physics':
            self.front = WaveletPhysicalCompensation(**kw)
        elif front == 'generic':
            self.front = GenericFrontEnd(width=kw.get('width', 6))
        elif front == 'greyworld':
            self.front = GreyWorldFront()
        elif front == 'inmod':
            self.front = InputModulation()
        elif front == 'inmod6':   # 2026-12-09: the six image statistics of GCM only (no channel maxima), size-matched
            self.front = InputModulation(width=468, use_max=False)
        else:
            self.front = None
        if bb == 'guo' and Backbone is None:
            raise ImportError('the hybrid network needs https://github.com/CXH-Research/GuidedHybSensUIR cloned next to this folder')
        if film:
            self.backbone = {'suw': ShallowUWNet, 'uw': UWCNN, 'un': CompactUNet, 'fa': FAPlusNet}[bb](film=film)
        else:
            self.backbone = {'guo': Backbone, 'suw': ShallowUWNet, 'uw': UWCNN, 'fa': FAPlusNet, 'un': CompactUNet}[bb]()

    def forward(self, x):
        if self.front is None:
            return self.backbone(x), None, {}
        with torch.autocast('cuda', enabled=False):
            j0, aux = self.front(x.float())
        return self.backbone(j0), j0, aux


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


if __name__ == '__main__':
    from thop import profile
    for c in CONFIGS:
        m = Enhancer(c).eval()
        x = torch.rand(1, 3, 256, 256)
        macs, params = profile(m, inputs=(x,), verbose=False)
        fp = count_params(m.front) if m.front is not None else 0
        print(f'{c:12s} params {count_params(m):9d} front {fp:6d} MACs {macs / 1e9:.4f} G')
