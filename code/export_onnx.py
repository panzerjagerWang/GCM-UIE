"""Export the timed configurations to ONNX with fixed input sizes for TensorRT timing on a Jetson Orin NX.
python export_onnx.py OUTDIR"""
import os, sys, torch
from model import Enhancer
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
configs = ['suw_backbone', 'suw_no_detail', 'suw_film', 'suw_gaffine', 'uw_backbone', 'uw_detail_none', 'uw_film', 'uw_gaffine',
           'backbone', 'hyb_detail_none']   # FA+Net uses complex tensors, which ONNX cannot export
class Out(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x): return self.m(x)[0]
class Front(torch.nn.Module):   # WPC front end alone: returns the compensated image J0
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x): return self.m(x)[1]
for h, w in ((256, 256), (576, 1024)):
    x = torch.rand(1, 3, h, w)
    for c in configs + ['front']:
        m = Enhancer('suw_no_detail' if c == 'front' else c).eval()
        mod = Front(m) if c == 'front' else Out(m)
        f = os.path.join(out, f'{c}_{h}x{w}.onnx')
        try:
            with torch.no_grad():
                torch.onnx.export(mod, x, f, opset_version=17, input_names=['input'], output_names=['output'], dynamo=False)
            print('ok', f, os.path.getsize(f))
        except Exception as e:
            print('FAIL', c, h, w, type(e).__name__, str(e)[:200])
