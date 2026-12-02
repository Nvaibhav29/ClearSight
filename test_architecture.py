import sys, torch
sys.path.insert(0, '.')

print('=== Testing ClearSight Architecture (no weights download needed) ===\n')

# Test CAFM
from src.model.cafm import CAFM, MultiStageCAFM
cafm = CAFM(256, 4, 64)
feats = torch.randn(2, 256, 20, 20)
z     = torch.rand(2, 4)
out   = cafm(feats, z)
assert out.shape == feats.shape
diff  = (out - feats).abs().mean().item()
print(f'[OK] CAFM: identity init deviation = {diff:.6f} (should be ~0)')

ms = MultiStageCAFM([64, 128, 256, 256], 4)
fl = [torch.randn(2, 64, 40, 40), torch.randn(2, 128, 20, 20),
      torch.randn(2, 256, 10, 10), torch.randn(2, 256, 5, 5)]
mo = ms(fl, z)
print(f'[OK] MultiStageCAFM: {len(mo)} stages, shapes={[list(m.shape) for m in mo]}')

# Test ConditionEstimator
from src.model.condition_estimator import ConditionEstimator
est = ConditionEstimator(4)
imgs = torch.rand(2, 3, 640, 640)
z_out = est(imgs)
assert z_out.shape == (2, 4)
assert (z_out >= 0).all() and (z_out <= 1).all()
names = est.infer_condition_name(z_out)
print(f'[OK] ConditionEstimator: z={z_out[0].detach().tolist()}')
print(f'     Detected conditions: {names}')

# Test all degradation modes
import numpy as np
from src.degradation.weather import degrade_image
img = (np.random.rand(480, 640, 3) * 255).astype(np.uint8)
print()
print('[Degradation pipeline]')
for cond in ['fog', 'rain', 'low_light', 'glare', 'mixed', 'clean']:
    out_img, name, sev = degrade_image(img, condition=cond, severity=0.6, p=1.0)
    assert out_img.dtype == np.float32
    assert 0.0 <= out_img.min() and out_img.max() <= 1.0
    print(f'  [OK] {cond:<10s}: mean={out_img.mean():.3f}  std={out_img.std():.3f}')

print()
print('=== ALL TESTS PASSED ===')
print('Next step (requires network): python demo.py --image your_image.jpg --save')
