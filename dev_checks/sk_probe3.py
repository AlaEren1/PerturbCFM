import time, warnings, logging
import numpy as np, ot
from perturb_cfm import metrics as X
logging.basicConfig(level=logging.WARNING)
rng = np.random.default_rng(8)
m = X.OptimalTransportMetrics(reg=0.05)
x = rng.normal(size=(300, 3))
eps = 0.05 * ot.dist(x, x).mean()
def timed(label, f):
    t0 = time.time(); v = f(); print(f"{label:34s} {time.time()-t0:7.2f}s  value={v:.5f}", flush=True)
timed("S(x,x)", lambda: m.sinkhorn_divergence(x, x, eps))
y0 = rng.normal(size=(300, 3))
timed("S(x,y0)", lambda: m.sinkhorn_divergence(x, y0, eps))
timed("entropic_cost(x,x)", lambda: m.entropic_cost(x, x, eps))
timed("entropic_cost(x,y0)", lambda: m.entropic_cost(x, y0, eps))
timed("entropic_cost(y0,y0)", lambda: m.entropic_cost(y0, y0, eps))
for d in (0.5, 1.0, 2.0):
    timed(f"S(x,y0+{d})", lambda: m.sinkhorn_divergence(x, y0 + np.array([d, 0, 0]), eps))
