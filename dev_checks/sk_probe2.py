import time, warnings
import numpy as np, ot
warnings.simplefilter("ignore")
rng = np.random.default_rng(0)
n = 300
x = rng.normal(size=(n, 3)); y0 = rng.normal(size=(n, 3))
eps = 0.05 * ot.dist(x, x).mean()
a = np.full(n, 1/n)
def cost_of(P, M):
    with np.errstate(divide="ignore", invalid="ignore"):
        plogp = np.where(P > 0, P*np.log(P), 0).sum()
    return (P*M).sum() + eps*(plogp + 2*np.log(n))
for shift in (0.5, 1.0, 2.0):
    y = y0 + np.array([shift, 0, 0]); M = ot.dist(x, y)
    print(f"shift={shift} eps={eps:.3f} max(M)/eps={M.max()/eps:.0f} mean(M)/eps={M.mean()/eps:.0f}")
    ref = None
    for method, it in (("sinkhorn_log", 20000), ("sinkhorn", 2000), ("sinkhorn", 20000), ("sinkhorn_log", 2000), ("sinkhorn_epsilon_scaling", 2000)):
        t0 = time.time()
        try:
            P, lg = ot.sinkhorn(a, a, M, eps, method=method, numItermax=it, stopThr=1e-7, log=True)
        except Exception as e:
            print("  ", method, it, "ERR", str(e)[:60]); continue
        el = time.time() - t0
        err = max(np.abs(P.sum(1)-a).max(), np.abs(P.sum(0)-a).max())/a[0]
        c = cost_of(P, M)
        if ref is None: ref = c
        print(f"   {method:26s} maxit={it:6d} iters={lg.get('niter', -1):6} time={el:6.2f}s rel_marg_err={err:.1e} cost={c:.5f} (diff vs first {c-ref:+.1e})")
