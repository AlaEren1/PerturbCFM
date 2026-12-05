import time, warnings
import numpy as np, ot
warnings.simplefilter("ignore")
rng = np.random.default_rng(0)
def cost_of(plan, M, eps, n, m):
    with np.errstate(divide="ignore", invalid="ignore"):
        plogp = np.where(plan > 0, plan*np.log(plan), 0).sum()
    return (plan*M).sum() + eps*(plogp + np.log(n)+np.log(m))
for (n, d) in [(100, 10), (200, 30), (300, 3)]:
    x = rng.normal(size=(n, d)); y = rng.normal(size=(n, d)) + 0.5
    M = ot.dist(x, y); eps = 0.05*M.mean()
    a = np.full(n, 1/n)
    # tight reference in log domain
    t0 = time.time(); Pref = ot.sinkhorn(a, a, M, eps, method="sinkhorn_log", numItermax=20000, stopThr=1e-12); tref = time.time()-t0
    ref = cost_of(Pref, M, eps, n, n)
    print(f"n={n} d={d} eps={eps:.3f} ref cost {ref:.5f} (log-domain, {tref:.1f}s)")
    for thr in (1e-9, 1e-7, 1e-6):
        for method in ("sinkhorn", "sinkhorn_log"):
            for it in (500, 2000, 5000):
                t0 = time.time()
                P, lg = ot.sinkhorn(a, a, M, eps, method=method, numItermax=it, stopThr=thr, log=True)
                el = time.time()-t0
                err = max(np.abs(P.sum(1)-a).max(), np.abs(P.sum(0)-a).max())
                print(f"  thr={thr:g} {method:13s} maxit={it:5d} iters={lg['niter']:5d} time={el:6.2f}s marg_err/a={err/a[0]:.1e} cost_err={abs(cost_of(P,M,eps,n,n)-ref):.2e}")
            if method == "sinkhorn": pass
