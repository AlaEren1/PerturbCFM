import torch
from torchdiffeq import odeint
z0 = torch.randn(37, 16)
f = lambda t, z: torch.zeros_like(z)
grid = torch.tensor([0.0, 1.0])
for m in ("dopri5",):
    out = odeint(f, z0, grid, rtol=1e-4, atol=1e-5, method=m)
    print(m, "max abs diff", (out[-1] - z0).abs().max().item(), "equal", torch.equal(out[-1], z0), "first==z0", torch.equal(out[0], z0))
z64 = z0.double()
out = odeint(f, z64, grid.double(), rtol=1e-6, atol=1e-8, method="dopri5")
print("float64 diff", (out[-1]-z64).abs().max().item())
