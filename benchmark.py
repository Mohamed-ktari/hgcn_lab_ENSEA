import sys, time, torch, manifolds
from models.decoders import MLRPoincare, MLRLorentz

N = int(sys.argv[1]); d = int(sys.argv[2]); K = int(sys.argv[3]); name = sys.argv[4]
dev = 'cuda:0'
m = manifolds.PoincareBall()
c = torch.tensor([1.0], device=dev)
x = m.proj(m.expmap0(torch.randn(N, d, device=dev) * 0.5, c), c)

mods = {
    'linear':          lambda: torch.nn.Linear(d, K),
    'poincare_ref':    lambda: MLRPoincare(d, K, c, m, fast=False),
    'poincare_fast':   lambda: MLRPoincare(d, K, c, m, fast=True),
    'lorentz_literal': lambda: MLRLorentz(d, K, c, m, fast=False),
    'lorentz_fast':    lambda: MLRLorentz(d, K, c, m, fast=True),
}
mod = mods[name]().to(dev)
inp = m.logmap0(x, c) if name == 'linear' else x

def step():
    mod.zero_grad()
    mod(inp).sum().backward()

for _ in range(20):
    step()                                   # warm-up
torch.cuda.synchronize()
t0 = time.time()
for _ in range(200):
    with torch.no_grad():
        mod(inp)
torch.cuda.synchronize(); fwd = (time.time() - t0) / 200 * 1e3
t0 = time.time()
for _ in range(200):
    step()
torch.cuda.synchronize(); tot = (time.time() - t0) / 200 * 1e3
peak = torch.cuda.max_memory_allocated() / 2**20
print('%-16s N=%d d=%d K=%d  fwd %.3f ms  fwd+bwd %.3f ms  peak %.1f MB'
      % (name, N, d, K, fwd, tot, peak))