import torch, manifolds
from models.decoders import MLRPoincare

m = manifolds.PoincareBall(); c = torch.tensor([1.0])
x = m.proj(m.expmap0(torch.randn(100, 16) * 0.5, c), c)
ref  = MLRPoincare(16, 7, c, m, fast=False)
fast = MLRPoincare(16, 7, c, m, fast=True)
fast.load_state_dict(ref.state_dict())
y1, y2 = ref(x), fast(x)
print(y1.shape, (y1 - y2).abs().max())    # expect [100, 7] and ~1e-5 or smaller
y1.sum().backward(); print(ref.a.grad.abs().sum() > 0)