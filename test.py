# import torch, manifolds
# from models.decoders import MLRPoincare

# m = manifolds.PoincareBall(); c = torch.tensor([1.0])
# x = m.proj(m.expmap0(torch.randn(100, 16) * 0.5, c), c)
# ref  = MLRPoincare(16, 7, c, m, fast=False)
# fast = MLRPoincare(16, 7, c, m, fast=True)
# fast.load_state_dict(ref.state_dict())
# y1, y2 = ref(x), fast(x)
# print(y1.shape, (y1 - y2).abs().max())    # expect [100, 7] and ~1e-5 or smaller
# y1.sum().backward(); print(ref.a.grad.abs().sum() > 0)

import torch, manifolds
from models.decoders import MLRLorentz

m = manifolds.PoincareBall(); c = torch.tensor([1.0])
x = m.proj(m.expmap0(torch.randn(100, 16) * 0.5, c), c)

h = m.to_hyperboloid(x, c)
lor = -h[:, 0] ** 2 + (h[:, 1:] ** 2).sum(-1)
print('constraint', (lor + 1 / c).abs().max())        # expect ~1e-5 or smaller

fast = MLRLorentz(16, 7, c, m, fast=True)
lit = MLRLorentz(16, 7, c, m, fast=False)
lit.load_state_dict(fast.state_dict())
fast.a.data.normal_(0, 0.5); lit.a.data.copy_(fast.a.data)   # non-trivial a
y1, y2 = fast(x), lit(x)
print(y1.shape, (y1 - y2).abs().max())                  # expect [100, 7] and ~1e-5
y1.sum().backward(); print(fast.z.grad.abs().sum() > 0, fast.a.grad.abs().sum() > 0)