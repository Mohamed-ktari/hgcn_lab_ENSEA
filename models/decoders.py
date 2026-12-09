"""Graph decoders."""
import manifolds
import torch.nn as nn
import torch.nn.functional as F
import torch

from layers.att_layers import GraphAttentionLayer
from layers.layers import GraphConvolution, Linear


class Decoder(nn.Module):
    """
    Decoder abstract class for node classification tasks.
    """

    def __init__(self, c):
        super(Decoder, self).__init__()
        self.c = c

    def decode(self, x, adj):
        if self.decode_adj:
            input = (x, adj)
            probs, _ = self.cls.forward(input)
        else:
            probs = self.cls.forward(x)
        return probs


class GCNDecoder(Decoder):
    """
    Graph Convolution Decoder.
    """

    def __init__(self, c, args):
        super(GCNDecoder, self).__init__(c)
        act = lambda x: x
        self.cls = GraphConvolution(args.dim, args.n_classes, args.dropout, act, args.bias)
        self.decode_adj = True


class GATDecoder(Decoder):
    """
    Graph Attention Decoder.
    """

    def __init__(self, c, args):
        super(GATDecoder, self).__init__(c)
        self.cls = GraphAttentionLayer(args.dim, args.n_classes, args.dropout, F.elu, args.alpha, 1, True)
        self.decode_adj = True


class LinearDecoder(Decoder):
    """
    MLP Decoder for Hyperbolic/Euclidean node classification models.
    """

    def __init__(self, c, args):
        super(LinearDecoder, self).__init__(c)
        self.manifold = getattr(manifolds, args.manifold)()
        self.input_dim = args.dim
        self.output_dim = args.n_classes
        self.bias = args.bias
        self.cls = Linear(self.input_dim, self.output_dim, args.dropout, lambda x: x, self.bias)
        self.decode_adj = False

    def decode(self, x, adj):
        h = self.manifold.proj_tan0(self.manifold.logmap0(x, c=self.c), c=self.c)
        return super(LinearDecoder, self).decode(h, adj)

    def extra_repr(self):
        return 'in_features={}, out_features={}, bias={}, c={}'.format(
                self.input_dim, self.output_dim, self.bias, self.c
        )

if hasattr(torch, 'asinh'):
    _asinh = torch.asinh
else:  # torch < 1.6
    def _asinh(x):
        return torch.sign(x) * torch.log(x.abs() + torch.sqrt(x * x + 1))


class MLRPoincare(nn.Module):
    """Poincare-ball MLR logits, Eq. (25). Returns unnormalized scores [N, K]."""

    def __init__(self, in_dim, n_classes, c, manifold, fast=False):
        super(MLRPoincare, self).__init__()
        self.c = c
        self.manifold = manifold
        self.fast = fast
        # p_k = expmap0(p_tan_k) always lies in the ball
        self.p_tan = nn.Parameter(torch.empty(n_classes, in_dim))
        # a_k lives in T_{p_k}B ~ R^d, so it is a free Euclidean vector
        self.a = nn.Parameter(torch.empty(n_classes, in_dim))
        nn.init.normal_(self.p_tan, std=1e-2)
        nn.init.normal_(self.a, std=in_dim ** -0.5)

    def _wa_w2(self, x, p):
        """<(-p_k) (+)_c x, a_k> and ||(-p_k) (+)_c x||^2, both [N, K]."""
        c, a = self.c, self.a
        if not self.fast:  # reference version, materializes [N, K, d]
            w = self.manifold.mobius_add(-p.unsqueeze(0), x.unsqueeze(1), c, dim=-1)
            return (w * a.unsqueeze(0)).sum(-1), w.pow(2).sum(-1)
        # closed form with matmuls only: u = -p, v = x, u(+)v = (A u + B v) / D
        u2 = (p * p).sum(-1)                 # [K]
        v2 = (x * x).sum(-1, keepdim=True)   # [N, 1]
        uv = -(x @ p.t())                    # [N, K]
        ua = -(p * a).sum(-1)                # [K]
        va = x @ a.t()                       # [N, K]
        A = 1 + 2 * c * uv + c * v2
        B = 1 - c * u2
        D = (1 + 2 * c * uv + c ** 2 * u2 * v2).clamp_min(1e-15)
        wa = (A * ua + B * va) / D
        w2 = (A ** 2 * u2 + 2 * A * B * uv + B ** 2 * v2) / D ** 2
        return wa, w2

    def forward(self, x):
        c = self.c
        sqrt_c = c ** 0.5
        p = self.manifold.proj(self.manifold.expmap0(self.p_tan, c), c)   # [K, d]
        wa, w2 = self._wa_w2(x, p)
        a_norm = self.a.norm(dim=-1).clamp_min(1e-15)                      # [K]
        lam = 2. / (1. - c * p.pow(2).sum(-1)).clamp_min(1e-5)             # [K]
        arg = 2 * sqrt_c * wa / ((1. - c * w2).clamp_min(1e-5) * a_norm)
        return lam * a_norm / sqrt_c * _asinh(arg)


class MLRPoincareDecoder(Decoder):
    def __init__(self, c, args):
        super(MLRPoincareDecoder, self).__init__(c)
        self.manifold = getattr(manifolds, args.manifold)()
        self.input_dim, self.output_dim = args.dim, args.n_classes
        self.cls = MLRPoincare(args.dim, args.n_classes, c, self.manifold,
                               fast=bool(getattr(args, 'mlr_fast', 0)))
        self.decode_adj = False

    def decode(self, x, adj):
        x = self.manifold.proj(x, c=self.c)
        return self.cls(x)




class MLRLorentz(nn.Module):
    """Lorentz MLR logits, Eq. (4). Input: Poincare points [N, d]. Output: [N, K]."""

    def __init__(self, in_dim, n_classes, c, manifold, fast=True):
        super(MLRLorentz, self).__init__()
        self.c = c
        self.manifold = manifold      # PoincareBall: provides to_hyperboloid
        self.fast = fast
        self.z = nn.Parameter(torch.empty(n_classes, in_dim))   # z_k in R^d
        self.a = nn.Parameter(torch.zeros(n_classes))           # a_k in R
        nn.init.normal_(self.z, std=in_dim ** -0.5)
        nn.init.normal_(self.a, std=1e-2)

    def forward(self, x):
        c = self.c
        sqrt_c = c ** 0.5
        h = self.manifold.to_hyperboloid(x, c)       # [N, d+1], time coordinate first
        x_t, x_s = h[:, 0:1], h[:, 1:]               # [N, 1], [N, d]
        z_norm = self.z.norm(dim=-1).clamp_min(1e-15)                 # [K]
        ch, sh = torch.cosh(sqrt_c * self.a), torch.sinh(sqrt_c * self.a)   # [K]
        num = ch * (x_s @ self.z.t()) - (sh * z_norm) * x_t           # [N, K]
        if self.fast:
            den = z_norm                                              # simplified
        else:                                                         # literal Eq. (4)
            den = ((ch.unsqueeze(-1) * self.z).pow(2).sum(-1) - (sh * z_norm) ** 2).clamp_min(1e-15).sqrt()
        return _asinh(sqrt_c * num / den) / sqrt_c


class MLRLorentzDecoder(Decoder):
    def __init__(self, c, args):
        super(MLRLorentzDecoder, self).__init__(c)
        self.manifold = getattr(manifolds, args.manifold)()
        self.input_dim, self.output_dim = args.dim, args.n_classes
        self.cls = MLRLorentz(args.dim, args.n_classes, c, self.manifold)
        self.decode_adj = False

    def decode(self, x, adj):
        x = self.manifold.proj(x, c=self.c)
        return self.cls(x)


mlr2decoder = {'mlr_poincare': MLRPoincareDecoder,
               'mlr_lorentz': MLRLorentzDecoder}

model2decoder = {
    'GCN': GCNDecoder,
    'GAT': GATDecoder,
    'HNN': LinearDecoder,
    'HGCN': LinearDecoder,
    'MLP': LinearDecoder,
    'Shallow': LinearDecoder,
}

