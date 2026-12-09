sizes = [(2708, 16, 7), (50000, 16, 7), (50000, 128, 40)]

flops = {
    'linear':          lambda N, d, K: 2*N*d*K + N*K,
    'poincare_ref':    lambda N, d, K: 10*N*K*d + 45*N*K,
    'poincare_fast':   lambda N, d, K: 4*N*d*K + 2*N*d + 45*N*K,
    'lorentz_literal': lambda N, d, K: 2*N*d*K + 6*N*d + 14*N*K + 3*K*d,
    'lorentz_fast':    lambda N, d, K: 2*N*d*K + 6*N*d + 14*N*K,
}

# measured fwd+bwd times in ms, from benchmark_results.txt
times = {
    'linear':          [0.221, 0.396, 0.667],
    'poincare_ref':    [2.751, 5.941, 117.987],
    'poincare_fast':   [3.104, 3.199, 6.109],
    'lorentz_literal': [1.614, 1.720, 3.111],
    'lorentz_fast':    [1.199, 1.210, 3.062],
}

for i, (N, d, K) in enumerate(sizes):
    print('N=%d d=%d K=%d' % (N, d, K))
    print('%-16s %12s %14s %12s' % ('variant', 'fwd MFLOPs', 'fwd+bwd MFLOPs', 'GFLOP/s'))
    for name, f in flops.items():
        fwd = f(N, d, K)
        tot = 3 * fwd                      # assumption: backward ~ 2x forward
        gflops = tot / (times[name][i] * 1e-3) / 1e9
        print('%-16s %12.2f %14.2f %12.1f' % (name, fwd / 1e6, tot / 1e6, gflops))
    print()