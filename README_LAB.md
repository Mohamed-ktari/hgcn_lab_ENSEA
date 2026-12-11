# Hyperbolic MLR decoders for HGCN (Lab: Hardware and Signal Processing)

This repository is a fork of [HazyResearch/hgcn](https://github.com/HazyResearch/hgcn) (Hyperbolic Graph Convolutional Networks, PyTorch). The original README is kept as `README.md`. This file describes only what was added for the lab.

## 1. What was done

The original HGCN node-classification decoder maps embeddings to the tangent space (`logmap0`) and applies a Euclidean linear layer. We added two **hyperbolic multiclass logistic regression (MLR)** decoders that classify directly on the manifold:

| Decoder (`--decoder`) | Description |
|---|---|
| `linear` (default) | Original decoder, used as the baseline |
| `mlr_poincare` | MLR on the Poincaré ball, Eq. (25) of the handout |
| `mlr_lorentz` | MLR on the Lorentz model, Eq. (4). The encoder output is first converted from the Poincaré ball to the hyperboloid |

Efficiency work (Task 3):
- **Poincaré MLR** has a reference version (builds an `N x C x d` tensor) and a fast version (`--mlr-fast 1`) that expands the Möbius addition algebraically and only needs matrix products and `N x C` tensors.
- **Lorentz MLR** has a literal version and a fast version where the denominator of Eq. (4) is simplified to `||z_k||` (since `cosh^2 - sinh^2 = 1`).

Only node classification (`--task nc`) is concerned. Link prediction is unchanged.

## 2. Code structure

```
hgcn/
├── train.py               # training loop (full batch, early stopping)
├── config.py              # command-line arguments (+ new --decoder, --mlr-fast)
├── set_env.sh             # sets DATAPATH, LOG_DIR, PYTHONPATH
├── models/
│   ├── base_models.py     # NCModel / LPModel   [MODIFIED: decoder selection]
│   ├── encoders.py        # HGCN, GCN, GAT, ...
│   └── decoders.py        # decoders            [MODIFIED: MLR layers added]
├── layers/                # hyperbolic layers, attention layers
├── manifolds/             # poincare.py, hyperboloid.py, euclidean.py
├── optimizers/            # RiemannianAdam
├── utils/                 # data loading, training and evaluation utilities
├── data/                  # cora, pubmed, disease, airport
├── results/                  # the computed results
│
│
├── run_seeds.sh           # [NEW] 5 seeds for one dataset and one decoder
├── summarize.py           # [NEW] mean/std tables from the logs
├── test.py                # [NEW] numerical checks of the MLR layers
├── benchmark.py           # [NEW] time and peak memory of one decoder variant
├── bench_all.sh           # [NEW] runs benchmark.py for all variants and sizes
└── flops.py               # [NEW] analytic FLOP counts and throughput
```

### Modified files

| File | Change |
|---|---|
| `models/decoders.py` | New classes `MLRPoincare`, `MLRLorentz`, `MLRPoincareDecoder`, `MLRLorentzDecoder`; dictionary `mlr2decoder`; fallback `_asinh` (PyTorch 1.0.1 has no `torch.asinh`) |
| `models/base_models.py` | `NCModel.__init__` chooses the decoder from `--decoder` |
| `config.py` | New options `--decoder` and `--mlr-fast` |

With the default `--decoder linear` the behaviour of the original code is unchanged.

### Main classes (`models/decoders.py`)

- `MLRPoincare(in_dim, n_classes, c, manifold, fast)`: parameters `p_tan` (K x d, mapped with `expmap0` so that `p_k` stays in the ball) and `a` (K x d). The helper `_wa_w2` computes `<(-p_k) ⊕_c x, a_k>` and `||(-p_k) ⊕_c x||^2` for all nodes and classes.
- `MLRLorentz(in_dim, n_classes, c, manifold, fast)`: parameters `z` (K x d) and `a` (K). It calls `PoincareBall.to_hyperboloid` and uses the curvature `K = -c`.
- Both return **raw logits** `[N, n_classes]`. The `log_softmax` and the NLL loss are applied afterwards in `NCModel`.

## 3. Setup

Python 3.6 and PyTorch 1.0.1 (the versions pinned by the repository).

```bash
conda env create -f environment.yml     # or: pip install -r requirements.txt
conda activate hgcn
source set_env.sh                       # required in every new shell (sets DATAPATH, ...)
echo $DATAPATH                          # must print the path to data/
```

Run all commands from the repository root.

## 4. How to run

### Single training run

```bash
python train.py --task nc --dataset disease_nc --model HGCN --dim 16 --lr 0.01 \
  --num-layers 2 --act relu --bias 1 --dropout 0 --weight-decay 0 \
  --manifold PoincareBall --log-freq 5 --cuda 0 --decoder mlr_lorentz
```

- `--decoder` is one of `linear`, `mlr_poincare`, `mlr_lorentz`.
- `--mlr-fast 1` uses the matrix-product version of the Poincaré MLR (default `0`, reference version).
- `--cuda 0` means GPU number 0; use `--cuda -1` for CPU.
- `--seed` changes the model initialization; the data split is fixed.
- Datasets for `--task nc`: `airport`, `cora`, `disease_nc`, `pubmed`.

### Five seeds and summary (Tasks 1 and 2)

```bash
chmod +x run_seeds.sh
./run_seeds.sh <dataset> <decoder> [extra train.py args]
# example:
./run_seeds.sh airport mlr_poincare
./run_seeds.sh cora mlr_poincare --mlr-fast 1

python summarize.py                        # reads results/*.txt
python summarize.py --csv summary.csv      # also saves a csv
```

`run_seeds.sh` writes one log per run to `results/<dataset>_<decoder>_s<seed>.txt` (seeds 1 to 5) using the hyperparameters written in the script. `summarize.py` prints mean and sample standard deviation (`--ddof 0` for population std) of accuracy, F1 and training time, plus the per-seed accuracies.

### Numerical checks

```bash
python test.py
```

Checks that the reference and fast implementations agree, that output shapes are `[N, C]`, that gradients reach all parameters, and that converted points satisfy the hyperboloid constraint `<x,x>_L = -1/c` (up to float32 rounding).

### Efficiency benchmark (Task 3)

```bash
chmod +x bench_all.sh
./bench_all.sh | tee benchmark_results.txt     # 5 variants x 3 sizes
python benchmark.py 50000 128 40 lorentz_fast  # a single variant: N d C name
python flops.py                                # FLOP counts and GFLOP/s
```

- Variant names: `linear`, `poincare_ref`, `poincare_fast`, `lorentz_literal`, `lorentz_fast`.
- Each variant runs in its own process because PyTorch 1.0.1 cannot reset the peak-memory counter.
- Times use `torch.cuda.synchronize()`; they are averages over 200 iterations after a warm-up.
- `flops.py` contains the measured forward+backward times of our run (copied from `benchmark_results.txt`). Update them if you rerun the benchmark.

## 5. Notes

- FLOP counts are analytic estimates (multiply-add = 2 FLOPs; backward assumed to cost twice the forward). The matrix-product terms are exact; the constants of the element-wise terms are approximate.
- Benchmarks measure the decoder head only, not the full HGCN training step.
- The handout has two typos: Section 3 writes `x = (x_s, x_t)` while the rest uses `(x_t, x_s)`, and Eq. (6) differs from the repository's `to_hyperboloid` in where `c` appears. We follow the repository, which satisfies `<x,x>_L = -1/c`.
- The accuracy runs of `mlr_poincare` used the reference implementation and those of `mlr_lorentz` used the simplified denominator. The variants are mathematically equivalent (maximum differences of about 2.6e-5 and 4.8e-7 in `test.py`).

## 6. Git branches

- `master` (or `main`): original code, baseline.
- `mlr_impl_pointcarre`: Poincaré MLR, decoder wiring, result scripts.
- `mlr-lorentz`: Lorentz MLR and benchmarks (branched from `mlr-lab`).

## 7. Author

Mohamed ktari and fadi Boutayeb, ENSEA, Hardware and Signal Processing lab, 11/12/2026.
