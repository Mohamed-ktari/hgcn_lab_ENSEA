#!/bin/bash
# usage: ./run_seeds.sh <dataset> <decoder> [extra args]
ds=$1; dec=$2; shift 2
mkdir -p results
for s in 1 2 3 4 5; do
  python train.py --task nc --dataset $ds --model HGCN --dim 16 --lr 0.01 \
    --num-layers 2 --act relu --bias 1 --dropout 0 --weight-decay 0 \
    --manifold PoincareBall --log-freq 5 --cuda 0 \
    --decoder $dec --seed $s "$@" > results/${ds}_${dec}_s$s.txt 2>&1
done