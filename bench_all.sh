#!/bin/bash
for size in "2708 16 7" "50000 16 7" "50000 128 40"; do
  for v in linear poincare_ref poincare_fast lorentz_literal lorentz_fast; do
    python benchmark.py $size $v
  done
  echo
done