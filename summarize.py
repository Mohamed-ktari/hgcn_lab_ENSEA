#!/usr/bin/env python
"""Summarize HGCN runs stored as results/<dataset>_<decoder>_s<seed>.txt

usage: python summarize.py [results_dir] [--ddof 1] [--csv summary.csv]
"""
import argparse
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np

FNAME = re.compile(r'^(?P<ds>.+?)_(?P<dec>linear|mlr_[a-z]+)_s(?P<seed>\d+)$')
TEST = re.compile(r'test_loss: ([\d.]+) test_acc: ([\d.]+) test_f1: ([\d.]+)')
TIME = re.compile(r'Total time elapsed: ([\d.]+)s')
PARAMS = re.compile(r'Total number of parameters: (\d+)')
EPOCH = re.compile(r'Epoch: (\d+) lr')


def parse(path):
    txt = open(path).read()
    t = TEST.findall(txt)
    if not t:
        return None  # run crashed or is unfinished
    loss, acc, f1 = map(float, t[-1])
    ep = EPOCH.findall(txt)
    tm = TIME.findall(txt)
    pa = PARAMS.findall(txt)
    return dict(acc=100 * acc, f1=100 * f1, loss=loss,
                time=float(tm[-1]) if tm else np.nan,
                epochs=int(ep[-1]) if ep else 0,
                params=int(pa[-1]) if pa else 0)


def ms(v, ddof):
    v = np.array(v, dtype=float)
    std = v.std(ddof=ddof) if len(v) > ddof else 0.0
    return v.mean(), std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('results_dir', nargs='?', default='results')
    ap.add_argument('--ddof', type=int, default=1,
                    help='1 = sample std (default), 0 = population std')
    ap.add_argument('--csv', default=None, help='also save the table to a csv')
    args = ap.parse_args()

    runs = defaultdict(dict)   # (dataset, decoder) -> {seed: metrics}
    failed = []
    for f in sorted(glob.glob(os.path.join(args.results_dir, '*.txt'))):
        m = FNAME.match(os.path.splitext(os.path.basename(f))[0])
        if not m:
            continue
        r = parse(f)
        key, seed = (m.group('ds'), m.group('dec')), int(m.group('seed'))
        if r is None:
            failed.append(f)
        else:
            runs[key][seed] = r

    if not runs:
        print('no result files found in', args.results_dir)
        return

    header = ['dataset', 'decoder', 'runs', 'acc mean', 'acc std',
            'f1 mean', 'f1 std', 'time mean (s)', 'time std (s)',
            'epochs', 'params']
    rows = []
    for (ds, dec) in sorted(runs):
        r = runs[(ds, dec)]
        seeds = sorted(r)
        col = lambda k: [r[s][k] for s in seeds]
        a_m, a_s = ms(col('acc'), args.ddof)
        f_m, f_s = ms(col('f1'), args.ddof)
        t_m, t_s = ms(col('time'), args.ddof)
        rows.append([ds, dec, len(seeds),
                     '%.2f' % a_m, '%.2f' % a_s,
                     '%.2f' % f_m, '%.2f' % f_s,
                     '%.2f' % t_m, '%.2f' % t_s,
                     '%.0f' % np.mean(col('epochs')), r[seeds[0]]['params']])

    widths = [max(len(str(x)) for x in [h] + [row[i] for row in rows])
              for i, h in enumerate(header)]
    line = lambda row: '  '.join(str(x).ljust(w) for x, w in zip(row, widths))
    print(line(header))
    print('  '.join('-' * w for w in widths))
    for row in rows:
        print(line(row))

    print('\nPer-seed test accuracy (%):')
    for (ds, dec) in sorted(runs):
        r = runs[(ds, dec)]
        vals = ', '.join('s%d=%.2f' % (s, r[s]['acc']) for s in sorted(r))
        print('  %s / %s: %s' % (ds, dec, vals))

    if failed:
        print('\nWARNING: no test results in:')
        for f in failed:
            print('  ', f)

    if args.csv:
        with open(args.csv, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)
        print('\nsaved', args.csv)


if __name__ == '__main__':
    main()