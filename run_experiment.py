#!/usr/bin/env python3
"""Command-line runner: generate the synthetic dataset, train all models,
evaluate them and export Tables 2-10 + figures.

    python run_experiment.py --preset fast --out results
"""
import argparse
import os
import sys
from dataclasses import replace

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caxai.experiment import Experiment          # noqa: E402
from caxai.synthetic import DataConfig           # noqa: E402
from caxai.train import TrainConfig, PRESETS, DATA_PRESETS   # noqa: E402

PRESET_KEYS = {"fast": 0, "balanced": 1, "paper": 2}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=list(PRESET_KEYS), default="fast")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    ap.add_argument("--save", default=None, help="save the whole session (.pt) for the GUI")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    key = list(PRESETS)[PRESET_KEYS[args.preset]]
    dcfg = DataConfig(seed=args.seed, **DATA_PRESETS[key])
    tcfg = TrainConfig(seed=args.seed, **PRESETS[key])
    if torch.cuda.is_available():
        print("Note: this reference implementation runs on CPU tensors.")
    exp = Experiment()
    tables = exp.run(dcfg, tcfg)
    for title, (cols, rows) in tables.items():
        print("\n" + title)
        widths = [max(len(str(c)), *(len(str(r[i])) for r in rows)) for i, c in enumerate(cols)]
        print("  ".join(str(c).ljust(w) for c, w in zip(cols, widths)))
        for r in rows:
            print("  ".join(str(x).ljust(w) for x, w in zip(r, widths)))
    exp.export(args.out)
    if args.save:
        exp.save(args.save)


if __name__ == "__main__":
    main()
