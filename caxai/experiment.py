"""End-to-end experiment orchestration (used by both the CLI and the GUI)."""
from __future__ import annotations

import copy
import csv
import json
import os
import time
from dataclasses import asdict

import numpy as np
import torch

from . import vocab as V
from .synthetic import DataConfig, build_dataset
from .data import to_tensors, pad_edges_like, make_batch, subset
from .models import build_model, BASELINES, PROPOSED, EGDCN
from .train import (TrainConfig, train_baseline, train_simrl, train_full, fit_calibrator,
                    repo_xai, Stopped)
from .metrics import evaluate, build_tables


class Experiment:
    def __init__(self, log=print, on_step=None):
        self.log = log
        self.on_step = on_step
        self.data_cfg = DataConfig()
        self.train_cfg = TrainConfig()
        self.raw = None          # numpy splits
        self.data = None         # torch splits
        self.models = {}         # name -> model
        self.calibrators = {}    # name -> EGDCN (proposed only)
        self.results = []        # evaluate() dicts
        self.repo_records = []
        self.history = {}

    # ------------------------------------------------------------------ data
    def generate_data(self, data_cfg: DataConfig | None = None):
        if data_cfg is not None:
            self.data_cfg = data_cfg
        t = time.time()
        self.raw = build_dataset(self.data_cfg, progress=self.log)
        self.data = {k: to_tensors(v) for k, v in self.raw.items() if k != "meta"}
        for a, b in [("train", "train_T"), ("val", "val_T"),
                     ("test_obf_benign_clean", "test_obf_benign"),
                     ("test_poly_malware_clean", "test_poly_malware")]:
            pad_edges_like(self.data[a], self.data[b])
        self.models, self.calibrators, self.results, self.repo_records = {}, {}, [], []
        self.log(f"Data generation took {time.time() - t:.1f}s")
        return self.raw

    def dataset_summary(self):
        rows = []
        for key in ["train", "val", "test_pe", "test_android", "test_obf_benign", "test_poly_malware"]:
            y = self.raw[key]["y"]
            rows.append([key] + [int((y == i).sum()) for i in range(V.NUM_CLASSES)] + [len(y)])
        return ["split"] + V.FAMILIES + ["total"], rows

    # ------------------------------------------------------------- training
    def _record(self, tag, ep, vals):
        self.history.setdefault(tag, []).append((ep + 1, vals))
        if self.on_step:
            self.on_step(tag, ep, vals)

    def train_all(self, baselines=None, train_cfg: TrainConfig | None = None, stop=None):
        if train_cfg is not None:
            self.train_cfg = train_cfg
        cfg = self.train_cfg
        torch.manual_seed(cfg.seed)
        baselines = list(BASELINES) if baselines is None else baselines
        self.history = {}
        for name in baselines:
            self.log(f"=== Training baseline: {name}")
            m = build_model(name)
            train_baseline(m, self.data, cfg, log=self.log, stop=stop, on_step=self._record)
            self.models[name] = m
        self.log("=== Proposed model, stage 1: SIMRL (semantic-invariant representation learning)")
        m = build_model(PROPOSED)
        train_simrl(m, self.data, cfg, log=self.log, stop=stop, on_step=self._record)
        self.log("=== Proposed model, stages 2-4: EC-ASG + CACN + EG-DCN (global objective, Eq. 11)")
        c = EGDCN()
        train_full(m, c, self.data, cfg, log=self.log, stop=stop, on_step=self._record)
        self.log("=== Proposed model, stage 5: REPO-XAI Pareto optimisation")
        m, c, self.repo_records = repo_xai(m, c, self.data, cfg, log=self.log, stop=stop)
        self.models[PROPOSED] = m
        self.calibrators[PROPOSED] = c

    def evaluate_all(self, stop=None):
        self.results = []
        for name, m in self.models.items():
            self.log(f"=== Evaluating {name}")
            self.results.append(evaluate(m, self.calibrators.get(name), self.data, self.train_cfg,
                                         log=self.log, stop=stop))
        return self.results

    def run(self, data_cfg=None, train_cfg=None, baselines=None, stop=None):
        self.generate_data(data_cfg)
        self.train_all(baselines, train_cfg, stop)
        self.evaluate_all(stop)
        return self.tables()

    def tables(self):
        return build_tables(self.results)

    # ------------------------------------------------------------- export
    def export(self, out_dir):
        from .plots import FIGURES, FIGURE_FILES, fig_pareto, fig_training
        os.makedirs(out_dir, exist_ok=True)
        T = self.tables()
        with open(os.path.join(out_dir, "tables.md"), "w") as f:
            for title, (cols, rows) in T.items():
                f.write(f"### {title}\n\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
                for r in rows:
                    f.write("| " + " | ".join(str(x) for x in r) + " |\n")
                f.write("\n")
        for i, (title, (cols, rows)) in enumerate(T.items()):
            with open(os.path.join(out_dir, f"table_{i + 2:02d}.csv"), "w", newline="") as f:
                w = csv.writer(f); w.writerow([title]); w.writerow(cols); w.writerows(rows)
        clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in self.results]
        with open(os.path.join(out_dir, "results.json"), "w") as f:
            json.dump({"data_config": asdict(self.data_cfg), "train_config": asdict(self.train_cfg),
                       "results": clean, "repo_xai": self.repo_records}, f, indent=2, default=str)
        for name, fn in FIGURES.items():
            fn(self.results).savefig(os.path.join(out_dir, FIGURE_FILES[name]), dpi=130)
        if self.repo_records:
            fig_pareto(self.repo_records).savefig(os.path.join(out_dir, "repo_xai_pareto.png"), dpi=130)
        if self.history:
            fig_training(self.history).savefig(os.path.join(out_dir, "training_curves.png"), dpi=130)
        self.log(f"Results exported to {os.path.abspath(out_dir)}")

    def save(self, path):
        torch.save({"data_cfg": asdict(self.data_cfg), "train_cfg": asdict(self.train_cfg),
                    "raw": self.raw,
                    "models": {k: m.state_dict() for k, m in self.models.items()},
                    "calibrators": {k: c.state_dict() for k, c in self.calibrators.items()},
                    "results": self.results, "repo": self.repo_records, "history": self.history}, path)
        self.log(f"Session saved to {path}")

    def load(self, path):
        ck = torch.load(path, weights_only=False)
        self.data_cfg = DataConfig(**ck["data_cfg"]); self.train_cfg = TrainConfig(**ck["train_cfg"])
        self.raw = ck["raw"]
        self.data = {k: to_tensors(v) for k, v in self.raw.items() if k != "meta"}
        for a, b in [("train", "train_T"), ("val", "val_T"),
                     ("test_obf_benign_clean", "test_obf_benign"),
                     ("test_poly_malware_clean", "test_poly_malware")]:
            pad_edges_like(self.data[a], self.data[b])
        self.models = {}
        for k, sd in ck["models"].items():
            m = build_model(k); m.load_state_dict(sd); m.eval(); self.models[k] = m
        self.calibrators = {}
        for k, sd in ck["calibrators"].items():
            c = EGDCN(); c.load_state_dict(sd); self.calibrators[k] = c
        self.results, self.repo_records, self.history = ck["results"], ck["repo"], ck.get("history", {})
        self.log(f"Session loaded from {path}")
