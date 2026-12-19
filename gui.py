#!/usr/bin/env python3
"""CAXAI desktop GUI (Tkinter + matplotlib).

Tabs
  1 Dataset         configure and generate the synthetic malware dataset, browse samples
  2 Train           pick a preset / hyper-parameters / baselines, run the full pipeline
  3 Results         Tables 2-10 of the paper, recomputed on your run
  4 Figures         Figs. 4-7, REPO-XAI Pareto front, training curves
  5 Inspect sample  per-sample prediction, explanation-aware confidence, attributions,
                    causal interventions and the effect of obfuscation / attacks
  6 About           the method in one page

Run:  python gui.py
"""
from __future__ import annotations

import os
import queue
import sys
import threading
import traceback
from dataclasses import asdict, fields

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from caxai import vocab as V  # noqa: E402
from caxai.experiment import Experiment  # noqa: E402
from caxai.synthetic import DataConfig, describe_sample, obfuscate, POLYMORPHIC, HEAVY_BENIGN, _encode, Sample  # noqa: E402
from caxai.train import TrainConfig, PRESETS, DATA_PRESETS, Stopped  # noqa: E402
from caxai.models import BASELINES, PROPOSED, p_malicious  # noqa: E402
from caxai.data import make_batch, to_tensors  # noqa: E402
from caxai.explain import explain, intervention_effects, calibrated_confidence  # noqa: E402
from caxai.attacks import attack  # noqa: E402
from caxai.plots import FIGURES, fig_pareto, fig_training  # noqa: E402

APP_TITLE = "CAXAI - Causally Aligned Explainable Malware Detection"
PAD = 6


class ScrollText(ttk.Frame):
    def __init__(self, master, height=10, **kw):
        super().__init__(master)
        self.text = tk.Text(self, height=height, wrap="none", font=("Consolas", 9), **kw)
        ys = ttk.Scrollbar(self, orient="vertical", command=self.text.yview)
        xs = ttk.Scrollbar(self, orient="horizontal", command=self.text.xview)
        self.text.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        self.text.grid(row=0, column=0, sticky="nsew"); ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        self.rowconfigure(0, weight=1); self.columnconfigure(0, weight=1)

    def set(self, s):
        self.text.configure(state="normal"); self.text.delete("1.0", "end")
        self.text.insert("end", s); self.text.configure(state="disabled")

    def append(self, s):
        self.text.configure(state="normal"); self.text.insert("end", s + "\n")
        self.text.see("end"); self.text.configure(state="disabled")


class FigurePane(ttk.Frame):
    def __init__(self, master, figsize=(8, 4.5)):
        super().__init__(master)
        self.fig = Figure(figsize=figsize, dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        tb = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        tb.update(); tb.pack(fill="x")

    def draw(self, fn, *args):
        self.fig.clear()
        fn(*args, fig=self.fig)
        self.canvas.draw_idle()

    def clear(self, msg=""):
        self.fig.clear()
        if msg:
            self.fig.text(0.5, 0.5, msg, ha="center", va="center", color="#777", fontsize=11, wrap=True)
        self.canvas.draw_idle()


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1280x820")
        self.minsize(1000, 680)
        try:
            ttk.Style().theme_use("clam")
        except tk.TclError:
            pass
        self.q = queue.Queue()
        self.stop_event = threading.Event()
        self.worker = None
        self.exp = Experiment(log=lambda s: self.q.put(("log", s)),
                              on_step=lambda tag, ep, vals: self.q.put(("step", (tag, ep, vals))))
        self.custom_sample = None

        self.status = tk.StringVar(value="Ready. Start with tab 1: generate a dataset.")
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=PAD, pady=(PAD, 0))
        self.nb = nb
        self._build_data_tab(nb)
        self._build_train_tab(nb)
        self._build_results_tab(nb)
        self._build_figures_tab(nb)
        self._build_inspect_tab(nb)
        self._build_about_tab(nb)
        bar = ttk.Frame(self); bar.pack(fill="x", padx=PAD, pady=PAD)
        ttk.Label(bar, textvariable=self.status).pack(side="left")
        ttk.Button(bar, text="Load session...", command=self.load_session).pack(side="right")
        ttk.Button(bar, text="Save session...", command=self.save_session).pack(side="right", padx=4)
        self.after(100, self._poll)

    # ================================================================ tab 1
    def _build_data_tab(self, nb):
        f = ttk.Frame(nb); nb.add(f, text="1  Dataset")
        left = ttk.LabelFrame(f, text="Synthetic dataset settings")
        left.pack(side="left", fill="y", padx=PAD, pady=PAD)
        self.data_vars = {}
        ttk.Label(left, text="Size preset").grid(row=0, column=0, sticky="w", padx=4, pady=2)
        self.data_preset = tk.StringVar(value=list(DATA_PRESETS)[0])
        cb = ttk.Combobox(left, textvariable=self.data_preset, values=list(DATA_PRESETS), state="readonly", width=30)
        cb.grid(row=0, column=1, padx=4, pady=2); cb.bind("<<ComboboxSelected>>", lambda e: self._apply_data_preset())
        labels = {"seed": "Random seed", "n_train": "Training programs", "n_val": "Validation programs",
                  "n_test": "Test programs", "seq_len": "Opcode sequence length (paper 2000)",
                  "max_nodes": "Max CFG nodes (paper 500)", "android_share": "Share of Android apps",
                  "malware_share": "Share of malware", "spurious_malware": "P(packer APIs | malware)",
                  "spurious_benign": "P(packer APIs | benign)", "decoy_rate": "Benign 'decoy' rate",
                  "stealth_rate": "Stealthy malware rate", "natural_obfuscation": "Naturally obfuscated share",
                  "label_noise": "Label noise"}
        r = 1
        dc = DataConfig()
        for fld in fields(DataConfig):
            if fld.name not in labels:
                continue
            ttk.Label(left, text=labels[fld.name]).grid(row=r, column=0, sticky="w", padx=4, pady=2)
            v = tk.StringVar(value=str(getattr(dc, fld.name)))
            ttk.Entry(left, textvariable=v, width=12).grid(row=r, column=1, sticky="w", padx=4, pady=2)
            self.data_vars[fld.name] = (v, fld.type)
            r += 1
        ttk.Button(left, text="Generate dataset", command=self.generate_data).grid(row=r, column=0, columnspan=2, pady=8, sticky="ew", padx=4)
        r += 1
        ttk.Label(left, text="Browse a sample", font=("", 9, "bold")).grid(row=r, column=0, sticky="w", padx=4, pady=(10, 2)); r += 1
        self.browse_split = tk.StringVar(value="test_pe")
        ttk.Combobox(left, textvariable=self.browse_split, state="readonly", width=30,
                     values=["train", "test_pe", "test_android", "test_obf_benign", "test_poly_malware"]
                     ).grid(row=r, column=0, columnspan=2, padx=4, sticky="ew"); r += 1
        ttk.Button(left, text="Show random sample", command=self.show_random_sample).grid(row=r, column=0, columnspan=2, pady=4, sticky="ew", padx=4)

        right = ttk.Frame(f); right.pack(side="left", fill="both", expand=True, padx=PAD, pady=PAD)
        self.data_fig = FigurePane(right, figsize=(8, 3.4)); self.data_fig.pack(fill="both", expand=True)
        self.data_fig.clear("Generate a dataset to see its composition.")
        self.data_text = ScrollText(right, height=14); self.data_text.pack(fill="both", expand=True, pady=(PAD, 0))
        self._apply_data_preset()

    def _apply_data_preset(self):
        for k, v in DATA_PRESETS[self.data_preset.get()].items():
            if k in self.data_vars:
                self.data_vars[k][0].set(str(v))

    def _read_data_cfg(self):
        kw = {}
        for k, (v, typ) in self.data_vars.items():
            t = typ if isinstance(typ, type) else {"int": int, "float": float}.get(str(typ), float)
            kw[k] = t(v.get())
        return DataConfig(**kw)

    def generate_data(self):
        if self._busy():
            return
        try:
            cfg = self._read_data_cfg()
        except ValueError as e:
            messagebox.showerror("Invalid value", str(e)); return
        self._run_bg(lambda: self.exp.generate_data(cfg), "Generating dataset ...", self._after_data)

    def _after_data(self, _):
        cols, rows = self.exp.dataset_summary()
        self.data_fig.draw(self._plot_dataset, rows)
        lines = ["Dataset composition (rows = split, columns = family)", "",
                 "  ".join(f"{c:>18s}" if i == 0 else f"{c:>11s}" for i, c in enumerate(cols))]
        for row in rows:
            lines.append("  ".join(f"{str(x):>18s}" if i == 0 else f"{str(x):>11s}" for i, x in enumerate(row)))
        lines += ["", "Contexts mirror the paper: test_pe = EMBER-like Windows PE, test_android = Drebin-like apps,",
                  "test_obf_benign = heavily obfuscated benign installers (packer APIs, dead code),",
                  "test_poly_malware = polymorphic variants (instruction substitution, reordering, junk code).",
                  "", "Pick a split above and press 'Show random sample' to look inside a program."]
        self.data_text.set("\n".join(lines))
        self.status.set("Dataset ready. Go to tab 2 to train.")

    @staticmethod
    def _plot_dataset(rows, fig):
        ax = fig.add_subplot(111)
        splits = [r[0] for r in rows]
        bottom = np.zeros(len(rows))
        colors = ["#8fb39a", "#d08c7f", "#2a6fdb", "#c3a37a", "#b58db6"]
        for i, fam in enumerate(V.FAMILIES):
            vals = np.array([r[1 + i] for r in rows])
            ax.bar(splits, vals, bottom=bottom, label=fam, color=colors[i])
            bottom += vals
        ax.set_ylabel("programs"); ax.set_title("Synthetic dataset composition", loc="left", fontsize=11)
        ax.legend(frameon=False, fontsize=8, ncol=5)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()

    def show_random_sample(self):
        if self.exp.raw is None:
            messagebox.showinfo("No data", "Generate a dataset first."); return
        split = self.exp.raw[self.browse_split.get()]
        i = int(np.random.randint(len(split["y"])))
        self.data_text.set(f"{self.browse_split.get()} #{i}\n\n" + describe_sample(split, i, max_tokens=120))

    # ================================================================ tab 2
    def _build_train_tab(self, nb):
        f = ttk.Frame(nb); nb.add(f, text="2  Train & evaluate")
        left = ttk.Frame(f); left.pack(side="left", fill="y", padx=PAD, pady=PAD)
        box = ttk.LabelFrame(left, text="Training settings"); box.pack(fill="x")
        ttk.Label(box, text="Preset").grid(row=0, column=0, sticky="w", padx=4, pady=2)
        self.train_preset = tk.StringVar(value=list(PRESETS)[0])
        cb = ttk.Combobox(box, textvariable=self.train_preset, values=list(PRESETS), state="readonly", width=30)
        cb.grid(row=0, column=1, padx=4, pady=2); cb.bind("<<ComboboxSelected>>", lambda e: self._apply_train_preset())
        labels = {"lr": "Learning rate", "batch_size": "Batch size", "epochs_baseline": "Baseline epochs",
                  "epochs_simrl": "SIMRL epochs (stage 1)", "epochs_full": "Joint epochs (stages 2-4)",
                  "w_sim": "ω2 semantic invariance", "w_exp": "ω3 explanation robustness",
                  "w_causal": "ω4 causal consistency", "w_cal": "ω5 calibration",
                  "adv_steps": "EC-ASG steps (paper 10)", "drift_thr": "Embedding drift threshold",
                  "overlap_thr": "Attribution overlap threshold", "eps_api": "Attack budget: API (log)",
                  "eps_emb": "Attack budget: opcode emb.", "repo_candidates": "REPO-XAI candidates",
                  "repo_epochs": "REPO-XAI fine-tune epochs", "eval_n": "Samples for attack eval",
                  "seed": "Seed"}
        self.train_vars = {}
        tc = TrainConfig()
        r = 1
        for fld in fields(TrainConfig):
            if fld.name not in labels:
                continue
            ttk.Label(box, text=labels[fld.name]).grid(row=r, column=0, sticky="w", padx=4, pady=1)
            v = tk.StringVar(value=str(getattr(tc, fld.name)))
            ttk.Entry(box, textvariable=v, width=10).grid(row=r, column=1, sticky="w", padx=4, pady=1)
            self.train_vars[fld.name] = (v, fld.type); r += 1
        mb = ttk.LabelFrame(left, text="Baselines to compare"); mb.pack(fill="x", pady=PAD)
        self.base_vars = {}
        for name in BASELINES:
            v = tk.BooleanVar(value=True)
            ttk.Checkbutton(mb, text=name, variable=v).pack(anchor="w", padx=4)
            self.base_vars[name] = v
        bb = ttk.Frame(left); bb.pack(fill="x")
        ttk.Button(bb, text="Run full experiment", command=self.run_experiment).pack(side="left", fill="x", expand=True)
        ttk.Button(bb, text="Stop", command=self.stop).pack(side="left", padx=4)

        right = ttk.Frame(f); right.pack(side="left", fill="both", expand=True, padx=PAD, pady=PAD)
        self.progress = ttk.Progressbar(right, mode="indeterminate"); self.progress.pack(fill="x")
        self.train_fig = FigurePane(right, figsize=(8, 3.2)); self.train_fig.pack(fill="both", expand=True, pady=PAD)
        self.train_fig.clear("Training curves appear here while the pipeline runs.")
        self.log_box = ScrollText(right, height=14); self.log_box.pack(fill="both", expand=True)
        self._apply_train_preset()

    def _apply_train_preset(self):
        base = asdict(TrainConfig())
        base.update(PRESETS[self.train_preset.get()])
        for k, (v, _) in self.train_vars.items():
            v.set(str(base[k]))
        # keep the dataset preset in step
        self.data_preset.set(self.train_preset.get()); self._apply_data_preset()

    def _read_train_cfg(self):
        kw = {}
        for k, (v, typ) in self.train_vars.items():
            t = typ if isinstance(typ, type) else {"int": int, "float": float}.get(str(typ), float)
            kw[k] = t(v.get())
        return TrainConfig(**kw)

    def run_experiment(self):
        if self._busy():
            return
        if self.exp.data is None:
            if not messagebox.askyesno("No dataset", "No dataset yet. Generate one with the settings of tab 1 first?"):
                return
            try:
                dcfg = self._read_data_cfg()
            except ValueError as e:
                messagebox.showerror("Invalid value", str(e)); return
        else:
            dcfg = None
        try:
            tcfg = self._read_train_cfg()
        except ValueError as e:
            messagebox.showerror("Invalid value", str(e)); return
        baselines = [n for n, v in self.base_vars.items() if v.get()]
        self.stop_event.clear()

        def job():
            if dcfg is not None:
                self.exp.generate_data(dcfg)
                self.q.put(("call", lambda: self._after_data(None)))
            self.exp.train_all(baselines, tcfg, stop=self.stop_event)
            self.exp.evaluate_all(stop=self.stop_event)
        self._run_bg(job, "Running the full pipeline ...", self._after_run)

    def _after_run(self, _):
        self.refresh_results()
        self.refresh_figure()
        self.status.set("Done. See tabs 3-5 for tables, figures and per-sample analysis.")
        self.nb.select(2)

    def stop(self):
        if self._busy():
            self.stop_event.set()
            self.status.set("Stopping after the current batch ...")

    # ================================================================ tab 3
    def _build_results_tab(self, nb):
        f = ttk.Frame(nb); nb.add(f, text="3  Results tables")
        top = ttk.Frame(f); top.pack(fill="x", padx=PAD, pady=PAD)
        ttk.Label(top, text="Table").pack(side="left")
        self.table_sel = tk.StringVar()
        self.table_cb = ttk.Combobox(top, textvariable=self.table_sel, state="readonly", width=80)
        self.table_cb.pack(side="left", padx=4)
        self.table_cb.bind("<<ComboboxSelected>>", lambda e: self.show_table())
        ttk.Button(top, text="Export all results...", command=self.export_results).pack(side="right")
        self.tree = ttk.Treeview(f, show="headings", height=10)
        self.tree.pack(fill="x", padx=PAD)
        self.table_note = ScrollText(f, height=12); self.table_note.pack(fill="both", expand=True, padx=PAD, pady=PAD)
        self.table_note.set("Run the experiment (tab 2) to fill the paper's Tables 2-10 with your own numbers.")

    def refresh_results(self):
        if not self.exp.results:
            return
        self.tables = self.exp.tables()
        self.table_cb["values"] = list(self.tables)
        self.table_sel.set(list(self.tables)[0])
        self.show_table()
        lines = ["All tables (also exported as CSV / Markdown):", ""]
        for title, (cols, rows) in self.tables.items():
            lines.append(title)
            w = [max(len(str(c)), *(len(str(r[i])) for r in rows)) for i, c in enumerate(cols)]
            lines.append("  ".join(str(c).ljust(x) for c, x in zip(cols, w)))
            for r in rows:
                lines.append("  ".join(str(v).ljust(x) for v, x in zip(r, w)))
            lines.append("")
        if self.exp.repo_records:
            lines.append("REPO-XAI candidates (validation objectives)")
            for rec in self.exp.repo_records:
                flag = " <- deployment point" if rec["selected"] else (" (Pareto)" if rec["pareto"] else "")
                lines.append(f"  {rec['name']:<13s} ω={rec['weights']}  acc={rec['accuracy']:.3f}  "
                             f"adv={rec['adv_accuracy']:.3f}  stab={rec['stability']:.3f}  1-ECE={rec['calibration']:.3f}{flag}")
        self.table_note.set("\n".join(lines))

    def show_table(self):
        title = self.table_sel.get()
        if not title:
            return
        cols, rows = self.tables[title]
        self.tree.delete(*self.tree.get_children())
        self.tree["columns"] = cols
        for i, c in enumerate(cols):
            self.tree.heading(c, text=c)
            self.tree.column(c, width=300 if i == 0 else 150, anchor="w" if i == 0 else "center")
        for r in rows:
            self.tree.insert("", "end", values=r, tags=("prop",) if str(r[0]).startswith("Proposed") else ())
        self.tree.tag_configure("prop", background="#dbe7fb")

    def export_results(self):
        if not self.exp.results:
            messagebox.showinfo("Nothing to export", "Run the experiment first."); return
        d = filedialog.askdirectory(title="Choose an output folder")
        if d:
            self._run_bg(lambda: self.exp.export(d), "Exporting ...", lambda _: self.status.set(f"Exported to {d}"))

    # ================================================================ tab 4
    def _build_figures_tab(self, nb):
        f = ttk.Frame(nb); nb.add(f, text="4  Figures")
        top = ttk.Frame(f); top.pack(fill="x", padx=PAD, pady=PAD)
        ttk.Label(top, text="Figure").pack(side="left")
        self.fig_sel = tk.StringVar(value=list(FIGURES)[0])
        opts = list(FIGURES) + ["REPO-XAI Pareto front", "Training curves"]
        cb = ttk.Combobox(top, textvariable=self.fig_sel, values=opts, state="readonly", width=40)
        cb.pack(side="left", padx=4); cb.bind("<<ComboboxSelected>>", lambda e: self.refresh_figure())
        self.fig_pane = FigurePane(f); self.fig_pane.pack(fill="both", expand=True, padx=PAD, pady=PAD)
        self.fig_pane.clear("Run the experiment to draw the figures.")

    def refresh_figure(self):
        name = self.fig_sel.get()
        if name == "Training curves":
            if self.exp.history:
                self.fig_pane.draw(fig_training, self.exp.history)
            return
        if name == "REPO-XAI Pareto front":
            if self.exp.repo_records:
                self.fig_pane.draw(fig_pareto, self.exp.repo_records)
            return
        if self.exp.results:
            self.fig_pane.draw(FIGURES[name], self.exp.results)

    # ================================================================ tab 5
    def _build_inspect_tab(self, nb):
        f = ttk.Frame(nb); nb.add(f, text="5  Inspect sample")
        left = ttk.LabelFrame(f, text="Pick a program"); left.pack(side="left", fill="y", padx=PAD, pady=PAD)
        self.ins_split = tk.StringVar(value="test_pe")
        ttk.Label(left, text="Context").pack(anchor="w", padx=4)
        ttk.Combobox(left, textvariable=self.ins_split, state="readonly", width=28,
                     values=["test_pe", "test_android", "test_obf_benign", "test_poly_malware"]).pack(padx=4)
        ttk.Label(left, text="Index").pack(anchor="w", padx=4, pady=(6, 0))
        self.ins_idx = tk.StringVar(value="0")
        ttk.Entry(left, textvariable=self.ins_idx, width=10).pack(anchor="w", padx=4)
        ttk.Button(left, text="Random", command=lambda: self._random_index()).pack(fill="x", padx=4, pady=4)
        ttk.Label(left, text="Model to explain").pack(anchor="w", padx=4, pady=(8, 0))
        self.ins_model = tk.StringVar(value=PROPOSED)
        self.ins_model_cb = ttk.Combobox(left, textvariable=self.ins_model, state="readonly", width=28)
        self.ins_model_cb.pack(padx=4)
        ttk.Label(left, text="Perturbation").pack(anchor="w", padx=4, pady=(8, 0))
        self.ins_pert = tk.StringVar(value="none")
        for val, txt in [("none", "None (as is)"), ("obfuscate", "Polymorphic obfuscation T(x)"),
                         ("pgd_exp", "PGD-Exp attack"), ("adaptive", "Adaptive XAI attack")]:
            ttk.Radiobutton(left, text=txt, value=val, variable=self.ins_pert).pack(anchor="w", padx=8)
        ttk.Button(left, text="Analyze", command=self.analyze).pack(fill="x", padx=4, pady=10)
        right = ttk.Frame(f); right.pack(side="left", fill="both", expand=True, padx=PAD, pady=PAD)
        self.ins_fig = FigurePane(right, figsize=(8, 4.2)); self.ins_fig.pack(fill="both", expand=True)
        self.ins_fig.clear("Train the models, pick a program and press Analyze.")
        self.ins_text = ScrollText(right, height=13); self.ins_text.pack(fill="both", expand=True, pady=(PAD, 0))

    def _random_index(self):
        if self.exp.raw is None:
            return
        n = len(self.exp.raw[self.ins_split.get()]["y"])
        self.ins_idx.set(str(np.random.randint(n)))

    def analyze(self):
        if not self.exp.models:
            messagebox.showinfo("No models", "Train the models first (tab 2) or load a saved session."); return
        if self._busy():
            return
        split, pert, mname = self.ins_split.get(), self.ins_pert.get(), self.ins_model.get()
        try:
            i = int(self.ins_idx.get())
        except ValueError:
            messagebox.showerror("Invalid index", self.ins_idx.get()); return
        self._run_bg(lambda: self._analyze_job(split, i, pert, mname), "Analyzing ...", self._after_analyze)

    def _analyze_job(self, split, i, pert, mname):
        exp = self.exp
        ts = exp.data[split]
        i = max(0, min(i, ts["y"].shape[0] - 1))
        idx = torch.tensor([i])
        b = make_batch(ts, idx)
        cfg = exp.train_cfg
        if pert == "obfuscate":
            raw = exp.raw[split]
            n = int(raw["node_mask"][i].sum())
            e = [tuple(x) for x in raw["edges"][i] if x[0] >= 0]
            s = Sample([t for t in raw["tokens"][i]], raw["api"][i].copy(), raw["node_feat"][i][:n].copy(), e,
                       V.PLATFORMS[raw["platform"][i]], V.FAMILIES[raw["y"][i]], {})
            rng = np.random.default_rng()
            s2 = obfuscate(s, POLYMORPHIC if s.family != "benign" else HEAVY_BENIGN, rng,
                           exp.data_cfg.seq_len, exp.data_cfg.max_nodes)
            b = make_batch(to_tensors(_encode([s2], exp.data_cfg.seq_len, exp.data_cfg.max_nodes)), torch.tensor([0]))
        rows = []
        for name, m in exp.models.items():
            delta = attack(m, b, pert, cfg.budget()) if pert in ("pgd_exp", "adaptive") else None
            with torch.no_grad():
                lo = m(b, delta)["logits"]
            fam = V.FAMILIES[int(lo.argmax(1))]
            ph, p, sc = calibrated_confidence(m, exp.calibrators.get(name), b, k=cfg.causal_k, delta=delta)
            rows.append((name, fam, float(p), float(ph), float(sc)))
            if name == mname:
                A0, _, _ = explain(m, make_batch(ts, idx) if pert == "obfuscate" else b, need_z_grad=False)
                A1, _, _ = explain(m, b, delta=delta, need_z_grad=False)
                fidx, C = intervention_effects(m, b, A1, k=cfg.causal_k, delta=delta)
        truth = V.FAMILIES[int(ts["y"][i])]
        plat = V.PLATFORMS[int(ts["platform"][i])]
        gt = V.causal_feature_ids(plat, truth)
        return dict(split=split, i=i, pert=pert, mname=mname, rows=rows, truth=truth, plat=plat,
                    A0=A0[0].detach().numpy(), A1=A1[0].detach().numpy(), fidx=fidx[0].numpy(), C=C[0].detach().numpy(), gt=gt)

    def _after_analyze(self, r):
        pert_txt = {"none": "no perturbation", "obfuscate": "after polymorphic obfuscation",
                    "pgd_exp": "under PGD-Exp attack", "adaptive": "under adaptive XAI attack"}[r["pert"]]
        lines = [f"{r['split']} #{r['i']}  platform={r['plat'].upper()}  true family={r['truth']}  ({pert_txt})", "",
                 f"{'Model':<36s}{'Predicted':<13s}{'p(malicious)':>14s}{'calibrated':>12s}{'coherence s':>13s}"]
        for name, fam, p, ph, sc in r["rows"]:
            ok = "OK " if (fam != "benign") == (r["truth"] != "benign") else "ERR"
            lines.append(f"{name:<36s}{fam:<13s}{p:>14.3f}{ph:>12.3f}{sc:>13.3f}   {ok}")
        lines += ["", "Calibrated = EG-DCN explanation-aware confidence (proposed model only; equals p for baselines).",
                  "Coherence s = mean of local attribution stability and agreement with causal interventions.", "",
                  f"Causal interventions do(x_i := 0) for '{r['mname']}' (top attributed features):"]
        for f_, c in zip(r["fidx"], r["C"]):
            tag = "  [ground-truth causal]" if int(f_) in r["gt"] else ""
            lines.append(f"  {V.FEATURE_NAMES[int(f_)]:<45s} attribution={r['A1'][int(f_)]:+.3f}  effect={c:+.3f}{tag}")
        self.ins_text.set("\n".join(lines))
        self.ins_fig.draw(self._plot_attr, r)
        self.status.set("Analysis done.")

    @staticmethod
    def _plot_attr(r, fig):
        ax1, ax2 = fig.add_subplot(121), fig.add_subplot(122)
        for ax, A, title in [(ax1, r["A0"], "Original program"), (ax2, r["A1"], "Perturbed / analysed")]:
            top = np.argsort(-np.abs(A))[:12][::-1]
            cols = ["#2a6fdb" if int(t) in r["gt"] else ("#d08c7f" if A[t] > 0 else "#8fb39a") for t in top]
            ax.barh([V.FEATURE_NAMES[t][:32] for t in top], A[top], color=cols)
            ax.axvline(0, color="k", lw=0.6)
            ax.set_title(title, fontsize=10, loc="left"); ax.tick_params(axis="y", labelsize=7)
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle(f"Attributions of {r['mname']} (blue = ground-truth causal feature)", x=0.01, ha="left", fontsize=10)
        fig.tight_layout()

    # ================================================================ tab 6
    def _build_about_tab(self, nb):
        f = ttk.Frame(nb); nb.add(f, text="6  About the method")
        t = ScrollText(f, height=30); t.pack(fill="both", expand=True, padx=PAD, pady=PAD)
        t.set(ABOUT)

    # ============================================================ plumbing
    def _busy(self):
        if self.worker is not None and self.worker.is_alive():
            messagebox.showinfo("Busy", "A job is already running. Wait for it or press Stop.")
            return True
        return False

    def _run_bg(self, fn, status, done):
        self.status.set(status)
        self.progress.start(12)

        def wrap():
            try:
                res = fn()
                self.q.put(("done", (done, res)))
            except Stopped:
                self.q.put(("log", "Stopped by user."))
                self.q.put(("done", (lambda _: self.status.set("Stopped."), None)))
            except Exception as e:  # noqa: BLE001
                self.q.put(("error", f"{e}\n\n{traceback.format_exc()}"))
        self.worker = threading.Thread(target=wrap, daemon=True)
        self.worker.start()

    def _poll(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "log":
                    self.log_box.append(payload)
                    self.status.set(payload.strip()[:140])
                elif kind == "step":
                    tag = payload[0]
                    if not tag.endswith("-batch"):
                        self.train_fig.draw(fig_training, self.exp.history)
                elif kind == "call":
                    payload()
                elif kind == "done":
                    self.progress.stop()
                    cb, res = payload
                    self.ins_model_cb["values"] = list(self.exp.models)
                    cb(res)
                elif kind == "error":
                    self.progress.stop()
                    self.status.set("Error - see log.")
                    self.log_box.append(payload)
                    messagebox.showerror("Error", payload.split("\n")[0])
        except queue.Empty:
            pass
        self.after(150, self._poll)

    def save_session(self):
        if self.exp.raw is None:
            messagebox.showinfo("Nothing to save", "Generate data / train first."); return
        p = filedialog.asksaveasfilename(defaultextension=".pt", filetypes=[("CAXAI session", "*.pt")])
        if p:
            self._run_bg(lambda: self.exp.save(p), "Saving ...", lambda _: self.status.set(f"Saved {p}"))

    def load_session(self):
        if self._busy():
            return
        p = filedialog.askopenfilename(filetypes=[("CAXAI session", "*.pt")])
        if p:
            def done(_):
                self._after_data(None); self.refresh_results(); self.refresh_figure()
                self.status.set(f"Loaded {p}")
            self._run_bg(lambda: self.exp.load(p), "Loading ...", done)


ABOUT = """\
Causally Aligned Explainable Deep Learning for Adversarially Robust Malware Detection
and Trust-Calibrated Classification - reference implementation on synthetic data
=====================================================================================

Pipeline (five analytically coupled stages)

1. SIMRL  - Semantic Invariant Malware Representation Learning
   phi1 opcode CNN (128-d), phi2 API-trace MLP over the top-300 calls (96-d) and
   phi3 control-flow-graph GCN (128-d) are fused by Phi into a 256-d embedding z   (Eq. 1)
   L_sim = E ||z(x) - z(T(x))||^2 for semantics-preserving T (dead code 5-15 %,
   reordering windows 3-7, benign API padding, packer stubs, dead CFG blocks)         (Eq. 2)
   L_cls = cross-entropy of f_theta(z)                                               (Eq. 3)

2. EC-ASG - Explanation-Constrained Adversarial Stress Generator
   E(x) = grad_z f_theta(z)                                                           (Eq. 4)
   x_adv = argmax ||E(x) - E(x')||^2 - lambda ||z(x) - z(x')||^2, x' in B_eps(x),
   up to 10 steps, keeping variants with embedding drift < 0.12                       (Eq. 5)
   L_exp = E ||grad_z f(z) - grad_z f(z_adv)||^2                                      (Eq. 6)

3. CACN   - Causal Attribution Consistency Network
   A = gradient x input over [opcodes | APIs]; C_i = f(x) - f(do(x_i := 0))
   L_causal = sum_i | A_i - C_i |   (both L1-normalised)                             (Eq. 7)
   L_stab   = E || A(x) - A(x_adv) ||_1, doubled when top-k overlap < 65 %           (Eq. 8)

4. EG-DCN - Explanation-Guided Defense Calibration Network
   p_hat = sigma(alpha * logit(p) + beta * (s - 0.5) + gamma)                       (Eq. 9)
   s = coherence = mean(local attribution stability, causal agreement)
   L_cal = E (p_hat - y)^2                                                            (Eq. 10)

5. REPO-XAI - Robustness-Explainability Pareto Optimizer
   J = w1 L_cls + w2 L_sim + w3 (L_exp + L_stab) + w4 L_causal + w5 L_cal           (Eq. 11)
   paper weights (1, 0.3, 0.25, 0.15, 0.2); candidates around them are fine-tuned,
   scored on (accuracy, adversarial accuracy, stability, 1-ECE), the Pareto set is
   kept and the point with the best worst-case normalised objective is deployed  (Eq. 12)
   Output O = (y_hat, p_hat, A*)                                                      (Eq. 13)

Synthetic data
   Programs from 5 classes (benign, trojan, ransomware, spyware, loader) on two
   platforms (Windows PE ~ EMBER, Android ~ Drebin). Family-specific opcode motifs
   and API calls are the *causal* features (known ground truth). Packer / anti-debug
   APIs are correlated with malware but not causal, which reproduces the false
   positives on obfuscated benign installers discussed in the paper.

Baselines (simplified stand-ins sharing one interface)
   [3] HW-Algorithm Codesign: compact net with 8-bit fake quantisation
   [8] One-Class Robust Detection: Deep-SVDD compactness on benign + CE
   [25] Novel DL Architecture: the same multimodal network, plain CE
   [30] Autoencoder-Based Detection: encoder + reconstruction decoder
   [35] Opcode Runtime DL: opcode-sequence-only CNN

Note: numbers are produced by YOUR run on synthetic data. They will not equal the
values printed in the paper, which were measured on EMBER/Drebin.
"""


if __name__ == "__main__":
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    App().mainloop()
