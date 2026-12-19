"""Training procedures.

* ``train_baseline``   cross-entropy (+ SVDD / reconstruction terms for [8] / [30])
* ``train_simrl``      Stage 1, SIMRL: L_cls + w_sim * L_sim on (x, T(x)) pairs (Eqs. 2-3)
* ``train_full``       Stages 2-4 jointly: EC-ASG stress samples, explanation
                       robustness (Eq. 6), attribution stability (Eq. 8), causal
                       consistency (Eq. 7) and calibration (Eq. 10), combined
                       with the global objective of Eq. 11.
* ``fit_calibrator``   final EG-DCN fit on held-out clean + adversarial data
* ``repo_xai``         Stage 5, REPO-XAI: Pareto search over the loss weights
                       omega (Eqs. 11-12) and selection of the deployment point.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field, asdict

import numpy as np
import torch
import torch.nn.functional as F

from . import vocab as V
from .data import iterate, make_batch, subset
from .models import EGDCN, mal_score, p_malicious
from .explain import (explain, l1_normalize, topk_overlap, intervention_effects,
                      coherence, calibrated_confidence)
from .attacks import ec_asg, attack, Budget


@dataclass
class TrainConfig:
    batch_size: int = 64
    lr: float = 1e-3              # paper: 1e-4 (use the "Paper" preset)
    lr_decay_epoch: int = 50      # learning rate x0.5 after this epoch
    epochs_baseline: int = 8
    epochs_simrl: int = 4
    epochs_full: int = 4          # paper: 80 in total
    # loss weights omega_1..omega_5 (paper: 1, 0.3, 0.25, 0.15, 0.2)
    w_cls: float = 1.0
    w_sim: float = 0.3
    w_exp: float = 0.25
    w_causal: float = 0.15
    w_cal: float = 0.2
    adv_steps: int = 3            # paper: 10
    drift_thr: float = 0.12
    overlap_thr: float = 0.65
    causal_k: int = 6
    topk: int = 10
    eps_emb: float = 0.05
    eps_api: float = 1.5
    api_k: int = 10
    eps_node: float = 0.2
    repo_candidates: int = 3      # Pareto candidates incl. the paper weights
    repo_epochs: int = 1
    eval_n: int = 300
    seed: int = 0
    device: str = "cpu"

    def budget(self):
        return Budget(self.eps_emb, self.eps_api, self.api_k, self.eps_node)

    def weights(self):
        return (self.w_cls, self.w_sim, self.w_exp, self.w_causal, self.w_cal)


PRESETS = {
    "Fast demo (~5-10 min CPU)": dict(),
    "Balanced (~30 min CPU)": dict(epochs_baseline=15, epochs_simrl=8, epochs_full=10,
                                   adv_steps=5, repo_candidates=4, repo_epochs=2, eval_n=600),
    "Paper settings (GPU recommended)": dict(lr=1e-4, lr_decay_epoch=50, epochs_baseline=80,
                                             epochs_simrl=20, epochs_full=60, adv_steps=10,
                                             repo_candidates=6, repo_epochs=5, eval_n=2000,
                                             causal_k=8),
}
DATA_PRESETS = {
    "Fast demo (~5-10 min CPU)": dict(n_train=3000, n_val=600, n_test=1000, seq_len=256, max_nodes=32),
    "Balanced (~30 min CPU)": dict(n_train=6000, n_val=1000, n_test=2000, seq_len=512, max_nodes=64),
    "Paper settings (GPU recommended)": dict(n_train=20000, n_val=3000, n_test=5000, seq_len=2000, max_nodes=500),
}


class Stopped(Exception):
    pass


def sim_loss(z, zT):
    """Eq. (2) on direction-normalised embeddings: E||z(x) - z(T(x))||^2 with
    z/||z||, which keeps the loss on the scale of the classification loss."""
    return ((F.normalize(z, dim=1) - F.normalize(zT, dim=1)) ** 2).sum(1).mean()


def _ce(out, y):
    return F.cross_entropy(out["logits"], y)


def _opt(model, cfg, extra=()):
    params = list(model.parameters()) + [p for m in extra for p in m.parameters()]
    return torch.optim.Adam(params, lr=cfg.lr)


def _decay(opt, cfg, epoch_global):
    if epoch_global == cfg.lr_decay_epoch:
        for g in opt.param_groups:
            g["lr"] *= 0.5


def _check(stop):
    if stop is not None and stop.is_set():
        raise Stopped()


# --------------------------------------------------------------------------
# baselines
# --------------------------------------------------------------------------
def train_baseline(model, data, cfg: TrainConfig, log=print, stop=None, on_step=None):
    g = torch.Generator().manual_seed(cfg.seed)
    opt = _opt(model, cfg)
    tr = data["train"]
    model.train()
    if model.svdd:
        with torch.no_grad():
            zs = [model(b)["z"][b["y"] == 0] for _, b in iterate(tr, 256, limit=1024)]
            model.center.copy_(torch.cat(zs).mean(0))
    for ep in range(cfg.epochs_baseline):
        _decay(opt, cfg, ep)
        tot, n = 0.0, 0
        for _, b in iterate(tr, cfg.batch_size, shuffle=True, generator=g):
            _check(stop)
            out = model(b)
            loss = _ce(out, b["y"])
            if model.svdd:
                d2 = ((out["z"] - model.center) ** 2).mean(1)
                ben = b["y"] == 0
                l_svdd = torch.where(ben, d2, F.relu(1.0 - d2)).mean()
                loss = loss + 0.5 * l_svdd
            if model.decoder is not None:
                hist = torch.zeros(b["tokens"].shape[0], V.VOCAB_SIZE)
                hist.scatter_add_(1, b["tokens"], torch.ones_like(b["tokens"], dtype=torch.float))
                hist = hist / hist.sum(1, keepdim=True).clamp_min(1)
                target = torch.cat([torch.log1p(b["api"]), hist * 10], 1)
                loss = loss + 0.5 * F.mse_loss(out["recon"], target)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b["y"]); n += len(b["y"])
        log(f"  [{model.name}] epoch {ep + 1}/{cfg.epochs_baseline}  loss={tot / n:.4f}")
        if on_step:
            on_step(model.name, ep, {"loss": tot / n})
    model.eval()
    return model


# --------------------------------------------------------------------------
# Stage 1: SIMRL
# --------------------------------------------------------------------------
def train_simrl(model, data, cfg: TrainConfig, log=print, stop=None, on_step=None):
    g = torch.Generator().manual_seed(cfg.seed + 1)
    opt = _opt(model, cfg)
    tr, trT = data["train"], data["train_T"]
    model.train()
    for ep in range(cfg.epochs_simrl):
        _decay(opt, cfg, ep)
        agg = {"cls": 0, "sim": 0}; n = 0
        for idx, b in iterate(tr, cfg.batch_size, shuffle=True, generator=g):
            _check(stop)
            bT = make_batch(trT, idx)
            o, oT = model(b), model(bT)
            l_cls = 0.5 * (_ce(o, b["y"]) + _ce(oT, bT["y"]))               # Eq. (3)
            l_sim = sim_loss(o["z"], oT["z"])                                # Eq. (2)
            loss = cfg.w_cls * l_cls + cfg.w_sim * l_sim
            opt.zero_grad(); loss.backward(); opt.step()
            agg["cls"] += l_cls.item() * len(idx); agg["sim"] += l_sim.item() * len(idx); n += len(idx)
        log(f"  [SIMRL] epoch {ep + 1}/{cfg.epochs_simrl}  L_cls={agg['cls'] / n:.4f}  L_sim={agg['sim'] / n:.4f}")
        if on_step:
            on_step("SIMRL", ep, {k: v / n for k, v in agg.items()})
    return model


# --------------------------------------------------------------------------
# Stages 2-4 (EC-ASG + CACN + EG-DCN) under the global objective (Eq. 11)
# --------------------------------------------------------------------------
def proposed_losses(model, calib, b, bT, cfg: TrainConfig):
    delta = ec_asg(model, b, steps=cfg.adv_steps, budget=cfg.budget(), drift_thr=cfg.drift_thr)
    model.train()
    A_c, E_c, out_c = explain(model, b, create_graph=True)
    A_a, E_a, out_a = explain(model, b, delta=delta, create_graph=True)
    out_T = model(bT)
    y, yb = b["y"], b["y_bin"]

    l_cls = (_ce(out_c, y) + _ce(out_a, y) + _ce(out_T, y)) / 3
    l_sim = sim_loss(out_c["z"], out_T["z"])                                          # Eq. (2)
    l_exp = ((F.normalize(E_c, dim=1) - F.normalize(E_a, dim=1)) ** 2).sum(1).mean()  # Eq. (6)
    ov = topk_overlap(A_c.detach(), A_a.detach(), cfg.topk)
    w_st = 1.0 + (ov < cfg.overlap_thr).float()          # heavier penalty below 65 % overlap
    l_stab = (w_st * (l1_normalize(A_c) - l1_normalize(A_a)).abs().sum(1)).mean()    # Eq. (8)
    idx, C = intervention_effects(model, b, A_c.detach(), k=cfg.causal_k)
    a_sel = A_c.gather(1, idx)
    l_causal = (l1_normalize(a_sel) - l1_normalize(C)).abs().sum(1).mean()           # Eq. (7)

    # EG-DCN (Eqs. 9-10): coherence proxies available in this step
    with torch.no_grad():
        stab = (F.cosine_similarity(A_c, A_a, dim=1) + 1) / 2
        caus = (F.cosine_similarity(a_sel, C, dim=1) + 1) / 2
        s = 0.5 * (stab + caus)
    p_c, p_a = p_malicious(out_c["logits"]), p_malicious(out_a["logits"])
    l_cal = 0.5 * (F.mse_loss(calib(p_c, s), yb) + F.mse_loss(calib(p_a, s), yb))     # Eq. (10)

    w = cfg.weights()
    J = w[0] * l_cls + w[1] * l_sim + w[2] * (l_exp + l_stab) + w[3] * l_causal + w[4] * l_cal  # Eq. (11)
    parts = {"J": J.item(), "cls": l_cls.item(), "sim": l_sim.item(), "exp": l_exp.item(),
             "stab": l_stab.item(), "causal": l_causal.item(), "cal": l_cal.item(),
             "overlap": ov.mean().item()}
    return J, parts


def train_full(model, calib, data, cfg: TrainConfig, epochs=None, log=print, stop=None,
               on_step=None, tag="Proposed", epoch_offset=0):
    g = torch.Generator().manual_seed(cfg.seed + 2)
    opt = _opt(model, cfg, extra=[calib])
    tr, trT = data["train"], data["train_T"]
    epochs = cfg.epochs_full if epochs is None else epochs
    for ep in range(epochs):
        _decay(opt, cfg, ep + epoch_offset)
        agg, n, t0 = {}, 0, time.time()
        nb = (tr["y"].shape[0] + cfg.batch_size - 1) // cfg.batch_size
        for bi, (idx, b) in enumerate(iterate(tr, cfg.batch_size, shuffle=True, generator=g)):
            _check(stop)
            bT = make_batch(trT, idx)
            J, parts = proposed_losses(model, calib, b, bT, cfg)
            opt.zero_grad(); J.backward(); opt.step()
            for k, v in parts.items():
                agg[k] = agg.get(k, 0) + v * len(idx)
            n += len(idx)
            if on_step and bi % 10 == 0:
                on_step(tag + "-batch", ep + bi / nb, {k: v / n for k, v in agg.items()})
        msg = "  ".join(f"{k}={v / n:.4f}" for k, v in agg.items())
        log(f"  [{tag}] epoch {ep + 1}/{epochs} ({time.time() - t0:.0f}s)  {msg}")
        if on_step:
            on_step(tag, ep, {k: v / n for k, v in agg.items()})
    model.eval()
    return model


def fit_calibrator(model, calib, ts, cfg: TrainConfig, steps=300, log=print):
    """Fit EG-DCN on held-out clean + PGD-Exp adversarial samples."""
    ps, ss, ys = [], [], []
    for _, b in iterate(ts, cfg.batch_size):
        for delta in (None, attack(model, b, "pgd_exp", cfg.budget(), steps=5)):
            _, p, s = calibrated_confidence(model, None, b, k=cfg.causal_k, delta=delta)
            ps.append(p); ss.append(s); ys.append(b["y_bin"])
    p, s, y = torch.cat(ps), torch.cat(ss), torch.cat(ys)
    opt = torch.optim.Adam(calib.parameters(), lr=0.05)
    for _ in range(steps):
        loss = F.mse_loss(calib(p, s), y)
        opt.zero_grad(); loss.backward(); opt.step()
    log(f"  [EG-DCN] alpha={calib.alpha.item():.3f} beta={calib.beta.item():.3f} "
        f"gamma={calib.gamma.item():.3f}  calibration MSE={loss.item():.4f}")
    return calib


# --------------------------------------------------------------------------
# Stage 5: REPO-XAI
# --------------------------------------------------------------------------
def ece_score(conf_mal, y_bin, bins=15):
    conf_mal = np.asarray(conf_mal); y_bin = np.asarray(y_bin)
    pred = conf_mal > 0.5
    conf = np.where(pred, conf_mal, 1 - conf_mal)
    correct = (pred == (y_bin > 0.5)).astype(float)
    edges = np.linspace(0.5, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def validation_objectives(model, calib, ts, cfg: TrainConfig):
    """The four REPO-XAI objectives on a validation set (all: higher is better)."""
    acc, adv_acc, stab, confs, ys = [], [], [], [], []
    for _, b in iterate(ts, cfg.batch_size):
        delta = attack(model, b, "pgd_exp", cfg.budget(), steps=5)
        with torch.no_grad():
            pc = p_malicious(model(b)["logits"]); pa = p_malicious(model(b, delta)["logits"])
        acc.append(((pc > 0.5).float() == b["y_bin"]).float())
        adv_acc.append(((pa > 0.5).float() == b["y_bin"]).float())
        A, _, _ = explain(model, b, need_z_grad=False)
        Aa, _, _ = explain(model, b, delta=delta, need_z_grad=False)
        stab.append(topk_overlap(A, Aa, cfg.topk))
        for d in (None, delta):
            ph, _, _ = calibrated_confidence(model, calib, b, k=cfg.causal_k, delta=d)
            confs.append(ph); ys.append(b["y_bin"])
    ece = ece_score(torch.cat(confs).numpy(), torch.cat(ys).numpy())
    return {"accuracy": torch.cat(acc).mean().item(), "adv_accuracy": torch.cat(adv_acc).mean().item(),
            "stability": torch.cat(stab).mean().item(), "calibration": 1 - ece}


def pareto_front(points):
    P = np.asarray(points)
    nd = np.ones(len(P), dtype=bool)
    for i in range(len(P)):
        for j in range(len(P)):
            if i != j and np.all(P[j] >= P[i]) and np.any(P[j] > P[i]):
                nd[i] = False
                break
    return nd


def repo_xai(model, calib, data, cfg: TrainConfig, log=print, stop=None, on_step=None):
    """Train candidates around the paper weights, keep the Pareto set and pick
    the deployment point with the best worst-case normalised objective."""
    rng = np.random.default_rng(cfg.seed + 3)
    val = data["val"]
    n = val["y"].shape[0]
    val_fit = {k: v[: n // 2] for k, v in val.items()}
    val_eval = subset({k: v[n // 2:] for k, v in val.items()}, min(cfg.eval_n, n - n // 2), seed=1)

    base_w = np.array(cfg.weights()[1:])
    cands = [("paper ω", tuple(base_w))]
    for i in range(cfg.repo_candidates - 1):
        w = rng.dirichlet(np.ones(4) * 2.0) * base_w.sum()
        cands.append((f"candidate {i + 1}", tuple(np.round(w, 3))))

    base_state = copy.deepcopy(model.state_dict()); base_cal = copy.deepcopy(calib.state_dict())
    records, states = [], []
    for name, w in cands:
        _check(stop)
        m = copy.deepcopy(model); m.load_state_dict(base_state)
        c = EGDCN(); c.load_state_dict(base_cal)
        if name != "paper ω":
            ccfg = copy.copy(cfg)
            ccfg.w_sim, ccfg.w_exp, ccfg.w_causal, ccfg.w_cal = w
            log(f"[REPO-XAI] {name}: ω(sim,exp,causal,cal)={w} fine-tuning {cfg.repo_epochs} epoch(s)")
            train_full(m, c, data, ccfg, epochs=cfg.repo_epochs, log=log, stop=stop,
                       on_step=None, tag=f"REPO {name}", epoch_offset=cfg.epochs_full)
        fit_calibrator(m, c, val_fit, cfg, log=log)
        obj = validation_objectives(m, c, val_eval, cfg)
        log(f"[REPO-XAI] {name}: " + "  ".join(f"{k}={v:.3f}" for k, v in obj.items()))
        records.append({"name": name, "weights": w, **obj})
        states.append((m, c))
    keys = ["accuracy", "adv_accuracy", "stability", "calibration"]
    P = np.array([[r[k] for k in keys] for r in records])
    front = pareto_front(P)
    lo, hi = P.min(0), P.max(0)
    norm = (P - lo) / np.where(hi - lo > 1e-9, hi - lo, 1)
    score = np.where(front, norm.min(1) + 1e-3 * norm.mean(1), -np.inf)
    best = int(np.argmax(score))
    for i, r in enumerate(records):
        r["pareto"] = bool(front[i]); r["selected"] = i == best
    log(f"[REPO-XAI] Pareto set: {[records[i]['name'] for i in np.where(front)[0]]}; "
        f"deployment point -> {records[best]['name']}")
    m, c = states[best]
    return m, c, records
