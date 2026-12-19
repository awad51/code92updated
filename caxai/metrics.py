"""Evaluation protocol reproducing Tables 2-10 of the paper.

Table 2  detection accuracy per context (EMBER-like, Drebin-like, obfuscated benign, polymorphic)
Table 3  adversarial accuracy under FGSM-Exp, PGD-Exp, adaptive XAI attack
Table 4  explanation stability index (top-k attribution overlap %) clean vs obfuscated / adversarial
Table 5  false positive rate on obfuscated benign software
Table 6  causal attribution alignment score (cos(A, C) on intervened features)
Table 7  expected calibration error (clean + adversarial mix)
Table 8  robustness-explainability trade-off (composite) score
Table 9  per-family F1
Table 10 deployment reliability under adaptive attacks (1 - Brier score of the confidence)
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import f1_score

from . import vocab as V
from .data import iterate, subset
from .models import p_malicious
from .explain import (explain, topk_overlap, intervention_effects, causal_alignment,
                      calibrated_confidence, presence_mask)
from .attacks import attack
from .train import ece_score, _check

CONTEXTS = [("EMBER", "test_pe"), ("Drebin", "test_android"),
            ("Obfuscated Benign", "test_obf_benign"), ("Polymorphic Malware", "test_poly_malware")]
ATTACKS = [("FGSM-Exp", "fgsm_exp"), ("PGD-Exp", "pgd_exp"), ("Adaptive XAI Attack", "adaptive")]


@torch.no_grad()
def predict(model, ts, bs=256):
    model.eval()
    P, L = [], []
    for _, b in iterate(ts, bs):
        lo = model(b)["logits"]
        P.append(p_malicious(lo)); L.append(lo.argmax(1))
    return torch.cat(P), torch.cat(L)


def _causal_gt(ts, A, k):
    """precision@k of attributions against ground-truth causal features (malware only)."""
    pres = presence_mask({"tokens": ts["tokens"], "api": ts["api"]})
    top = A.abs().masked_fill(~pres, -1).topk(k, 1).indices
    hits = []
    for i in range(len(top)):
        y = int(ts["y"][i])
        if y == 0:
            continue
        gt = V.causal_feature_ids(V.PLATFORMS[int(ts["platform"][i])], V.FAMILIES[y])
        hits.append(np.mean([int(t) in gt for t in top[i]]))
    return float(np.mean(hits)) if hits else float("nan")


def evaluate(model, calib, data, cfg, log=print, stop=None):
    model.eval()
    R = {"name": model.name}
    bs = cfg.batch_size
    # ---- Table 2 / 5: clean & obfuscated accuracy
    for label, key in CONTEXTS:
        p, _ = predict(model, data[key])
        yb = (data[key]["y"] != 0).float()
        R[f"acc_{label}"] = ((p > 0.5).float() == yb).float().mean().item() * 100
    R["fpr_obf_benign"] = 100 - R["acc_Obfuscated Benign"]
    # ---- Table 9: family F1
    _, pred = predict(model, data["test_all"])
    y = data["test_all"]["y"].numpy()
    f1 = f1_score(y, pred.numpy(), labels=list(range(V.NUM_CLASSES)), average=None, zero_division=0)
    for i, fam in enumerate(V.FAMILIES):
        R[f"f1_{fam}"] = float(f1[i])

    ev = subset(data["test_all"], cfg.eval_n, seed=11)
    # ---- Table 3 / 4 / 6 / 7 / 10
    adv_correct = {a: [] for _, a in ATTACKS}
    ov_adv, align, gt_prec, confs, ys, rel = [], [], [], [], [], []
    for _, b in iterate(ev, bs):
        _check(stop)
        deltas = {}
        for _, a in ATTACKS:
            d = attack(model, b, a, cfg.budget())
            deltas[a] = d
            with torch.no_grad():
                pa = p_malicious(model(b, d)["logits"])
            adv_correct[a].append(((pa > 0.5).float() == b["y_bin"]).float())
        A, _, _ = explain(model, b, need_z_grad=False)
        Aa, _, _ = explain(model, b, delta=deltas["pgd_exp"], need_z_grad=False)
        ov_adv.append(topk_overlap(A, Aa, cfg.topk))
        idx, C = intervention_effects(model, b, A, k=cfg.causal_k)
        align.append(causal_alignment(A, idx, C))
        gt_prec.append(_causal_gt(b, A, cfg.causal_k))
        for d in (None, deltas["pgd_exp"]):
            ph, _, _ = calibrated_confidence(model, calib, b, k=cfg.causal_k, delta=d)
            confs.append(ph); ys.append(b["y_bin"])
        ph, _, _ = calibrated_confidence(model, calib, b, k=cfg.causal_k, delta=deltas["adaptive"])
        rel.append(1 - (ph - b["y_bin"]) ** 2)
    for label, a in ATTACKS:
        R[f"adv_{label}"] = torch.cat(adv_correct[a]).mean().item() * 100
    R["stab_adv"] = torch.cat(ov_adv).mean().item() * 100
    R["causal_align"] = torch.cat(align).mean().item()
    R["causal_gt_precision"] = float(np.nanmean(gt_prec))
    conf, yy = torch.cat(confs).numpy(), torch.cat(ys).numpy()
    R["ece"] = ece_score(conf, yy)
    R["reliability"] = torch.cat(rel).mean().item()
    R["_calib_conf"] = conf.tolist(); R["_calib_y"] = yy.tolist()

    # ---- Table 4: clean vs obfuscated (paired)
    ov_obf = []
    n_half = max(1, cfg.eval_n // 2)
    for ck, ok in [("test_obf_benign_clean", "test_obf_benign"),
                   ("test_poly_malware_clean", "test_poly_malware")]:
        c = subset(data[ck], n_half, seed=5); o = subset(data[ok], n_half, seed=5)
        for (_, bc), (_, bo) in zip(iterate(c, bs), iterate(o, bs)):
            _check(stop)
            A1, _, _ = explain(model, bc, need_z_grad=False)
            A2, _, _ = explain(model, bo, need_z_grad=False)
            ov_obf.append(topk_overlap(A1, A2, cfg.topk))
    R["stab_obf"] = torch.cat(ov_obf).mean().item() * 100

    # ---- Table 8: composite
    clean = np.mean([R["acc_EMBER"], R["acc_Drebin"]]) / 100
    adv = np.mean([R[f"adv_{l}"] for l, _ in ATTACKS]) / 100
    R["composite"] = float(np.mean([clean, adv, R["stab_adv"] / 100, 1 - R["ece"]]))
    log(f"  [{model.name}] clean={clean * 100:.1f}%  adv={adv * 100:.1f}%  "
        f"stab={R['stab_adv']:.1f}%  align={R['causal_align']:.2f}  ECE={R['ece']:.3f}  "
        f"FPR(obf)={R['fpr_obf_benign']:.1f}%  reliability={R['reliability']:.3f}")
    return R


def build_tables(results):
    """results: list of evaluate() dicts -> {table title: (columns, rows)}"""
    T = {}
    def tab(title, cols, fn):
        rows = [[r["name"]] + fn(r) for r in results]
        T[title] = (["Method"] + cols, rows)
    tab("Table 2. Overall Malware Detection Accuracy Across Contextual Datasets (%)",
        [l for l, _ in CONTEXTS], lambda r: [round(r[f"acc_{l}"], 1) for l, _ in CONTEXTS])
    tab("Table 3. Adversarial Accuracy Under Explanation-Aware Attacks (%)",
        [l for l, _ in ATTACKS], lambda r: [round(r[f"adv_{l}"], 1) for l, _ in ATTACKS])
    tab("Table 4. Explanation Stability Index (Attribution Overlap %)",
        ["Clean vs Obfuscated", "Clean vs Adversarial"],
        lambda r: [round(r["stab_obf"], 1), round(r["stab_adv"], 1)])
    tab("Table 5. False Positive Rate on Benign Obfuscated Software (%)",
        ["False Positive Rate"], lambda r: [round(r["fpr_obf_benign"], 1)])
    tab("Table 6. Causal Attribution Alignment Score",
        ["Alignment Score", "Ground-truth causal precision@k"],
        lambda r: [round(r["causal_align"], 2), round(r["causal_gt_precision"], 2)])
    tab("Table 7. Expected Calibration Error (ECE)", ["ECE"], lambda r: [round(r["ece"], 3)])
    tab("Table 8. Robustness-Explainability Trade-Off Score", ["Composite Score"],
        lambda r: [round(r["composite"], 2)])
    tab("Table 9. Detection Performance Across Malware Families (F1-Score)",
        [f.capitalize() for f in V.FAMILIES[1:]], lambda r: [round(r[f"f1_{f}"], 2) for f in V.FAMILIES[1:]])
    tab("Table 10. Deployment Reliability Score Under Adaptive Attacks", ["Reliability Score"],
        lambda r: [round(r["reliability"], 2)])
    return T
