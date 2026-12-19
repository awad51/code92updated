"""Figures 4-7 of the paper plus the REPO-XAI Pareto plot (matplotlib)."""
from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure

from .metrics import CONTEXTS, ATTACKS

PROPOSED_COLOR = "#2a6fdb"
BASE_COLORS = ["#9aa5b1", "#c3a37a", "#8fb39a", "#b58db6", "#d08c7f"]


def _colors(results):
    out, j = [], 0
    for r in results:
        if r["name"].startswith("Proposed"):
            out.append(PROPOSED_COLOR)
        else:
            out.append(BASE_COLORS[j % len(BASE_COLORS)]); j += 1
    return out


def _short(name):
    return name.replace(" Detection", "").replace(" Architecture", "").replace(" Algorithm", "")


def _grouped(ax, results, groups, key_fn, ylabel, title, ylim=None):
    n = len(results)
    x = np.arange(len(groups))
    w = 0.8 / n
    for i, (r, c) in enumerate(zip(results, _colors(results))):
        ax.bar(x + (i - (n - 1) / 2) * w, [key_fn(r, g) for g in groups], w, label=_short(r["name"]),
               color=c, edgecolor="white", linewidth=0.5)
    ax.set_xticks(x); ax.set_xticklabels(groups)
    ax.set_ylabel(ylabel); ax.set_title(title, fontsize=11, loc="left")
    if ylim:
        ax.set_ylim(*ylim)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))


def fig_accuracy(results, fig=None):
    fig = fig or Figure(figsize=(8, 4.5))
    ax = fig.add_subplot(111)
    _grouped(ax, results, [l for l, _ in CONTEXTS], lambda r, g: r[f"acc_{g}"], "Accuracy (%)",
             "Fig. 4  Detection accuracy across contextual datasets", (0, 105))
    fig.tight_layout(); return fig


def fig_adversarial(results, fig=None):
    fig = fig or Figure(figsize=(8, 4.5))
    ax = fig.add_subplot(111)
    _grouped(ax, results, [l for l, _ in ATTACKS], lambda r, g: r[f"adv_{g}"], "Adversarial accuracy (%)",
             "Fig. 5  Accuracy under explanation-aware attacks", (0, 105))
    fig.tight_layout(); return fig


def fig_calibration(results, fig=None):
    fig = fig or Figure(figsize=(8, 4.5))
    ax1, ax2 = fig.add_subplot(121), fig.add_subplot(122)
    for r, c in zip(results, _colors(results)):
        conf = np.asarray(r["_calib_conf"]); y = np.asarray(r["_calib_y"])
        pred = conf > 0.5
        cc = np.where(pred, conf, 1 - conf); corr = (pred == (y > 0.5)).astype(float)
        bins = np.linspace(0.5, 1, 6)
        xs, ys = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (cc >= lo) & (cc <= hi)
            if m.sum() > 3:
                xs.append(cc[m].mean()); ys.append(corr[m].mean())
        ax1.plot(xs, ys, "o-", color=c, lw=2 if c == PROPOSED_COLOR else 1.2, ms=4, label=_short(r["name"]))
    ax1.plot([0.5, 1], [0.5, 1], "k--", lw=0.8)
    ax1.set_xlabel("Confidence"); ax1.set_ylabel("Accuracy"); ax1.set_title("Reliability diagram", fontsize=10, loc="left")
    ax1.legend(fontsize=6, frameon=False)
    names = [_short(r["name"]) for r in results]
    ax2.barh(names, [r["ece"] for r in results], color=_colors(results))
    ax2.invert_yaxis(); ax2.set_xlabel("ECE (lower is better)"); ax2.tick_params(axis="y", labelsize=7)
    ax2.set_title("Expected calibration error", fontsize=10, loc="left")
    for a in (ax1, ax2):
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Fig. 6  Calibration under clean + adversarial inputs", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(); return fig


def fig_overall(results, fig=None):
    """Fig. 7 radar of normalised metrics."""
    fig = fig or Figure(figsize=(7, 5.5))
    ax = fig.add_subplot(111, polar=True)
    labels = ["Clean acc", "Adv acc", "Stability", "Causal align", "1-ECE", "1-FPR", "Reliability"]
    def vals(r):
        return [np.mean([r["acc_EMBER"], r["acc_Drebin"]]) / 100,
                np.mean([r[f"adv_{l}"] for l, _ in ATTACKS]) / 100,
                r["stab_adv"] / 100, max(0, r["causal_align"]), 1 - r["ece"],
                1 - r["fpr_obf_benign"] / 100, r["reliability"]]
    ang = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist(); ang += ang[:1]
    for r, c in zip(results, _colors(results)):
        v = vals(r); v += v[:1]
        lw = 2.2 if c == PROPOSED_COLOR else 1
        ax.plot(ang, v, color=c, lw=lw, label=_short(r["name"]))
        if c == PROPOSED_COLOR:
            ax.fill(ang, v, color=c, alpha=0.12)
    ax.set_xticks(ang[:-1]); ax.set_xticklabels(labels, fontsize=8); ax.set_ylim(0, 1)
    ax.legend(fontsize=7, frameon=False, loc="upper right", bbox_to_anchor=(1.35, 1.1))
    ax.set_title("Fig. 7  Overall result analysis", fontsize=11, loc="left")
    fig.tight_layout(); return fig


def fig_pareto(records, fig=None):
    fig = fig or Figure(figsize=(8, 4.5))
    ax1, ax2 = fig.add_subplot(121), fig.add_subplot(122)
    for r in records:
        c = PROPOSED_COLOR if r.get("selected") else ("#555" if r.get("pareto") else "#bbb")
        mk = "*" if r.get("selected") else "o"
        s = 180 if r.get("selected") else 50
        ax1.scatter(r["accuracy"], r["adv_accuracy"], c=c, marker=mk, s=s)
        ax1.annotate(r["name"], (r["accuracy"], r["adv_accuracy"]), fontsize=7, xytext=(4, 4), textcoords="offset points")
        ax2.scatter(r["stability"], r["calibration"], c=c, marker=mk, s=s)
        ax2.annotate(r["name"], (r["stability"], r["calibration"]), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax1.set_xlabel("Clean accuracy"); ax1.set_ylabel("Adversarial accuracy")
    ax2.set_xlabel("Explanation stability"); ax2.set_ylabel("1 - ECE")
    for a in (ax1, ax2):
        a.spines[["top", "right"]].set_visible(False); a.grid(alpha=0.25)
    fig.suptitle("REPO-XAI candidates (dark = Pareto-optimal, star = deployment point)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(); return fig


def fig_training(history, fig=None):
    fig = fig or Figure(figsize=(8, 4.5))
    ax = fig.add_subplot(111)
    for tag, pts in history.items():
        if not pts:
            continue
        xs = [p[0] for p in pts]
        key = "J" if "J" in pts[0][1] else ("loss" if "loss" in pts[0][1] else "cls")
        ax.plot(xs, [p[1][key] for p in pts], marker="o", ms=3, label=f"{tag} ({key})")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.set_title("Training curves", fontsize=11, loc="left")
    ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=0.25)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); return fig


FIGURE_FILES = {
    "Fig. 4 Accuracy across datasets": "fig4_accuracy.png",
    "Fig. 5 Adversarial performance": "fig5_adversarial.png",
    "Fig. 6 Calibration": "fig6_calibration.png",
    "Fig. 7 Overall (radar)": "fig7_overall_radar.png",
}

FIGURES = {
    "Fig. 4 Accuracy across datasets": fig_accuracy,
    "Fig. 5 Adversarial performance": fig_adversarial,
    "Fig. 6 Calibration": fig_calibration,
    "Fig. 7 Overall (radar)": fig_overall,
}
