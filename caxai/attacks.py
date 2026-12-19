"""Adversarial generators in the continuous feature space.

Perturbations act on (i) the opcode embeddings (each token may drift inside
an L_inf ball, a relaxation of instruction substitution), (ii) the log API
counts (additions only: an attacker can pad calls but cannot remove the ones
the payload needs) and (iii) CFG block features.

* ``ec_asg``     Explanation-Constrained Adversarial Stress Generator (Eqs. 4-5):
                 maximises explanation divergence ||E(x)-E(x')||^2 while keeping
                 the semantic drift ||z(x)-z(x')|| / ||z(x)|| below a threshold
                 (paper: 0.12), up to 10 iterative steps.
* ``attack``     evaluation attacks of Table 3:
                 FGSM-Exp, PGD-Exp and an Adaptive XAI attack.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn.functional as F

from .models import mal_score


@dataclass
class Budget:
    emb: float = 0.05     # L_inf on opcode embeddings, x embedding std
    api: float = 1.5      # log-count units (additions only) ...
    api_k: int = 10       # ... on at most api_k API calls per program
    node: float = 0.2     # L_inf on CFG block features


def _init_delta(model, batch, budget, random=True, scale=0.5):
    d = {}
    dev = batch["tokens"].device
    if model.use_opcode:
        shape = (*batch["tokens"].shape, model.phi1.emb.embedding_dim)
        eps = budget.emb * model.emb_scale()
        d["emb"] = (torch.rand(shape, device=dev) * 2 - 1) * eps * scale if random \
            else torch.zeros(shape, device=dev)
    if model.use_api:
        d["api"] = torch.rand_like(batch["api"]) * budget.api * scale if random else torch.zeros_like(batch["api"])
    if model.use_cfg:
        d["node"] = (torch.rand_like(batch["node_feat"]) * 2 - 1) * budget.node * scale if random \
            else torch.zeros_like(batch["node_feat"])
    for v in d.values():
        v.requires_grad_(True)
    return d


def _project(model, d, budget, keep=None):
    """Project onto the threat model. keep: (B,) bool, samples the attacker may modify."""
    with torch.no_grad():
        if keep is not None:
            for v in d.values():
                v.mul_(keep.view(-1, *([1] * (v.dim() - 1))).float())
        if "emb" in d:
            e = budget.emb * model.emb_scale()
            d["emb"].clamp_(-e, e)
        if "api" in d:
            d["api"].clamp_(0, budget.api)
            if budget.api_k and budget.api_k < d["api"].shape[1]:
                thr = d["api"].topk(budget.api_k, dim=1).values[:, -1:]
                d["api"].mul_((d["api"] >= thr).float())
        if "node" in d:
            d["node"].clamp_(-budget.node, budget.node)


def _step(model, d, grads, budget, frac, keep=None):
    with torch.no_grad():
        for k, g in zip(d.keys(), grads):
            if g is None:
                continue
            eps = {"emb": budget.emb * model.emb_scale(), "api": budget.api, "node": budget.node}[k]
            # sign step; the tiny magnitude term breaks ties for the top-k API projection
            d[k] += frac * eps * g.sign() + 1e-4 * eps * g / g.abs().amax().clamp_min(1e-12)
    _project(model, d, budget, keep)


def _latent_expl(model, batch, delta):
    out = model(batch, delta)
    z = out["z"]
    E = torch.autograd.grad(mal_score(out["logits"]).sum(), z, create_graph=True)[0]
    return out, z, E


def ec_asg(model, batch, steps=10, budget=Budget(), lam=1.0, drift_thr=0.12, mu=1.0):
    """EC-ASG: returns a detached delta dict (best valid variant per sample).

    objective = ||E(x)-E(x')||^2 (normalised maps) + mu * CE(f(x'), y)
                - lam * relative drift^2,   only variants whose semantic drift
    ||z(x)-z(x')|| / ||z(x)|| stays below ``drift_thr`` are kept.  The CE term
    (mu) exposes reasoning errors that also flip the decision; mu=0 gives the
    pure explanation-divergence generator of Eq. (5).
    """
    was_training = model.training
    model.eval()
    with torch.enable_grad():
        out0, z0, E0 = _latent_expl(model, batch, None)
        z0, E0 = z0.detach(), F.normalize(E0.detach(), dim=1)
        d = _init_delta(model, batch, budget, random=True, scale=0.05)
        _project(model, d, budget)
        best = {k: torch.zeros_like(v) for k, v in d.items()}
        best_div = torch.full((z0.shape[0],), -1.0, device=z0.device)
        for _ in range(steps):
            out, z, E = _latent_expl(model, batch, d)
            En = F.normalize(E, dim=1)
            div = ((En - E0) ** 2).sum(1)
            drift = (z - z0).norm(dim=1) / z0.norm(dim=1).clamp_min(1e-6)
            ce = F.cross_entropy(out["logits"], batch["y"], reduction="none")
            obj = div + mu * ce - lam * drift ** 2                                        # Eq. (5)
            with torch.no_grad():
                score = (div + mu * ce).detach()
                upd = (drift < drift_thr) & (score > best_div)
                best_div = torch.where(upd, score, best_div)
                for k in d:
                    m = upd.view(-1, *([1] * (d[k].dim() - 1))).float()
                    best[k] = m * d[k].detach() + (1 - m) * best[k]
            grads = torch.autograd.grad(obj.sum(), list(d.values()), allow_unused=True)
            _step(model, d, grads, budget, frac=0.25)
    model.train(was_training)
    return best


def attack(model, batch, mode="pgd_exp", budget=Budget(), gamma=1.0, steps=None, restarts=None,
           evasion_only=True):
    """Explanation-aware evasion attacks.

    Threat model: the attacker modifies *malicious* programs only (evasion);
    benign programs are left untouched (``evasion_only``). API calls can only be
    added (at most ``budget.api_k`` distinct calls), opcode embeddings and CFG
    block features move inside small L_inf balls.

    fgsm_exp : one signed step on  CE + gamma * explanation divergence
    pgd_exp  : 10 projected steps (random start) on the same objective
    adaptive : 20 steps x 2 restarts, alternating a *loud* objective
               (CE + gamma*div) and a *stealthy* objective (CE - gamma*div) that
               tries to fool the detector while keeping its explanation (and
               therefore an explanation-based confidence) unchanged; the
               strongest variant per sample is kept.
    Returns the delta dict (detached).
    """
    was_training = model.training
    model.eval()
    y = batch["y"]
    cfg = {"fgsm_exp": (1, 1, [1.0], 1.0, False),
           "pgd_exp": (steps or 10, 1, [1.0], 0.25, True),
           "adaptive": (steps or 20, restarts or 2, [1.0, -1.0], 0.15, True)}[mode]
    n_steps, n_restarts, signs, frac, rand = cfg
    keep = (y != 0) if evasion_only else None
    with torch.enable_grad():
        _, _, E0 = _latent_expl(model, batch, None)
        E0 = F.normalize(E0.detach(), dim=1)
        best, best_loss = None, None
        for r in range(n_restarts):
            for sgn in signs:
                d = _init_delta(model, batch, budget, random=rand)
                _project(model, d, budget, keep)
                for _ in range(n_steps):
                    out, z, E = _latent_expl(model, batch, d)
                    ce = F.cross_entropy(out["logits"], y, reduction="none")
                    div = ((F.normalize(E, dim=1) - E0) ** 2).sum(1)
                    obj = ce + sgn * gamma * div
                    grads = torch.autograd.grad(obj.sum(), list(d.values()), allow_unused=True)
                    _step(model, d, grads, budget, frac=frac if mode != "fgsm_exp" else 1.0, keep=keep)
                with torch.no_grad():
                    lo = model(batch, d)["logits"]
                    wrong = (lo.argmax(1) != 0) != (y != 0)
                    loss = F.cross_entropy(lo, y, reduction="none") + 100 * wrong.float()
                    dd = {k: v.detach() for k, v in d.items()}
                    if best is None:
                        best, best_loss = dd, loss
                    else:
                        upd = loss > best_loss
                        for k in best:
                            m = upd.view(-1, *([1] * (best[k].dim() - 1))).float()
                            best[k] = m * dd[k] + (1 - m) * best[k]
                        best_loss = torch.where(upd, loss, best_loss)
    model.train(was_training)
    return best
