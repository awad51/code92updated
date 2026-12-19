"""Explanations, causal interventions and coherence scores.

* ``explain``            input-level attributions A(x) (gradient x input) over the
                         interpretable feature space [opcodes | APIs], plus the
                         latent explanation E(x) = grad_z f(z) of Eq. (4).
* ``intervention_effects`` causal relevance C_i of feature i estimated with
                         do(x_i := 0): the opcode is replaced by NOP everywhere /
                         the API call is removed (Eq. 7).
* ``coherence``          scalar explanation coherence s in [0,1] used by EG-DCN:
                         local attribution stability + causal agreement.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from . import vocab as V
from .models import mal_score, p_malicious


def explain(model, batch, delta=None, create_graph=False, need_z_grad=True):
    """Return (A, E, out).

    A : (B, NUM_FEATURES) gradient x input attributions
    E : (B, d_z) latent explanation map grad_z f(z)  (Eq. 4)
    """
    with torch.enable_grad():
        inp = model.encode_inputs(batch, delta)
        if "api" in inp and not inp["api"].requires_grad:
            inp["api"] = inp["api"].detach().requires_grad_(True)
        if "emb" in inp and not inp["emb"].requires_grad:
            inp["emb"] = inp["emb"].detach().requires_grad_(True)
        out = model.forward_from_inputs(inp, batch)
        s = mal_score(out["logits"]).sum()
        targets, names = [], []
        if "emb" in inp:
            targets.append(inp["emb"]); names.append("emb")
        if "api" in inp:
            targets.append(inp["api"]); names.append("api")
        if need_z_grad:
            targets.append(out["z"]); names.append("z")
        grads = torch.autograd.grad(s, targets, create_graph=create_graph, allow_unused=True)
    g = dict(zip(names, grads))
    B = batch["tokens"].shape[0]
    dev = batch["tokens"].device
    a_op = torch.zeros(B, V.VOCAB_SIZE, device=dev)
    a_api = torch.zeros(B, V.NUM_APIS, device=dev)
    if "emb" in g and g["emb"] is not None:
        pos = (g["emb"] * inp["emb"]).sum(-1) * batch["tok_mask"]
        a_op = a_op.scatter_add(1, batch["tokens"], pos)
        a_op = torch.cat([torch.zeros_like(a_op[:, :1]), a_op[:, 1:]], 1)   # drop <pad>
    if "api" in g and g["api"] is not None:
        a_api = g["api"] * inp["api"]
    A = torch.cat([a_op, a_api], 1)
    E = g.get("z")
    if E is None:
        E = torch.zeros_like(out["z"])
    return A, E, out


def l1_normalize(a, eps=1e-8):
    return a / (a.abs().sum(-1, keepdim=True) + eps)


def topk_overlap(a, b, k=10):
    """Explanation Stability Index: |topk(a) & topk(b)| / k  (per sample)."""
    ia = a.abs().topk(k, dim=1).indices
    ib = b.abs().topk(k, dim=1).indices
    hit = (ia.unsqueeze(2) == ib.unsqueeze(1)).any(2).float().sum(1)
    return hit / k


def intervene(batch, feat):
    """Apply do(x_feat := 0) for one feature per sample. feat: (B,) feature ids."""
    b = dict(batch)
    is_op = feat < V.VOCAB_SIZE
    tok = batch["tokens"]
    hit = (tok == feat.unsqueeze(1)) & is_op.unsqueeze(1)
    b["tokens"] = torch.where(hit, torch.full_like(tok, V.NOP_ID), tok)
    api = batch["api"].clone()
    rows = (~is_op).nonzero(as_tuple=True)[0]
    if len(rows):
        api[rows, feat[rows] - V.VOCAB_SIZE] = 0.0
    b["api"] = api
    return b


def add_delta(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return {k: a.get(k, 0) + b.get(k, 0) for k in set(a) | set(b)}


@torch.no_grad()
def intervention_effects(model, batch, A, k=8, candidates=None, delta=None):
    """Causal effects C (B,k) of the k most attributed present features.

    C_i = f(x) - f(do(x_i := 0)) measured on the malicious score.
    """
    present = presence_mask(batch)
    scores = A.abs().masked_fill(~present, -1.0)
    idx = scores.topk(k, dim=1).indices if candidates is None else candidates
    was = model.training
    model.eval()
    s0 = mal_score(model(batch, delta)["logits"])
    C = torch.zeros(idx.shape, device=A.device)
    for j in range(idx.shape[1]):
        bj = intervene(batch, idx[:, j])
        C[:, j] = s0 - mal_score(model(bj, delta)["logits"])
    model.train(was)
    return idx, C


def presence_mask(batch):
    B = batch["tokens"].shape[0]
    dev = batch["tokens"].device
    op = torch.zeros(B, V.VOCAB_SIZE, dtype=torch.bool, device=dev)
    op.scatter_(1, batch["tokens"], True)
    op[:, V.PAD_ID] = False
    op[:, V.NOP_ID] = False
    return torch.cat([op, batch["api"] > 0], 1)


def causal_alignment(A, idx, C):
    """Cosine agreement between attributions and intervention effects (Table 6)."""
    a = A.gather(1, idx)
    return F.cosine_similarity(a, C, dim=1, eps=1e-8)


def noise_delta(model, batch, sigma=0.05):
    d = {}
    if model.use_opcode:
        e_shape = (*batch["tokens"].shape, model.phi1.emb.embedding_dim)
        d["emb"] = torch.randn(e_shape, device=batch["tokens"].device) * sigma * model.emb_scale()
    if model.use_cfg:
        d["node"] = torch.randn_like(batch["node_feat"]) * sigma
    if model.use_api:
        d["api"] = torch.randn_like(batch["api"]) * sigma * 2
    return d


def coherence(model, batch, A=None, k=8, delta=None):
    """Explanation coherence s in [0,1] = mean of
       (i) local stability  cos(A(x), A(x + eta)) and
      (ii) causal agreement cos(A_topk, C_topk)."""
    was = model.training
    model.eval()
    if A is None:
        A, _, _ = explain(model, batch, delta=delta, need_z_grad=False)
    A = A.detach()
    A2, _, _ = explain(model, batch, delta=add_delta(delta, noise_delta(model, batch)), need_z_grad=False)
    stab = (F.cosine_similarity(A, A2.detach(), dim=1) + 1) / 2
    idx, C = intervention_effects(model, batch, A, k=k, delta=delta)
    model.train(was)
    caus = (causal_alignment(A, idx, C) + 1) / 2
    return (0.5 * (stab + caus)).detach(), stab.detach(), caus.detach()


def calibrated_confidence(model, calibrator, batch, k=8, delta=None):
    """p_hat (explanation-aware malicious probability), raw p and s."""
    was = model.training
    model.eval()
    with torch.no_grad():
        p = p_malicious(model(batch, delta)["logits"])
    s, _, _ = coherence(model, batch, k=k, delta=delta)
    model.train(was)
    if calibrator is None:
        return p, p, s
    with torch.no_grad():
        return calibrator(p, s), p, s
