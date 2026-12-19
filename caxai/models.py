"""Neural components.

Proposed model (paper, Fig. 1):
    phi_1  opcode-sequence encoder   -> 128-d
    phi_2  API-trace encoder         ->  96-d
    phi_3  control-flow-graph encoder -> 128-d
    Phi    fusion operator           -> 256-d semantic embedding z   (Eq. 1)
    f_theta classifier head on z
    EG-DCN explanation-guided calibration  p_hat = sigma(a*logit(p) + b*s + c)  (Eq. 9)

Baselines from Tables 2-10 are re-implemented as simplified stand-ins that
share the same interface so every attack / explanation metric is applied to
all models identically:
    [3]  HW-Algorithm Codesign      compact multimodal net with 8-bit fake quantisation
    [8]  One-Class Robust Detection multimodal net + Deep-SVDD compactness on benign
    [25] Novel DL Architecture      full multimodal net, plain cross-entropy
    [30] Autoencoder-Based Detection multimodal encoder + reconstruction decoder
    [35] Opcode Runtime DL          opcode-sequence-only CNN

All networks use smooth activations (SiLU) because explanation losses need
second-order gradients (ReLU networks have zero curvature almost everywhere).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import vocab as V


# --------------------------------------------------------------------------
# encoders
# --------------------------------------------------------------------------
class OpcodeEncoder(nn.Module):          # phi_1
    def __init__(self, out_dim=128, emb_dim=64, width=128):
        super().__init__()
        self.emb = nn.Embedding(V.VOCAB_SIZE, emb_dim, padding_idx=V.PAD_ID)
        self.c1 = nn.Conv1d(emb_dim, width, 3, padding=1)
        self.c2 = nn.Conv1d(width, width, 5, padding=4, dilation=2)
        self.c3 = nn.Conv1d(width, width, 3, padding=2, dilation=2)
        self.out = nn.Linear(2 * width, out_dim)

    def embed(self, tokens):
        return self.emb(tokens)

    def forward(self, e, mask):
        h = e.transpose(1, 2)
        h = F.silu(self.c1(h))
        h = F.silu(self.c2(h)) + h
        h = F.silu(self.c3(h)) + h
        m = mask.unsqueeze(1)
        hmax = (h - 1e4 * (1 - m)).amax(-1)
        hmean = (h * m).sum(-1) / m.sum(-1).clamp_min(1)
        return F.silu(self.out(torch.cat([hmax, hmean], -1)))


class ApiEncoder(nn.Module):             # phi_2
    def __init__(self, out_dim=96, hidden=192):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(V.NUM_APIS, hidden), nn.SiLU(),
                                 nn.Linear(hidden, out_dim), nn.SiLU())

    def forward(self, a):
        return self.net(a)


class CFGEncoder(nn.Module):             # phi_3 (2-layer GCN + mean/max readout)
    def __init__(self, out_dim=128, hidden=64):
        super().__init__()
        self.l1 = nn.Linear(V.NUM_CFG_FEATURES, hidden)
        self.l2 = nn.Linear(hidden, out_dim)
        self.out = nn.Linear(2 * out_dim, out_dim)

    def forward(self, x, adj, mask):
        h = F.silu(adj @ self.l1(x))
        h = F.silu(adj @ self.l2(h))
        m = mask.unsqueeze(-1)
        hmean = (h * m).sum(1) / m.sum(1).clamp_min(1)
        hmax = (h - 1e4 * (1 - m)).amax(1)
        return F.silu(self.out(torch.cat([hmean, hmax], -1)))


def normalized_adjacency(edges, mask):
    """edges (B,E,2) with -1 padding -> D^-1/2 (A + A^T + I) D^-1/2."""
    B, M = mask.shape
    adj = torch.zeros(B, M, M, device=mask.device)
    valid = edges[..., 0] >= 0
    b_idx = torch.arange(B, device=mask.device).unsqueeze(1).expand_as(edges[..., 0])
    src, dst = edges[..., 0].clamp_min(0), edges[..., 1].clamp_min(0)
    adj[b_idx[valid], src[valid], dst[valid]] = 1.0
    adj = ((adj + adj.transpose(1, 2)) > 0).float()
    adj = adj + torch.diag_embed(mask)
    deg = adj.sum(-1).clamp_min(1)
    dinv = deg.pow(-0.5)
    return dinv.unsqueeze(-1) * adj * dinv.unsqueeze(1)


class FakeQuant(torch.autograd.Function):
    """8-bit uniform fake quantisation with straight-through gradient."""
    @staticmethod
    def forward(ctx, x, bits=8):
        scale = x.detach().abs().amax().clamp_min(1e-6) / (2 ** (bits - 1) - 1)
        return torch.round(x / scale) * scale

    @staticmethod
    def backward(ctx, g):
        return g, None


# --------------------------------------------------------------------------
# multimodal detector
# --------------------------------------------------------------------------
class MultiModalDetector(nn.Module):
    def __init__(self, name="Proposed Model", use_opcode=True, use_api=True, use_cfg=True,
                 d_op=128, d_api=96, d_cfg=128, d_z=256, num_classes=V.NUM_CLASSES,
                 quantize=False, decoder=False, svdd=False):
        super().__init__()
        self.name = name
        self.use_opcode, self.use_api, self.use_cfg = use_opcode, use_api, use_cfg
        self.quantize, self.svdd = quantize, svdd
        dims = 0
        if use_opcode:
            self.phi1 = OpcodeEncoder(d_op); dims += d_op
        if use_api:
            self.phi2 = ApiEncoder(d_api); dims += d_api
        if use_cfg:
            self.phi3 = CFGEncoder(d_cfg); dims += d_cfg
        self.fusion = nn.Sequential(nn.Linear(dims, d_z), nn.SiLU(), nn.Linear(d_z, d_z),
                                    nn.LayerNorm(d_z))
        self.head = nn.Sequential(nn.Linear(d_z, 128), nn.SiLU(), nn.Dropout(0.1),
                                  nn.Linear(128, num_classes))
        self.decoder = None
        if decoder:
            self.decoder = nn.Sequential(nn.Linear(d_z, 256), nn.SiLU(),
                                         nn.Linear(256, V.NUM_APIS + V.VOCAB_SIZE))
        if svdd:
            self.register_buffer("center", torch.zeros(d_z))
        self.d_z = d_z

    # ---- step 1: continuous inputs (the space attacks and attributions act on)
    def encode_inputs(self, batch, delta=None):
        inp = {}
        if self.use_opcode:
            e = self.phi1.embed(batch["tokens"])
            if delta is not None and "emb" in delta:
                e = e + delta["emb"] * batch["tok_mask"].unsqueeze(-1)
            inp["emb"] = e
        if self.use_api:
            a = torch.log1p(batch["api"])
            if delta is not None and "api" in delta:
                a = a + delta["api"]
            inp["api"] = a
        if self.use_cfg:
            x = batch["node_feat"]
            if delta is not None and "node" in delta:
                x = (x + delta["node"] * batch["node_mask"].unsqueeze(-1)).clamp_min(0)
            inp["node"] = x
        return inp

    # ---- step 2: z and logits from continuous inputs
    def forward_from_inputs(self, inp, batch):
        parts = []
        if self.use_opcode:
            parts.append(self.phi1(inp["emb"], batch["tok_mask"]))
        if self.use_api:
            parts.append(self.phi2(inp["api"]))
        if self.use_cfg:
            parts.append(self.phi3(inp["node"], batch["adj"], batch["node_mask"]))
        h = torch.cat(parts, -1)
        if self.quantize:
            h = FakeQuant.apply(h)
        z = self.fusion(h)                                   # Eq. (1)
        if self.quantize:
            z = FakeQuant.apply(z)
        logits = self.head(z)
        out = {"z": z, "logits": logits}
        if self.decoder is not None:
            out["recon"] = self.decoder(z)
        return out

    def forward(self, batch, delta=None):
        inp = self.encode_inputs(batch, delta)
        out = self.forward_from_inputs(inp, batch)
        out["inputs"] = inp
        return out

    def emb_scale(self):
        if not self.use_opcode:
            return 1.0
        return float(self.phi1.emb.weight[1:].detach().std())


class EGDCN(nn.Module):
    """Explanation-Guided Defense Calibration Network (Eq. 9).

    p_hat = sigma(alpha * logit(p) + beta * (s - 0.5) + gamma)
    p : detector's malicious probability, s : explanation coherence in [0,1].
    (The paper writes sigma(alpha p + beta s); the logit keeps the map
    monotone and lets alpha act as a temperature.)
    """
    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.beta = nn.Parameter(torch.tensor(0.0))
        self.gamma = nn.Parameter(torch.tensor(0.0))

    def forward(self, p, s):
        p = p.clamp(1e-5, 1 - 1e-5)
        return torch.sigmoid(self.alpha * torch.logit(p) + self.beta * (s - 0.5) + self.gamma)


# --------------------------------------------------------------------------
# model zoo
# --------------------------------------------------------------------------
BASELINES = {
    "HW Algorithm Codesign [3]": dict(d_op=64, d_api=48, d_cfg=64, d_z=128, quantize=True),
    "One-Class Robust Detection [8]": dict(svdd=True),
    "Novel DL Architecture [25]": dict(),
    "Autoencoder-Based Detection [30]": dict(decoder=True),
    "Opcode Runtime DL [35]": dict(use_api=False, use_cfg=False, d_op=192),
}
PROPOSED = "Proposed Model"


def build_model(name):
    if name == PROPOSED:
        return MultiModalDetector(PROPOSED)
    return MultiModalDetector(name, **BASELINES[name])


def mal_score(logits):
    """Scalar malicious evidence: logsumexp over malware families minus benign logit."""
    return torch.logsumexp(logits[:, 1:], dim=1) - logits[:, 0]


def p_malicious(logits):
    return 1.0 - torch.softmax(logits, dim=1)[:, 0]
