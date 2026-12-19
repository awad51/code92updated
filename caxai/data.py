"""Turn numpy splits into torch batches."""
from __future__ import annotations

import numpy as np
import torch

from . import vocab as V
from .models import normalized_adjacency


def to_tensors(split, device="cpu"):
    return {k: torch.as_tensor(v, device=device) for k, v in split.items()}


def make_batch(ts, idx):
    """ts: tensor split, idx: LongTensor of sample indices."""
    b = {"tokens": ts["tokens"][idx], "api": ts["api"][idx],
         "node_feat": ts["node_feat"][idx], "node_mask": ts["node_mask"][idx],
         "y": ts["y"][idx], "platform": ts["platform"][idx]}
    b["tok_mask"] = (b["tokens"] != V.PAD_ID).float()
    b["adj"] = normalized_adjacency(ts["edges"][idx], b["node_mask"])
    b["y_bin"] = (b["y"] != 0).float()
    return b


def iterate(ts, batch_size, shuffle=False, generator=None, limit=None):
    n = ts["y"].shape[0]
    order = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    if limit is not None:
        order = order[:limit]
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        yield idx, make_batch(ts, idx)


def subset(ts, n, seed=0):
    N = ts["y"].shape[0]
    if n is None or n >= N:
        return ts
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(N, generator=g)[:n]
    return {k: v[idx] for k, v in ts.items()}


def concat(*tss):
    keys = tss[0].keys()
    out = {}
    for k in keys:
        if k == "edges":
            E = max(t[k].shape[1] for t in tss)
            parts = []
            for t in tss:
                e = t[k]
                if e.shape[1] < E:
                    pad = torch.full((e.shape[0], E - e.shape[1], 2), -1, dtype=e.dtype)
                    e = torch.cat([e, pad], 1)
                parts.append(e)
            out[k] = torch.cat(parts, 0)
        else:
            out[k] = torch.cat([t[k] for t in tss], 0)
    return out


def pad_edges_like(a, b):
    """Make the edge arrays of two paired splits the same width."""
    E = max(a["edges"].shape[1], b["edges"].shape[1])
    for t in (a, b):
        e = t["edges"]
        if e.shape[1] < E:
            pad = torch.full((e.shape[0], E - e.shape[1], 2), -1, dtype=e.dtype)
            t["edges"] = torch.cat([e, pad], 1)
