"""Synthetic malware dataset generator.

Each sample is a static-analysis view of a program, as used in the paper:

* an opcode sequence (fixed length L, paper: 2,000 tokens),
* an API-call frequency vector over the top-300 frequency ranked calls,
* a control-flow graph (max M nodes, paper: 500) with per-block features.

Malicious behaviour is *caused* by family-specific opcode motifs and API calls
(see ``vocab.py``).  Anti-debug / packer APIs are deliberately *correlated*
with malware in the training distribution without being causal, which is the
spurious shortcut that makes standard detectors raise false positives on
obfuscated benign installers.

Semantics-preserving transformations ``T(x)`` (dead-code insertion at 5-15 %,
instruction reordering in windows of 3-7, benign API padding, polymorphic
instruction substitution, dead CFG blocks) are implemented on the raw sample
so that the four evaluation contexts of the paper can be produced:
EMBER-like (PE), Drebin-like (Android), obfuscated benign and polymorphic
malware.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import numpy as np

from . import vocab as V


@dataclass
class DataConfig:
    seed: int = 7
    n_train: int = 3000
    n_val: int = 600
    n_test: int = 1000
    seq_len: int = 256           # paper: 2000
    max_nodes: int = 32          # paper: 500
    android_share: float = 0.5
    malware_share: float = 0.55
    family_weights: tuple = (0.3, 0.25, 0.25, 0.2)   # trojan, ransomware, spyware, loader
    spurious_malware: float = 0.65   # P(packer APIs | malware)  (train/clean)
    spurious_benign: float = 0.08    # P(packer APIs | benign)   (train/clean)
    decoy_rate: float = 0.25         # benign programs that legitimately use 'suspicious' features
    stealth_rate: float = 0.2        # malware with very few causal motifs
    natural_obfuscation: float = 0.15  # fraction of train/test samples lightly obfuscated
    label_noise: float = 0.01


@dataclass
class Sample:
    tokens: list
    api: np.ndarray            # (NUM_APIS,) float32 counts
    node_feat: np.ndarray      # (n_nodes, F)
    edges: list                # list of (src, dst)
    platform: str
    family: str
    meta: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _bg_dist(platform):
    bg = V.PE_BACKGROUND if platform == "pe" else V.DALVIK_BACKGROUND
    ids = np.array([V.OP2ID[k] for k in bg])
    p = np.array(list(bg.values()), dtype=float)
    return ids, p / p.sum()


_BG = {p: _bg_dist(p) for p in V.PLATFORMS}


def _api_ids(names):
    return np.array([V.API2ID[n] for n in names])


def _insert_motif(tokens, motif, rng, drop_prob=0.15):
    m = list(motif)
    if len(m) > 3 and rng.random() < drop_prob:
        del m[rng.integers(len(m))]
    pos = int(rng.integers(0, max(1, len(tokens) - len(m))))
    tokens[pos:pos + len(m)] = [V.OP2ID[t] for t in m]
    return pos, len(m)


# --------------------------------------------------------------------------
# sample generation
# --------------------------------------------------------------------------
def generate_sample(platform, family, cfg: DataConfig, rng: np.random.Generator,
                    spurious_p=None) -> Sample:
    L, M = cfg.seq_len, cfg.max_nodes
    ids, p = _BG[platform]
    tokens = list(rng.choice(ids, size=L, p=p))
    meta = {"decoy": False, "stealth": False, "packed": False}

    # benign motifs appear in every program (malware is still a program)
    for _ in range(max(1, rng.poisson(L / 70))):
        _insert_motif(tokens, V.MOTIFS[platform]["benign"][rng.integers(len(V.MOTIFS[platform]["benign"]))], rng)

    api = np.zeros(V.NUM_APIS, dtype=np.float32)
    ben = _api_ids(V.BENIGN_APIS[platform])
    chosen = rng.choice(ben, size=rng.integers(8, min(25, len(ben))), replace=False)
    api[chosen] += rng.poisson(3, size=len(chosen)) + 1
    fill = _api_ids(V.FILLER_APIS[platform])
    chosen = rng.choice(fill, size=rng.integers(3, 15), replace=False)
    api[chosen] += rng.poisson(1.5, size=len(chosen)) + 1

    if family != "benign":
        stealth = rng.random() < cfg.stealth_rate
        meta["stealth"] = stealth
        lam = (L / 220) if stealth else (L / 90)
        motifs = V.MOTIFS[platform][family]
        for _ in range(max(1, rng.poisson(lam))):
            _insert_motif(tokens, motifs[rng.integers(len(motifs))], rng)
        capis = _api_ids(V.CAUSAL_APIS[platform][family])
        keep = rng.random(len(capis)) < (0.35 if stealth else 0.7)
        if not keep.any():
            keep[rng.integers(len(capis))] = True
        api[capis[keep]] += rng.poisson(3, size=keep.sum()) + 1
        sp = cfg.spurious_malware if spurious_p is None else spurious_p
    else:
        if rng.random() < cfg.decoy_rate:
            # legit software using crypto, dynamic loading, hooks ... one family's
            # *partial* signature (one motif + one or two APIs)
            meta["decoy"] = True
            fam = V.FAMILIES[1 + rng.integers(4)]
            motifs = V.MOTIFS[platform][fam]
            _insert_motif(tokens, motifs[rng.integers(len(motifs))], rng, drop_prob=0.5)
            capis = _api_ids(V.CAUSAL_APIS[platform][fam])
            sel = rng.choice(capis, size=rng.integers(1, 3), replace=False)
            api[sel] += rng.poisson(2, size=len(sel)) + 1
        sp = cfg.spurious_benign if spurious_p is None else spurious_p

    if rng.random() < sp:
        meta["packed"] = True
        obf = _api_ids(V.OBFUSCATION_APIS[platform])
        sel = rng.choice(obf, size=rng.integers(2, len(obf)), replace=False)
        api[sel] += rng.poisson(2, size=len(sel)) + 1

    node_feat, edges = _generate_cfg(platform, family, M, rng, meta)
    return Sample(tokens, api, node_feat, edges, platform, family, meta)


def _generate_cfg(platform, family, M, rng, meta):
    n = int(rng.integers(max(4, M // 2), M + 1))
    F = V.NUM_CFG_FEATURES
    x = np.zeros((n, F), dtype=np.float32)
    x[:, 0] = rng.gamma(2.0, 0.25, size=n)          # block size
    x[:, 1] = rng.poisson(0.6, size=n)               # calls
    x[:, 2] = rng.binomial(1, 0.4, size=n)           # branches
    x[:, 4] = rng.beta(1, 12, size=n)                # crypto density
    x[:, 6] = rng.poisson(0.4, size=n)               # string refs
    edges = [(i, i + 1) for i in range(n - 1)]
    for _ in range(int(n * 0.3)):                    # forward branches
        a = int(rng.integers(0, n - 1)); b = int(rng.integers(a + 1, n))
        edges.append((a, b))
    n_loops = rng.poisson(1.0)
    weak = meta.get("stealth", False)
    if family == "ransomware":
        n_loops += 3 if not weak else 1
    elif family == "spyware":
        n_loops += 2 if not weak else 1
    for _ in range(n_loops):                         # back edges = loops
        b = int(rng.integers(1, n)); a = int(rng.integers(0, b))
        edges.append((b, a)); x[a, 3] = 1.0
        if family == "ransomware":
            x[a:b + 1, 4] += rng.uniform(0.3, 0.7)
        if family == "spyware":
            x[a, 1] += 2
    k = max(1, n // 6)
    hot = rng.choice(n, size=k, replace=False)
    if family == "trojan":
        x[hot, 1] += rng.poisson(4 if not weak else 2, size=k)
    elif family == "loader":
        x[hot, 5] = 1.0                              # indirect jumps (jmp eax / reflection)
        x[hot, 6] += 2
    elif family == "benign" and meta.get("decoy"):
        x[hot[:1], 4] += 0.4
    return x, edges


# --------------------------------------------------------------------------
# semantics-preserving transformations T(x)
# --------------------------------------------------------------------------
@dataclass
class ObfuscationConfig:
    dead_code_rate: tuple = (0.05, 0.15)
    reorder_window: tuple = (3, 7)
    reorder_frac: float = 0.15
    api_padding: int = 6
    packer_prob: float = 0.5
    substitution_prob: float = 0.0
    dead_blocks: int = 3


LIGHT = ObfuscationConfig(dead_code_rate=(0.02, 0.06), reorder_frac=0.05, api_padding=3,
                          packer_prob=0.3, substitution_prob=0.05, dead_blocks=1)
TRAIN_T = ObfuscationConfig(dead_code_rate=(0.05, 0.15), reorder_frac=0.15, api_padding=6,
                            packer_prob=0.8, substitution_prob=0.15, dead_blocks=3)
HEAVY_BENIGN = ObfuscationConfig(dead_code_rate=(0.10, 0.15), reorder_frac=0.25, api_padding=10,
                                 packer_prob=0.95, substitution_prob=0.2, dead_blocks=5)
POLYMORPHIC = ObfuscationConfig(dead_code_rate=(0.10, 0.15), reorder_frac=0.25, api_padding=8,
                                packer_prob=0.6, substitution_prob=0.45, dead_blocks=4)


PACKER_STUB = {"pe": [["xor", "rol", "dec", "jne"], ["xor", "loop"], ["lodsb", "xor", "stosb", "dec", "jne"]],
               "android": [["aget", "xor-int", "aput", "goto"], ["const-string", "invoke-static", "move-result-object"]]}


def obfuscate(s: Sample, oc: ObfuscationConfig, rng: np.random.Generator, L: int, M: int) -> Sample:
    causal = V.causal_feature_ids(s.platform, s.family)
    toks = list(s.tokens)
    # 1) polymorphic substitution with semantically equivalent sequences
    if oc.substitution_prob > 0:
        out = []
        for t in toks:
            name = V.OPCODES[t]
            if name in V.SUBSTITUTIONS and rng.random() < oc.substitution_prob:
                alts = V.SUBSTITUTIONS[name]
                out += [V.OP2ID[a] for a in alts[rng.integers(len(alts))]]
            else:
                out.append(t)
        toks = out
    # 2) instruction reordering inside windows that hold no causal opcode
    if oc.reorder_frac > 0:
        w = int(rng.integers(oc.reorder_window[0], oc.reorder_window[1] + 1))
        for start in range(0, len(toks) - w, w):
            if rng.random() < oc.reorder_frac:
                win = toks[start:start + w]
                if not any(t in causal for t in win):
                    rng.shuffle(win)
                    toks[start:start + w] = win
    # 3) dead-code insertion
    rate = rng.uniform(*oc.dead_code_rate)
    dead = [V.OP2ID[d] for d in V.DEAD_CODE[s.platform]]
    n_ins = int(rate * len(toks))
    for pos in sorted(rng.integers(0, len(toks), size=n_ins))[::-1]:
        toks.insert(int(pos), dead[rng.integers(len(dead))])
    toks = (toks + [V.PAD_ID] * L)[:L]

    api = s.api.copy()
    # 4) benign API padding (+ packer stub, which is semantics preserving)
    pool = np.concatenate([_api_ids(V.BENIGN_APIS[s.platform]), _api_ids(V.FILLER_APIS[s.platform])])
    sel = rng.choice(pool, size=oc.api_padding, replace=False)
    api[sel] += rng.poisson(2, size=len(sel)) + 1
    meta = dict(s.meta)
    if rng.random() < oc.packer_prob:
        # packing: unpacking stub (a short xor/rol decryption loop) + anti-debug APIs.
        # Semantics preserving, but superficially similar to crypto routines.
        stub = PACKER_STUB[s.platform][rng.integers(len(PACKER_STUB[s.platform]))]
        pos = int(rng.integers(0, max(1, L - len(stub))))
        toks[pos:pos + len(stub)] = [V.OP2ID[t] for t in stub]
        obf = _api_ids(V.OBFUSCATION_APIS[s.platform])
        sel = rng.choice(obf, size=rng.integers(2, len(obf)), replace=False)
        api[sel] += rng.poisson(2, size=len(sel)) + 1
        meta["packed"] = True

    # 5) dead CFG blocks (unreachable chains)
    x = s.node_feat.copy(); edges = list(s.edges)
    n = x.shape[0]
    add = min(oc.dead_blocks, M - n)
    if add > 0:
        extra = np.zeros((add, x.shape[1]), dtype=np.float32)
        extra[:, 0] = rng.gamma(1.5, 0.15, size=add)
        extra[:, 2] = 1.0
        x = np.vstack([x, extra])
        src = int(rng.integers(0, n))
        chain = [src] + list(range(n, n + add))
        edges += list(zip(chain[:-1], chain[1:]))
    meta["obfuscated"] = True
    return Sample(toks, api, x, edges, s.platform, s.family, meta)


# --------------------------------------------------------------------------
# dataset assembly
# --------------------------------------------------------------------------
def _encode(samples, L, M):
    N = len(samples)
    tok = np.zeros((N, L), dtype=np.int64)
    api = np.zeros((N, V.NUM_APIS), dtype=np.float32)
    nf = np.zeros((N, M, V.NUM_CFG_FEATURES), dtype=np.float32)
    nmask = np.zeros((N, M), dtype=np.float32)
    E = max(1, max(len(s.edges) for s in samples))
    edges = np.full((N, E, 2), -1, dtype=np.int64)
    y = np.zeros(N, dtype=np.int64)
    plat = np.zeros(N, dtype=np.int64)
    for i, s in enumerate(samples):
        t = (list(s.tokens) + [V.PAD_ID] * L)[:L]
        tok[i] = t
        api[i] = s.api
        n = min(M, s.node_feat.shape[0])
        nf[i, :n] = s.node_feat[:n]; nmask[i, :n] = 1
        e = [(a, b) for a, b in s.edges if a < M and b < M]
        if e:
            edges[i, :len(e)] = np.array(e)
        y[i] = V.FAMILIES.index(s.family)
        plat[i] = V.PLATFORMS.index(s.platform)
    return {"tokens": tok, "api": api, "node_feat": nf, "node_mask": nmask,
            "edges": edges, "y": y, "platform": plat}


def _sample_split(n, cfg, rng, natural_obf=True):
    fw = np.array(cfg.family_weights) / np.sum(cfg.family_weights)
    out = []
    for _ in range(n):
        plat = "android" if rng.random() < cfg.android_share else "pe"
        fam = "benign" if rng.random() > cfg.malware_share else V.FAMILIES[1 + rng.choice(4, p=fw)]
        s = generate_sample(plat, fam, cfg, rng)
        if natural_obf and rng.random() < cfg.natural_obfuscation:
            s = obfuscate(s, LIGHT, rng, cfg.seq_len, cfg.max_nodes)
        out.append(s)
    return out


def build_dataset(cfg: DataConfig, progress=None):
    """Return dict of splits.  Each split is a dict of numpy arrays.

    Splits: train, train_T (paired semantics-preserving variants), val, test_pe
    (EMBER-like), test_android (Drebin-like), test_obf_benign, test_poly_malware,
    plus test_clean_pairs index arrays so obfuscated sets are paired with the
    clean originals (used for explanation stability).
    """
    rng = np.random.default_rng(cfg.seed)
    L, M = cfg.seq_len, cfg.max_nodes
    say = progress or (lambda *a, **k: None)

    say("Generating training programs ...")
    train = _sample_split(cfg.n_train, cfg, rng)
    for s in train:   # label noise
        if rng.random() < cfg.label_noise:
            s.meta["noisy_label"] = True
            s.family = V.FAMILIES[int(rng.integers(len(V.FAMILIES)))]
    say("Generating semantics-preserving variants T(x) ...")
    train_T = [obfuscate(s, TRAIN_T, rng, L, M) for s in train]
    val = _sample_split(cfg.n_val, cfg, rng)
    val_T = [obfuscate(s, TRAIN_T, rng, L, M) for s in val]

    say("Generating test contexts ...")
    test = _sample_split(cfg.n_test, cfg, rng)
    test_pe = [s for s in test if s.platform == "pe"]
    test_android = [s for s in test if s.platform == "android"]
    benign = [s for s in test if s.family == "benign"]
    malware = [s for s in test if s.family != "benign"]
    obf_benign = [obfuscate(s, HEAVY_BENIGN, rng, L, M) for s in benign]
    poly = [obfuscate(s, POLYMORPHIC, rng, L, M) for s in malware]

    splits = {
        "train": _encode(train, L, M), "train_T": _encode(train_T, L, M),
        "val": _encode(val, L, M), "val_T": _encode(val_T, L, M),
        "test_pe": _encode(test_pe, L, M), "test_android": _encode(test_android, L, M),
        "test_obf_benign": _encode(obf_benign, L, M),
        "test_obf_benign_clean": _encode(benign, L, M),
        "test_poly_malware": _encode(poly, L, M),
        "test_poly_malware_clean": _encode(malware, L, M),
        "test_all": _encode(test, L, M),
    }
    splits["meta"] = {"config": asdict(cfg),
                      "train_packed": np.array([s.meta.get("packed", False) for s in train]),
                      "test_meta": [s.meta for s in test]}
    say(f"Dataset ready: {len(train)} train, {len(val)} val, {len(test)} test "
        f"({len(test_pe)} PE / {len(test_android)} Android), {len(obf_benign)} obfuscated benign, "
        f"{len(poly)} polymorphic malware")
    return splits


def describe_sample(split, i, max_tokens=80):
    """Human readable view of one encoded sample (used by the GUI)."""
    toks = [V.OPCODES[t] for t in split["tokens"][i] if t != V.PAD_ID]
    api = split["api"][i]
    top = np.argsort(-api)[:15]
    fam = V.FAMILIES[split["y"][i]]
    plat = V.PLATFORMS[split["platform"][i]]
    n_nodes = int(split["node_mask"][i].sum())
    n_edges = int((split["edges"][i][:, 0] >= 0).sum())
    lines = [f"Platform: {plat.upper()}    Family (label): {fam}",
             f"CFG: {n_nodes} basic blocks, {n_edges} edges",
             f"Opcodes ({len(toks)} tokens, first {max_tokens}):",
             "  " + " ".join(toks[:max_tokens]),
             "Top API calls (count):"]
    lines += [f"  {V.APIS[j]:<40s} {int(api[j])}" for j in top if api[j] > 0]
    return "\n".join(lines)
