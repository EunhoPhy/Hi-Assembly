"""Apply the concept gate on Kiwi tokens and draw the 30 random controls (docs/ANALYSIS_PLAN.md §3.2).

Input: the token cache of scripts/p2_prep/tokenize_corpus.py (data/tokens/). Output: results/concept_gate.json.

Gate, two tiers: at both flips (F1, F2), each of camp(con, dem) × (12 months before, 12 months after) must have
≥ 20 distinct speakers and ≥ 50 usages ("analysis", the set analysed) or ≥ 30 and ≥ 100 ("core", sensitivity).
Multi-token concepts (국정운영) count consecutive tokens.

Control draw (seed 20261214, before any semantic score): nouns (Kiwi NNG) whose corpus count lies within
[min, max] of the analysis-tier concepts' counts, with free-standing share ≥ 0.5, not in the user dictionary,
not a candidate or excluded word, not a mask token, passing the analysis-tier gate. NNG tag and free-standing share
come from ``text_inject.noun_stats`` on a fixed random sample of speeches (the token cache has no tags);
a pool word must occur ≥ 20 times as NNG in that sample. The sample size is recorded in the output.

    python scripts/p2_prep/concept_gate.py [--sample 200000] [--workers 12]
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from assembly import plan as P  # noqa: E402

TOK = ROOT / "data" / "tokens"
OUT = ROOT / "results" / "concept_gate.json"


def load():
    meta = pd.read_csv(TOK / "meta.csv.gz", dtype={"naas_cd": str, "conf": str})
    ids = np.load(TOK / "ids.npy")
    offsets = np.load(TOK / "offsets.npy")
    vocab = pd.read_csv(TOK / "vocab.tsv", sep="\t", header=None, names=["token", "count"],
                        keep_default_na=False, quoting=3)
    return meta, ids, offsets, vocab


def occurrences(ids, offsets, stoi, concepts):
    """{concept name: array of speech indices, one entry per occurrence}."""
    doc_of = np.repeat(np.arange(len(offsets) - 1, dtype=np.int32), np.diff(offsets))
    out = {}
    for c in concepts:
        toks = c if isinstance(c, tuple) else (c,)
        if any(t not in stoi for t in toks):
            out[P.name(c)] = np.zeros(0, np.int32); continue
        hit = ids[:len(ids) - len(toks) + 1] == stoi[toks[0]]
        for k, t in enumerate(toks[1:], 1):
            hit &= ids[k:len(ids) - len(toks) + 1 + k] == stoi[t]
        out[P.name(c)] = doc_of[np.flatnonzero(hit)]
    return out


def cells(meta, occ):
    """Per concept: flip × camp × window → (usages, speakers)."""
    res = {}
    for w, docs in occ.items():
        d = meta.iloc[docs][["date", "camp", "naas_cd"]]
        res[w] = {}
        for f, flip in P.FLIPS.items():
            (a, b), (c, e) = P.windows(flip)
            for win, (lo, hi) in (("pre", (a, b)), ("post", (c, e))):
                sub = d[(d.date >= lo) & (d.date < hi)]
                for camp in P.GATE_CAMPS:
                    s = sub[sub.camp == camp]
                    res[w][f"{f}|{camp}|{win}"] = (int(len(s)), int(s.naas_cd.nunique()))
    return res


def passes(cellmap, tier="analysis"):
    min_s, min_u = P.GATE[tier]
    return all(u >= min_u and s >= min_s for u, s in cellmap.values())


_tok = None


def _init():
    global _tok
    from assembly.tokenizer import Tokenizer
    _tok = Tokenizer(num_workers=1)


def _stats(texts):
    from assembly.text_inject import noun_stats
    n, free = noun_stats([{"text": t} for t in texts], _tok)
    return n, free


def noun_sample(n_sample, workers, seed):
    """NNG counts and free-standing counts on a fixed random sample of the cached speeches (masked text)."""
    from assembly.masking import mask
    total = sum(1 for _ in gzip.open(TOK / "speeches.jsonl.gz", "rt", encoding="utf-8"))
    pick = set(np.random.default_rng(seed).choice(total, min(n_sample, total), replace=False).tolist())
    # the cache keeps tokens, not text: re-read the texts of the picked speeches by (conf, seq)
    keys = {}
    with gzip.open(TOK / "speeches.jsonl.gz", "rt", encoding="utf-8") as f:
        for k, line in enumerate(f):
            if k in pick:
                r = json.loads(line)
                keys[(r["conf"], r["seq"])] = r["date"]
    texts = []
    with gzip.open(ROOT / "data" / "speeches.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            key = (r["conf"], r["seq"])
            if key in keys:
                texts.append(mask(r["text"], keys[key]))
    chunks = [texts[i:i + 2000] for i in range(0, len(texts), 2000)]
    n, free = Counter(), Counter()
    with Pool(workers, initializer=_init) as pool:
        for a, b in pool.imap(_stats, chunks):
            n.update(a); free.update(b)
    return n, free, len(texts), total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=200000)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    t0 = time.time()
    meta, ids, offsets, vocab = load()
    stoi = {t: i for i, t in enumerate(vocab.token)}
    count = dict(zip(vocab.token, vocab["count"]))
    cands = P.STATUS + P.IDENTITY + P.IDENTITY_SECURITY + P.CONTROL_NAMED
    occ = occurrences(ids, offsets, stoi, cands)
    cm = cells(meta, occ)
    gate = {P.name(c): {"class": P.CLASSES[c], "count": int(len(occ[P.name(c)])), "pass": passes(cm[P.name(c)]),
                        "core": passes(cm[P.name(c)], "core"),
                        "cells": {k: {"usages": u, "speakers": s} for k, (u, s) in cm[P.name(c)].items()}}
            for c in cands}
    selected = [w for w, g in gate.items() if g["pass"] and g["class"] != "control"]
    print(f"gate: {len(selected)} concepts pass of {sum(g['class'] != 'control' for g in gate.values())}; "
          f"{time.time() - t0:.0f}s", flush=True)
    for w, g in gate.items():
        mn = min(g["cells"].values(), key=lambda x: min(x["usages"] / P.GATE["analysis"][1], x["speakers"] / P.GATE["analysis"][0]))
        print(f"  {'CORE' if g['core'] else 'PASS' if g['pass'] else '    '} {g['class']:<17} {w:<6} n={g['count']:>7,}  weakest cell u={mn['usages']}, s={mn['speakers']}")

    # ---- control draw
    lo = min(gate[w]["count"] for w in selected)
    hi = max(gate[w]["count"] for w in selected)
    n_nng, free, n_s, total = noun_sample(a.sample, a.workers, P.CONTROL_SEED)
    userdict = {ln.strip() for ln in (ROOT / "data/tokenizer_userdict.txt").read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.startswith("#")}
    banned = set(userdict) | {P.name(c) for c in cands} | set(P.EXCLUDED) | {t for c in cands if isinstance(c, tuple) for t in c}
    pool = [t for t in vocab.token
            if lo <= count[t] <= hi and t not in banned and not t.startswith("〈")
            and n_nng[t] >= 20 and free[t] >= P.MIN_FREE_SHARE * n_nng[t]]
    print(f"control pool before gate: {len(pool)} (count range {lo:,}–{hi:,}; sample {n_s:,} of {total:,} speeches)", flush=True)
    pcm = cells(meta, occurrences(ids, offsets, stoi, pool))
    pool = [t for t in pool if passes(pcm[t])]
    rng = np.random.default_rng(P.CONTROL_SEED)
    pick = sorted(rng.choice(len(pool), min(P.N_RANDOM_CONTROLS, len(pool)), replace=False).tolist())
    controls = [pool[i] for i in pick]
    core = [w for w in selected if gate[w]["core"]]
    out = {"plan": "docs/ANALYSIS_PLAN.md §3.2", "tiers": P.GATE, "gate": gate, "selected": selected, "core": core,
           "selected_by_class": {k: [w for w in selected if gate[w]["class"] == k] for k in ("status", "identity", "identity_security")},
           "core_by_class": {k: [w for w in core if gate[w]["class"] == k] for k in ("status", "identity", "identity_security")},
           "named_controls_pass": [w for w in P.CONTROL_NAMED if gate[w]["pass"]],
           "random_controls": controls,
           "control_draw": {"seed": P.CONTROL_SEED, "count_range": [lo, hi], "pool_after_gate": len(pool),
                            "noun_sample_speeches": n_s, "corpus_speeches": total, "min_free_share": P.MIN_FREE_SHARE},
           "seconds": round(time.time() - t0)}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("selected:", out["selected_by_class"])
    print("controls:", controls)
    print("→", OUT.relative_to(ROOT), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
