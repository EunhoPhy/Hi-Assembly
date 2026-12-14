"""Read the token cache written by scripts/p2_prep/tokenize_corpus.py (data/tokens/).

    meta, ids, offsets, itos = load()
    meta.i[k] is speech k; its ids are ids[offsets[k]:offsets[k+1]] (global vocab ids, −1 = sentence pad)
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TOK = ROOT / "data" / "tokens"
SPEECHES = ROOT / "data" / "speeches.jsonl.gz"


def load(tok_dir=TOK):
    import pandas as pd
    meta = pd.read_csv(tok_dir / "meta.csv.gz", dtype={"naas_cd": str, "conf": str, "seq": str})
    ids = np.load(tok_dir / "ids.npy")
    offsets = np.load(tok_dir / "offsets.npy")
    itos = []
    with open(tok_dir / "vocab.tsv", encoding="utf-8") as f:
        for line in f:
            itos.append(line.rstrip("\n").rsplit("\t", 1)[0])
    assert len(offsets) == len(meta) + 1
    return meta, ids, offsets, itos


def doc_ids(ids, offsets, rows):
    """Concatenated ids of the speeches ``rows`` (meta row numbers, in the given order)."""
    rows = np.asarray(rows)
    return np.concatenate([ids[offsets[k]:offsets[k + 1]] for k in rows]) if len(rows) else np.zeros(0, np.int32)


def texts(meta_rows):
    """{meta row: masked text} for the given rows of ``meta`` (a DataFrame slice), read from the raw speeches."""
    from .masking import mask
    want = {(str(c), str(s)): (k, d) for k, c, s, d in zip(meta_rows.index, meta_rows.conf, meta_rows.seq, meta_rows.date)}
    if len(want) != len(meta_rows):
        raise RuntimeError("(conf, seq) is not unique among the requested speeches")
    out = {}
    with gzip.open(SPEECHES, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            hit = want.get((str(r["conf"]), str(r["seq"])))
            if hit is not None:
                out[hit[0]] = mask(r["text"], hit[1])
    missing = len(want) - len(out)
    if missing:
        raise RuntimeError(f"{missing} speeches of the cache not found in {SPEECHES}")
    return out
