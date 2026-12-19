"""Load one injected benchmark corpus (scripts/p3_bench/build_corpus.py) as text and as ids.

    c = load_corpus(seed)
    c.rows_a, c.ids_a, c.off_a           camp A (untouched): meta rows, cached ids, offsets
    c.rows_b, c.ids_b, c.off_b           camp B (edited, after C3 removal): meta rows, ids (global + extra), offsets
    c.texts(rows, camp)                  {row: masked text}; camp B gives the edited text where there is one
    c.roles, c.report, c.itos            roles.json, report.json, vocab (global + extra)
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

from . import tokcache

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "data" / "bench"


class Corpus:
    def __init__(self, seed):
        d = BENCH / f"seed{seed}"
        self.seed, self.dir = seed, d
        self.roles = json.loads((d / "roles.json").read_text(encoding="utf-8"))
        self.report = json.loads((d / "report.json").read_text(encoding="utf-8"))
        self.meta, ids, offsets, itos = tokcache.load()
        extra = [ln for ln in (d / "extra_vocab.txt").read_text(encoding="utf-8").splitlines() if ln]
        self.itos = itos + extra
        cell = self.meta[self.meta.dae == self.roles["cell"]["dae"]]
        self.rows_a = cell.index[cell.camp == self.roles["cell"]["A"]].to_numpy()
        lens = np.diff(offsets)[self.rows_a]
        self.ids_a = tokcache.doc_ids(ids, offsets, self.rows_a)
        self.off_a = np.r_[0, np.cumsum(lens)]
        self.rows_b = np.load(d / "B_rows.npy")
        self.ids_b = np.load(d / "B_ids.npy")
        self.off_b = np.load(d / "B_offsets.npy")
        self._edited = None

    def edited(self):
        if self._edited is None:
            self._edited = {}
            with gzip.open(self.dir / "edited.jsonl.gz", "rt", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    self._edited[r["row"]] = r["text"]
        return self._edited

    def texts(self, rows, camp):
        """{row: masked text}; for camp "B" the edited version replaces the original where it exists."""
        rows = np.asarray(sorted(set(int(r) for r in rows)))
        ed = self.edited() if camp == "B" else {}
        need = [r for r in rows if r not in ed]
        out = tokcache.texts(self.meta.loc[need]) if need else {}
        out.update({r: ed[r] for r in rows if r in ed})
        return out


def load_corpus(seed):
    return Corpus(seed)
