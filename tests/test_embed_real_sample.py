"""Occurrence sampler of scripts/p4_real/embed_real.py: two camps only, cap per camp × month, k and pos right."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "p4_real"))
from assembly import plan as P  # noqa: E402
from embed_real import sample  # noqa: E402


def test_cap_camps_and_positions(monkeypatch):
    monkeypatch.setattr(P, "OCC_CAP_PER_MONTH", 3)
    itos = ["x", "공정", "y"]
    docs, meta = [], []
    for i in range(12):                                   # 12 speeches in one month: 4 con, 4 dem, 4 other
        camp = ["con", "dem", "oth"][i % 3]
        docs.append(np.array([0, 1, -1, 2, 1], dtype=np.int32))   # two occurrences of 공정 per speech
        meta.append({"camp": camp, "date": "2017-01-05"})
    offsets = np.r_[0, np.cumsum([len(d) for d in docs])]
    ids = np.concatenate(docs)
    occ, counts = sample(pd.DataFrame(meta), ids, offsets, itos, ["공정"])
    camp = pd.DataFrame(meta).camp.to_numpy()[occ.row]
    assert set(camp) == {"con", "dem"} and (pd.Series(camp).value_counts() == 3).all()
    assert counts["공정"] == {"con_dem": 16, "sampled": 6}
    assert (ids[occ.pos] == 1).all()
    for r, k, pos in zip(occ.row, occ.k, occ.pos):
        assert pos == offsets[r] + (1 if k == 0 else 4)
