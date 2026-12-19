"""L1 on the real corpus, step 1: DAPT of klue/roberta-base on all member-role speeches of the two camps
(con, dem), whole period (docs/ANALYSIS_PLAN.md §6.1). Same recipe as the benchmark (scripts/p3_bench/lm_dapt.py).

Runs in the `lm` environment, in an external terminal (GPU, about 1 h):

    python scripts/p4_real/dapt_real.py [--resume]

→ data/lm/real/dapt/ (weights, gitignored), results/real/lm_dapt_real.json
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "p3_bench"))
from assembly import tokcache  # noqa: E402
from lm_dapt import train  # noqa: E402

SEED = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=float, default=50e6)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    meta, ids, offsets, itos = tokcache.load()
    del ids, offsets, itos
    rows = meta.index[meta.camp.isin(["con", "dem"])]
    texts = tokcache.texts(meta.loc[rows])
    texts = [texts[r] for r in rows]
    print(f"{len(texts):,} speeches (con + dem, whole period); {time.time() - t0:.0f}s", flush=True)
    (ROOT / "results" / "real").mkdir(parents=True, exist_ok=True)
    train(texts, ROOT / "data" / "lm" / "real", ROOT / "results" / "real" / "lm_dapt_real.json", SEED,
          a.tokens, a.resume, t0)


if __name__ == "__main__":
    main()
