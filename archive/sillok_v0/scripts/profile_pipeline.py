"""Stage-level timing of one TR fit + one permutation, to rank optimisation targets.

    python scripts/profile_pipeline.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT.parents[1] / "src"))   # repo-level src/ → core
import numpy as np  # noqa: E402

from corpus import ERA_NAMES, Tokenizer, era_of, frame_weights, load_jsonl  # noqa: E402
from core.embed import build_vocab, cooc, encode, ppmi, svd_embed  # noqa: E402

T = {}


def tic(k, t0):
    T[k] = T.get(k, 0) + time.perf_counter() - t0


t0 = time.perf_counter(); docs = load_jsonl(ROOT / "data" / "sillok_snippets.jsonl.gz"); tic("load_jsonl", t0)
t0 = time.perf_counter(); tok = Tokenizer.fit(docs); tic("tokenizer_fit", t0)
t0 = time.perf_counter()
for d in docs:
    d["toks"] = tok(d["text"])
tic("tokenize_all", t0)
t0 = time.perf_counter(); stoi, itos, _ = build_vocab(docs, None, 20); tic("build_vocab", t0)
t0 = time.perf_counter(); frame_weights(docs, lambda d: era_of(d["king_no"])); tic("frame_weights", t0)
V = len(stoi)
byp = {e: [d for d in docs if era_of(d["king_no"]) == e] for e in ERA_NAMES}
arrs, rids, wts = [], [], []
t0 = time.perf_counter()
for j, e in enumerate(ERA_NAMES):
    a, w = encode(byp[e], stoi, 3, with_weights=True)
    arrs.append(a); wts.append(w); rids.append(np.where(a >= 0, a + j * V, -1))
tic("encode (python loop)", t0)
arr, rid, wt = map(np.concatenate, (arrs, rids, wts))
t0 = time.perf_counter(); M = cooc(arr, V, 3, row_ids=rid, n_rows=V * 6, weights=wt); tic("cooc (sparse build)", t0)
t0 = time.perf_counter(); P = ppmi(M); tic("ppmi", t0)
t0 = time.perf_counter(); X = svd_embed(P, 100); tic("svds k=100", t0)
from sklearn.utils.extmath import randomized_svd  # noqa: E402
t0 = time.perf_counter(); randomized_svd(P, 100, n_iter=5, random_state=0); tic("[alt] randomized_svd k=100", t0)
tot = sum(v for k, v in T.items() if not k.startswith("[alt]"))
print(f"V={V}, matrix={M.shape}, nnz(M)={M.nnz:,}, nnz(P)={P.nnz:,}")
for k, v in sorted(T.items(), key=lambda kv: -kv[1]):
    print(f"{k:<30} {v:7.2f}s  {'' if k.startswith('[alt]') else f'{100*v/tot:5.1f}%'}")
per_fit = T["encode (python loop)"] + T["cooc (sparse build)"] + T["ppmi"] + T["svds k=100"]
print(f"\none TR fit ≈ {per_fit:.1f}s; full run refits ≈ 30 (null) + 60 (senses) + ~110 (synthetic, incl. PeriodSVD) times")
