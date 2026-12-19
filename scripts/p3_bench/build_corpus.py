"""Build one injected benchmark corpus (docs/LM_COMPARISON.md §3, design notes of 2026-12-14 in §3.6).

Cell: 21대, camp dem (group A, untouched) vs camp con (group B, edited) — the registered camps.
Seed 0 is the development seed; seeds 1–3 are the test seeds.

    python scripts/p3_bench/build_corpus.py --seed 0 [--workers 10]

Shared, seed-independent preparation (cached in data/bench/shared/, rebuilt if missing):
  noun_stats.json   NNG and free-standing counts of every noun in B (masked text, Kiwi)
  space.npz         one PPMI–SVD space (dim 100, window 3) of the untouched cell, for near donors
C4 (rewrite null, 2026-12-15) is drawn with C1 and C2 from one frequency-matched order (cycle C1, C2, C4, C2).
Per seed (data/bench/seed{S}/, gitignored): roles.json (items and their p), report.json (inject_text report
without the per-rewrite list), B_rows.npy (meta rows of B kept, in order), B_ids.npy/B_offsets.npy (global ids;
new tokens appended to the vocab in extra_vocab.txt), edited.jsonl.gz (meta row, text of every edited B speech,
for the LM), and results/bench/checks_seed{S}.json (R1, R2, R3).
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from assembly import plan as P  # noqa: E402
from assembly import tokcache  # noqa: E402
from assembly.text_inject import final_class  # noqa: E402

BENCH = ROOT / "data" / "bench"
SHARED = BENCH / "shared"
RES = ROOT / "results" / "bench"
DAE, A, B = 21, "dem", "con"
P_LEVELS = [0.05, 0.1, 0.2, 0.35, 0.5]
N_POS_NEAR, N_POS_FAR, N_C2, N_C1 = 10, 10, 20, 50           # per p level (C1: total; 100 before C4 took half)
N_C4 = 10                     # C4 rewrite null per p level (2026-12-15)
CYCLE = ("c1", "c2", "c4", "c2")  # C2 keeps the positions it had in the two-way draw; old C1 = new C1 + C4
N_C3_STRATA, N_C3_PER_STRATUM, C3_MIN_SHARE = 5, 20, 0.04
NEAR_RANKS = (11, 50)
DONOR_MARGIN = 1.6            # donor free occurrences ≥ 1.6 · p · n(target): ~20 % of them go with C3 documents and
                              # other items' sentences, and up to 20 % of tries may be rejected (1 / 0.8² ≈ 1.56)
C3_CANDIDATES = 3             # C3 words: frequency-matched draw from the 3 × 20 most stratum-concentrated words
CHUNK = 2000


# ------------------------------------------------------------------ parallel Kiwi helpers
_tok = None


def _init():
    global _tok
    from assembly.tokenizer import Tokenizer
    _tok = Tokenizer(num_workers=1)


def _noun_stats(texts):
    from assembly.text_inject import noun_stats
    return noun_stats([{"text": t} for t in texts], _tok)


def _parse(args):
    from assembly.text_inject import parse_serial
    items, words = args
    return parse_serial(items, words, _tok)


def _segments(texts):
    return [_tok.segments(t) for t in texts]


def chunked(xs, n=CHUNK):
    return [xs[i:i + n] for i in range(0, len(xs), n)]


# ------------------------------------------------------------------ shared preparation
def shared(meta, ids, offsets, itos, rows_a, rows_b, texts_b, pool):
    SHARED.mkdir(parents=True, exist_ok=True)
    f_ns = SHARED / "noun_stats.json"
    if not f_ns.exists():
        t0 = time.time()
        n, free = Counter(), Counter()
        for a, b in pool.imap(_noun_stats, chunked([texts_b[k] for k in rows_b])):
            n.update(a); free.update(b)
        f_ns.write_text(json.dumps({"nng": n, "free": free}, ensure_ascii=False), encoding="utf-8")
        print(f"noun stats of B: {len(n):,} nouns, {time.time() - t0:.0f}s", flush=True)
    ns = json.loads(f_ns.read_text(encoding="utf-8"))

    f_sp = SHARED / "space.npz"
    if not f_sp.exists():
        t0 = time.time()
        from core.embed import PeriodSVD
        arr = tokcache.doc_ids(ids, offsets, np.r_[rows_a, rows_b])
        cnt = np.bincount(arr[arr >= 0], minlength=len(itos))
        keep = np.flatnonzero(cnt >= 20)
        keep = keep[np.argsort(-cnt[keep], kind="stable")]
        lut = np.full(len(itos) + 1, -1, dtype=np.int32)
        lut[keep] = np.arange(len(keep), dtype=np.int32)
        stoi = {itos[j]: i for i, j in enumerate(keep)}
        m = PeriodSVD(100, 3, seed=0).fit({"all": [{"ids": lut[arr]}]}, stoi)
        np.savez_compressed(f_sp, vecs=m.vecs["all"].astype(np.float32), words=np.array([itos[j] for j in keep]))
        print(f"unified space: V={len(keep):,}, {time.time() - t0:.0f}s", flush=True)
    sp = np.load(f_sp)
    return ns, sp["vecs"], list(sp["words"])


# ------------------------------------------------------------------ roles
def matched_order(words, cnt, edges, rng):
    """Words in round-robin order over frequency bins (``edges``: the concepts' B-count quintiles), random within a
    bin. Taking items from the front of this list gives each role about the same share of every bin as the
    concepts have (R3), until the high-frequency bins run out."""
    bins = [[] for _ in range(len(edges) + 1)]
    for w in words:
        bins[int(np.searchsorted(edges, cnt[w]))].append(w)
    bins = [[b[i] for i in rng.permutation(len(b))] for b in bins]
    out, k = [], 0
    while any(bins):
        if bins[k % len(bins)]:
            out.append(bins[k % len(bins)].pop(0))
        k += 1
    return out


def assign_roles(seed, pool_words, donor_pool, cnt_b, nng_b, free_b, strat, strata_share, vecs, vwords, edges):
    """Deterministic role draw. Items (targets, C1, C2, C3) come from the band pool; donors from nouns outside the
    band (they are never scored, they only need enough free-standing occurrences)."""
    rng = np.random.default_rng([seed, 0])
    used = set()
    # C3: 5 strata among those with ≥ 4 % of B's tokens, p levels shuffled over them
    elig = sorted(s for s, sh in strata_share.items() if sh >= C3_MIN_SHARE)
    pick = [elig[i] for i in rng.choice(len(elig), N_C3_STRATA, replace=False)]
    ps = [P_LEVELS[i] for i in rng.permutation(len(P_LEVELS))]
    c3 = []
    for s, p in zip(pick, ps):
        conc = sorted(((strat[w].get(s, 0) / cnt_b[w], w) for w in pool_words if w not in used), reverse=True)
        top = {w: c for c, w in conc[:C3_CANDIDATES * N_C3_PER_STRATUM]}
        for w in matched_order(sorted(top), cnt_b, edges, rng)[:N_C3_PER_STRATUM]:
            c3.append({"word": w, "stratum": s, "p": p, "concentration": round(top[w], 4)})
            used.add(w)
    # positives: near donors first (constrained), then far donors, for every p level
    order = matched_order([w for w in pool_words if w not in used], cnt_b, edges, rng)
    donors = [donor_pool[i] for i in rng.permutation(len(donor_pool))]
    vidx = {w: i for i, w in enumerate(vwords)}
    unit = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
    donor_set = set(donor_pool)

    def ok_donor(t, d, p):
        return (d in donor_set and d not in used and d != t and final_class(d) == final_class(t)
                and free_b.get(d, 0) >= DONOR_MARGIN * p * nng_b.get(t, 0))

    pos = []
    for kind, n in (("near", N_POS_NEAR), ("far", N_POS_FAR)):
        for p in sorted(P_LEVELS, reverse=True):       # hardest (largest p) first
            got = 0
            for t in order:
                if got == n:
                    break
                if t in used:
                    continue
                if kind == "near":
                    if t not in vidx:
                        continue
                    sims = unit @ unit[vidx[t]]
                    nb = [vwords[j] for j in np.argsort(-sims)[NEAR_RANKS[0]:NEAR_RANKS[1] + 1]]
                    d = next((d for d in nb if ok_donor(t, d, p)), None)
                    rank = nb.index(d) + NEAR_RANKS[0] if d else None
                else:
                    cand = [d for d in donors if ok_donor(t, d, p)]
                    d = cand[rng.integers(len(cand))] if cand else None
                    rank = None
                if d is None:
                    continue
                pos.append({"word": t, "donor": d, "p": p, "donor_kind": kind, "near_rank": rank})
                used |= {t, d}
                got += 1
            if got < n:
                raise RuntimeError(f"only {got} {kind} pairs at p={p}")
    # C1, C2 and C4 in the cycle CYCLE from a fresh frequency-matched order of what is left, so none gets only
    # leftovers. 2026-12-15: C4 from the leftovers, and a three-way split of 300, both failed R3 (the pool has
    # too few high-frequency words); the cycle uses the same 200 words as the earlier C1/C2 draw.
    rest = matched_order([w for w in pool_words if w not in used], cnt_b, edges, rng)
    n_c2, n_c4 = len(P_LEVELS) * N_C2, len(P_LEVELS) * N_C4
    want = {"c1": N_C1, "c2": n_c2, "c4": n_c4}
    got = {r: [] for r in want}
    for j, w in enumerate(rest):
        r = CYCLE[j % len(CYCLE)]
        if len(got[r]) < want[r]:
            got[r].append(w)
    c1_words, c2_words, c4_words = got["c1"], got["c2"], got["c4"]
    if any(len(got[r]) < want[r] for r in want):
        raise RuntimeError(f"pool too small: {[(r, len(v)) for r, v in got.items()]}")
    c2 = [{"word": w, "p": P_LEVELS[k // N_C2]} for k, w in enumerate(c2_words)]
    c4 = [{"word": w, "p": P_LEVELS[k // N_C4]} for k, w in enumerate(c4_words)]
    c1 = [{"word": w} for w in c1_words]
    return {"c3_strata": [{"stratum": s, "p": p} for s, p in zip(pick, ps)], "positive": pos, "c2": c2, "c3": c3,
            "c1": c1, "c4": c4, "untouched_rest": len(rest) - N_C1 - n_c2 - n_c4}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    t0 = time.time()
    out = BENCH / f"seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)

    meta, ids, offsets, itos = tokcache.load()
    cell = meta[meta.dae == DAE]
    rows_a = cell.index[cell.camp == A].to_numpy()
    rows_b = cell.index[cell.camp == B].to_numpy()
    print(f"cell: A={len(rows_a):,} B={len(rows_b):,} speeches; loading B texts", flush=True)
    texts_b = tokcache.texts(meta.loc[rows_b])
    pool = Pool(a.workers, initializer=_init)
    ns, vecs, vwords = shared(meta, ids, offsets, itos, rows_a, rows_b, texts_b, pool)
    nng_b, free_b = Counter(ns["nng"]), Counter(ns["free"])

    # counts per camp, band from the registered concepts (R3: 5–95th percentile of their per-camp counts)
    arr_a, arr_b = tokcache.doc_ids(ids, offsets, rows_a), tokcache.doc_ids(ids, offsets, rows_b)
    cnt_a = np.bincount(arr_a[arr_a >= 0], minlength=len(itos))
    cnt_b = np.bincount(arr_b[arr_b >= 0], minlength=len(itos))
    stoi = {w: i for i, w in enumerate(itos)}
    gate = json.loads((ROOT / "results" / "concept_gate.json").read_text(encoding="utf-8"))
    conc_words = gate["selected"]
    band = {}
    for g, c in (("A", cnt_a), ("B", cnt_b)):
        v = np.array([c[stoi[w]] for w in conc_words])
        band[g] = (int(v.min()), int(v.max()))           # concepts' min–max per camp (2026-12-14, was 5–95th pct.)
    edges = np.quantile([cnt_b[stoi[w]] for w in conc_words], [0.2, 0.4, 0.6, 0.8])

    userdict = {ln.strip() for ln in (ROOT / "data/tokenizer_userdict.txt").read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.startswith("#")}
    cands = P.STATUS + P.IDENTITY + P.IDENTITY_SECURITY + P.CONTROL_NAMED
    banned = (userdict | {P.name(c) for c in cands} | set(P.EXCLUDED) | set(gate["random_controls"])
              | {t for c in cands if isinstance(c, tuple) for t in c})
    pool_words = [w for w in itos
                  if len(w) >= 2 and not w.startswith("〈") and w not in banned and final_class(w) is not None
                  and band["A"][0] <= cnt_a[stoi[w]] <= band["A"][1] and band["B"][0] <= cnt_b[stoi[w]] <= band["B"][1]
                  and nng_b[w] >= 0.9 * cnt_b[stoi[w]] and free_b[w] >= P.MIN_FREE_SHARE * nng_b[w]]
    pool_set = set(pool_words)
    donor_pool = [w for w in itos
                  if w not in pool_set and len(w) >= 2 and not w.startswith("〈") and w not in banned
                  and final_class(w) is not None and nng_b[w] >= 20 and nng_b[w] >= 0.9 * cnt_b[stoi[w]]
                  and free_b[w] >= P.MIN_FREE_SHARE * nng_b[w]]
    print(f"band A {band['A']}, B {band['B']}; pool {len(pool_words)} nouns", flush=True)

    # per-word stratum counts in B, for C3
    strata_b = meta.loc[rows_b, "stratum"].to_numpy()
    lens = np.diff(offsets)[rows_b]
    tok_stratum = np.repeat(strata_b, lens)
    pool_ids = np.array([stoi[w] for w in pool_words])
    in_pool = np.isin(arr_b, pool_ids)
    strat = {w: Counter() for w in pool_words}
    for wid, s in zip(arr_b[in_pool], tok_stratum[in_pool]):
        strat[itos[wid]][s] += 1
    ntok_b = meta.loc[rows_b].groupby("stratum").ntok.sum()
    strata_share = (ntok_b / ntok_b.sum()).to_dict()
    roles = assign_roles(a.seed, pool_words, donor_pool, {w: cnt_b[stoi[w]] for w in pool_words}, nng_b, free_b, strat,
                         strata_share, vecs, vwords, edges)
    roles.update({"seed": a.seed, "cell": {"dae": DAE, "A": A, "B": B}, "band": band, "pool_size": len(pool_words),
                  "donor_pool_size": len(donor_pool), "freq_bin_edges_B": [float(x) for x in edges],
                  "p_levels": P_LEVELS})
    (out / "roles.json").write_text(json.dumps(roles, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"roles: {len(roles['positive'])} positives, {len(roles['c1'])} C1, {len(roles['c2'])} C2, "
          f"{len(roles['c4'])} C4, {len(roles['c3'])} C3 ({[s['stratum'] for s in roles['c3_strata']]}); {time.time() - t0:.0f}s", flush=True)

    # ---- inject
    from assembly.text_inject import check_r2, collateral, inject_text
    from assembly.tokenizer import Tokenizer
    tok = Tokenizer(num_workers=1)
    docs = [{"text": texts_b[k], "stratum": s, "row": int(k)} for k, s in zip(rows_b, strata_b)]
    pmap = {x["word"]: x["p"] for x in roles["positive"] + roles["c2"] + roles["c4"]}

    def parse(items, words):
        res = {}
        for part in pool.imap(_parse, [(c, words) for c in chunked(items)]):
            res.update(part)
        return res
    new_docs, rep = inject_text(docs, tok, pairs=[(x["word"], x["donor"]) for x in roles["positive"]],
                                thin=[x["word"] for x in roles["c2"]], p=pmap, rng=np.random.default_rng([a.seed, 1]),
                                strata={s["stratum"]: s["p"] for s in roles["c3_strata"]}, parse=parse,
                                resample=[x["word"] for x in roles["c4"]], resample_rng=np.random.default_rng([a.seed, 5]))
    print(f"injected: {rep['removed_docs']:,} docs removed, {rep['deleted_sentences']:,} sentences deleted, "
          f"{rep['rewritten_tokens']:,} rewrites, {rep['inserted_sentences']:,} C4 copies; {time.time() - t0:.0f}s", flush=True)
    r2 = check_r2(new_docs, rep, tok)

    # ---- re-tokenise edited docs; unedited docs keep their cached ids
    edited = [j for j, d in enumerate(new_docs) if d.get("edited")]
    segs = []
    for part in pool.imap(_segments, chunked([new_docs[j]["text"] for j in edited])):
        segs.extend(part)
    pool.close()
    extra = {}
    seg_of = dict(zip(edited, segs))
    parts, offs = [], [0]
    for j, d in enumerate(new_docs):
        if j in seg_of:
            x = []
            for s in seg_of[j]:
                for t in s:
                    if t not in stoi:
                        extra.setdefault(t, len(itos) + len(extra))
                    x.append(stoi.get(t, extra.get(t)))
                x.extend((-1,) * 3)
            v = np.asarray(x, dtype=np.int32)
        else:
            k = d["row"]
            v = ids[offsets[k]:offsets[k + 1]]
        parts.append(v)
        offs.append(offs[-1] + len(v))
    new_b = np.concatenate(parts)
    np.save(out / "B_rows.npy", np.array([d["row"] for d in new_docs], dtype=np.int64))
    np.save(out / "B_ids.npy", new_b)
    np.save(out / "B_offsets.npy", np.asarray(offs, dtype=np.int64))
    (out / "extra_vocab.txt").write_text("".join(t + "\n" for t in extra), encoding="utf-8")
    with gzip.open(out / "edited.jsonl.gz", "wt", encoding="utf-8") as f:
        for j in edited:
            f.write(json.dumps({"row": new_docs[j]["row"], "text": new_docs[j]["text"]}, ensure_ascii=False) + "\n")
    rep_small = {k: v for k, v in rep.items() if k not in ("rewrites", "removed_idx", "n_before_all")}
    (out / "report.json").write_text(json.dumps(rep_small, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- checks: R1 (collateral loss of untouched words), R2, R3 (frequency band vs concepts)
    removed_rows = set(docs[i]["row"] for i in rep["removed_idx"])
    kept_rows = np.array([k for k in rows_b if int(k) not in removed_rows])
    before = tokcache.doc_ids(ids, offsets, kept_rows)
    cb = np.bincount(before[before >= 0], minlength=len(itos))
    ca = np.bincount(new_b[new_b >= 0], minlength=len(itos) + len(extra))[:len(itos)]
    item_words = ({x["word"] for k in ("positive", "c2", "c3", "c4") for x in roles[k]}
                  | {x["donor"] for x in roles["positive"]})
    nz = np.flatnonzero(cb)
    r1 = collateral({itos[i]: int(cb[i]) for i in nz}, {itos[i]: int(ca[i]) for i in nz}, item_words)
    from scipy.stats import ks_2samp
    r3 = {}
    for name, roles_in in (("all", ("positive", "c1", "c2", "c3", "c4")), ("positive", ("positive",)), ("c1", ("c1",)),
                           ("c2", ("c2",)), ("c3", ("c3",)), ("c4", ("c4",))):
        words = [x["word"] for k in roles_in for x in roles[k]]
        r3[name] = {}
        for g, c in (("A", cnt_a), ("B", cnt_b)):
            iv = [int(c[stoi[w]]) for w in words]
            cv = [int(c[stoi[w]]) for w in conc_words]
            ks = ks_2samp(iv, cv)
            r3[name][g] = {"n": len(iv), "items_median": float(np.median(iv)), "concepts_median": float(np.median(cv)),
                           "ks_stat": round(float(ks.statistic), 3), "ks_p": round(float(ks.pvalue), 4)}
    skipped = [x for x in rep["items"] if x["kind"] == "positive" and x["skipped"]]
    checks = {"seed": a.seed, "R1": r1, "R2": {k: v for k, v in r2.items() if k != "failures"},
              "R2_failures": r2["failures"][:10], "R3": r3, "skipped_pairs": [(x["word"], x["donor"]) for x in skipped],
              "skipped_c4": [x["word"] for x in rep["items"] if x["kind"] == "resample" and x["skipped"]],
              "c4_inserted": rep["inserted_sentences"],
              "edited_docs": len(edited), "new_tokens": len(extra), "seconds": round(time.time() - t0)}
    (RES / f"checks_seed{a.seed}.json").write_text(json.dumps(checks, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: checks[k] for k in ("R2", "R3", "edited_docs", "new_tokens", "seconds")}, ensure_ascii=False))
    print("R1:", {k: r1[k] for k in ("q", "median_loss", "flagged_share", "pass")}, "skipped:", len(skipped))


if __name__ == "__main__":
    main()
