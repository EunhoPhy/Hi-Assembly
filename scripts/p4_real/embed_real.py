"""L1 on the real corpus, step 2: occurrence sample and L1 vectors of the 23 analysis concepts and 34 controls
(docs/ANALYSIS_PLAN.md §6.1).

Runs in the `lm` environment, in an external terminal (Kiwi on many speeches + GPU, about 1 h):

    python scripts/p4_real/embed_real.py [--workers 8]            # main sample → data/lm/real/
    python scripts/p4_real/embed_real.py --set wide                # S1: wide camps (con vs pro) → data/lm/real/wide/
    python scripts/p4_real/embed_real.py --set all                 # §8.3: every occurrence of the 57 words → data/lm/real/all/
    python scripts/p4_real/embed_real.py --set p3                  # P3: every occurrence of the identity words
                                                                   #     around E2 and E3 → data/lm/real/p3/

--set wide: the same sampling with camp_wide (con / pro; pro is written as 'dem'), plan §2 S1.
--set p3: no cap, the identity-class analysis concepts, dates in [E − 8 weeks − 12 months, E + 12 weeks) for E2, E3
(plan §6.3); camps con / dem.

Sample: per word, member-role speeches of con and dem over the whole period; per (camp × calendar month) at most
150 occurrences, seeded. Each occurrence is located by its Kiwi character span in the masked speech and embedded
with the real-corpus DAPT model (data/lm/real/dapt): last layer, mean over the subwords, window ≤ 128 subwords.

→ data/lm/real/occ.csv.gz (one row per embedded occurrence: word, row, k, pos, date, camp, naas_cd, stratum)
  data/lm/real/emb_last.npy (fp16, aligned with occ rows); results/real/embed_real.json (counts, timing)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from assembly import plan as P  # noqa: E402
from assembly import tokcache  # noqa: E402
from assembly.lm_embed import embed_occurrences, occurrence_index  # noqa: E402

OUT = ROOT / "data" / "lm" / "real"
_tok = None


def _init():
    global _tok
    from assembly.tokenizer import Tokenizer
    _tok = Tokenizer(num_workers=1)


def _locate(job):
    from assembly.lm_embed import kiwi_occurrences
    out = []
    for row, text, want in job:
        for form, ks in want.items():
            spans = kiwi_occurrences(text, _tok, form)
            out.extend((row, form, k, spans[k] if k < len(spans) else None) for k in ks)
    return out


def words():
    g = json.loads((ROOT / "results" / "concept_gate.json").read_text(encoding="utf-8"))
    return g["selected"], g["named_controls_pass"] + g["random_controls"]


def sample(meta, ids, offsets, itos, wlist, camp_col="camp", camps=("con", "dem"), cap=P.OCC_CAP_PER_MONTH,
           ranges=None):
    """Per word: occurrences in speeches whose ``camp_col`` is in ``camps`` (and whose date is in one of ``ranges``,
    half-open, if given); at most ``cap`` per (camp × calendar month), seeded (no cap if None)."""
    stoi = {w: i for i, w in enumerate(itos)}
    camp = meta[camp_col].to_numpy()
    month = meta.date.str[:7].to_numpy()
    date = meta.date.to_numpy()
    parts, counts = [], {}
    for wi, w in enumerate(wlist):
        doc, k = occurrence_index(ids, offsets, stoi[w])
        pos = np.flatnonzero(ids == stoi[w])
        ok = np.isin(camp[doc], list(camps))
        if ranges is not None:
            ok &= np.logical_or.reduce([(date[doc] >= lo) & (date[doc] < hi) for lo, hi in ranges])
        doc, k, pos = doc[ok], k[ok], pos[ok]
        if cap is None:
            j = np.arange(len(doc))
        else:
            key = pd.Series(camp[doc]).str.cat(pd.Series(month[doc]), sep="|").to_numpy()
            rng = np.random.default_rng([P.P2_SEED, wi])
            pick = []
            for kk in np.unique(key):
                jj = np.flatnonzero(key == kk)
                pick.append(jj if len(jj) <= cap else rng.choice(jj, cap, replace=False))
            j = np.sort(np.concatenate(pick))
        counts[w] = {"in_camps": int(len(doc)), "sampled": int(len(j))}
        parts.append(pd.DataFrame({"word": w, "row": doc[j], "k": k[j], "pos": pos[j]}))
    return pd.concat(parts, ignore_index=True), counts


def p3_words():
    g = json.loads((ROOT / "results" / "concept_gate.json").read_text(encoding="utf-8"))
    return list(g["selected_by_class"]["identity"])


def p3_ranges():
    out = []
    for e in ("E2", "E3"):
        lo, _, hi = P.event_windows(P.EVENTS[e])
        out.append((lo, hi))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default=str(OUT / "dapt"))
    ap.add_argument("--set", choices=["main", "wide", "p3", "all"], default="main")
    a = ap.parse_args()
    t0 = time.time()
    meta, ids, offsets, itos = tokcache.load()
    out_dir, camp_col = OUT, "camp"
    if a.set == "p3":
        wlist, out_dir = p3_words(), OUT / "p3"
        occ, counts = sample(meta, ids, offsets, itos, wlist, cap=None, ranges=p3_ranges())
    else:
        concepts, controls = words()
        wlist = concepts + controls
        if a.set == "wide":
            out_dir, camp_col = OUT / "wide", "camp_wide"
            occ, counts = sample(meta, ids, offsets, itos, wlist, camp_col="camp_wide", camps=("con", "pro"))
        elif a.set == "all":
            out_dir = OUT / "all"
            occ, counts = sample(meta, ids, offsets, itos, wlist, cap=None)
        else:
            occ, counts = sample(meta, ids, offsets, itos, wlist)
    del ids
    print(f"sampled {len(occ):,} occurrences of {len(wlist)} words in {occ.row.nunique():,} speeches; "
          f"{time.time() - t0:.0f}s", flush=True)

    rows = np.unique(occ.row.to_numpy())
    texts = tokcache.texts(meta.loc[rows])
    want = defaultdict(lambda: defaultdict(list))
    for w, r, k in zip(occ.word, occ.row, occ.k):
        want[int(r)][w].append(int(k))
    jobs = [(r, texts[r], dict(f)) for r, f in want.items()]
    jobs = [jobs[i:i + 500] for i in range(0, len(jobs), 500)]
    span = {}
    with Pool(a.workers, initializer=_init) as pool:
        for i, part in enumerate(pool.imap(_locate, jobs)):
            for r, form, k, sp in part:
                span[(r, form, k)] = sp
            if i % 100 == 0:
                print(f"  located {i + 1}/{len(jobs)} chunks; {time.time() - t0:.0f}s", flush=True)
    occ["span"] = [span.get((int(r), w, int(k))) for w, r, k in zip(occ.word, occ.row, occ.k)]
    missing = int(occ.span.isna().sum())
    occ = occ[occ.span.notna()].reset_index(drop=True)
    print(f"located spans; {missing} not found; {time.time() - t0:.0f}s", flush=True)

    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    hf_tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForMaskedLM.from_pretrained(a.model).to("cuda")
    emb = embed_occurrences(model, hf_tok, [(texts[int(r)], sp) for r, sp in zip(occ.row, occ.span)],
                            max_len=128, batch=128, device="cuda", layers=("last",))["last"]
    del model
    torch.cuda.empty_cache()
    print(f"embedded {len(emb):,}; {time.time() - t0:.0f}s", flush=True)

    m = meta.loc[occ.row.to_numpy(), ["date", camp_col, "naas_cd", "stratum", "dae", "conf", "seq"]].reset_index(drop=True)
    m = m.rename(columns={camp_col: "camp"})
    m["camp"] = m.camp.replace({"pro": "dem"})                  # S1: the wide progressive camp takes the dem slot
    occ = pd.concat([occ.drop(columns="span"), m], axis=1)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "emb_last.npy", emb)
    occ.to_csv(out_dir / "occ.csv.gz", index=False)
    res = {"plan": "docs/ANALYSIS_PLAN.md §6.1", "set": a.set, "model": a.model,
           "cap_per_camp_month": None if a.set in ("p3", "all") else P.OCC_CAP_PER_MONTH,
           "seed": P.P2_SEED, "occurrences": int(len(occ)), "spans_not_found": missing, "words": counts,
           "seconds": round(time.time() - t0)}
    (ROOT / "results" / "real").mkdir(parents=True, exist_ok=True)
    suffix = "" if a.set == "main" else f"_{a.set}"
    (ROOT / "results" / "real" / f"embed_real{suffix}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                                               encoding="utf-8")
    print(f"→ {out_dir / 'emb_last.npy'}, {out_dir / 'occ.csv.gz'}; {res['seconds']}s")


if __name__ == "__main__":
    main()
