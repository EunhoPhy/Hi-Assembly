"""L1 on the real corpus, step 2: occurrence sample and L1 vectors of the 23 analysis concepts and 34 controls
(docs/ANALYSIS_PLAN.md §6.1).

Runs in the `lm` environment, in an external terminal (Kiwi on many speeches + GPU, about 1 h):

    python scripts/p4_real/embed_real.py [--workers 8]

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


def sample(meta, ids, offsets, itos, wlist):
    stoi = {w: i for i, w in enumerate(itos)}
    camp = meta.camp.to_numpy()
    month = meta.date.str[:7].to_numpy()
    parts, counts = [], {}
    for wi, w in enumerate(wlist):
        doc, k = occurrence_index(ids, offsets, stoi[w])
        pos = np.flatnonzero(ids == stoi[w])
        ok = np.isin(camp[doc], ["con", "dem"])
        doc, k, pos = doc[ok], k[ok], pos[ok]
        key = pd.Series(camp[doc]).str.cat(pd.Series(month[doc]), sep="|").to_numpy()
        rng = np.random.default_rng([P.P2_SEED, wi])
        pick = []
        for kk in np.unique(key):
            j = np.flatnonzero(key == kk)
            pick.append(j if len(j) <= P.OCC_CAP_PER_MONTH else rng.choice(j, P.OCC_CAP_PER_MONTH, replace=False))
        j = np.sort(np.concatenate(pick))
        counts[w] = {"con_dem": int(len(doc)), "sampled": int(len(j))}
        parts.append(pd.DataFrame({"word": w, "row": doc[j], "k": k[j], "pos": pos[j]}))
    return pd.concat(parts, ignore_index=True), counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default=str(OUT / "dapt"))
    a = ap.parse_args()
    t0 = time.time()
    concepts, controls = words()
    wlist = concepts + controls
    meta, ids, offsets, itos = tokcache.load()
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

    m = meta.loc[occ.row.to_numpy(), ["date", "camp", "naas_cd", "stratum", "dae"]].reset_index(drop=True)
    occ = pd.concat([occ.drop(columns="span"), m], axis=1)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "emb_last.npy", emb)
    occ.to_csv(OUT / "occ.csv.gz", index=False)
    res = {"plan": "docs/ANALYSIS_PLAN.md §6.1", "model": a.model, "cap_per_camp_month": P.OCC_CAP_PER_MONTH,
           "seed": P.P2_SEED, "occurrences": int(len(occ)), "spans_not_found": missing, "words": counts,
           "seconds": round(time.time() - t0)}
    (ROOT / "results" / "real").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "real" / "embed_real.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                                               encoding="utf-8")
    print(f"→ {OUT / 'emb_last.npy'}, {OUT / 'occ.csv.gz'}; {res['seconds']}s")


if __name__ == "__main__":
    main()
