"""L1 step 2: occurrence embeddings and change scores on one benchmark corpus → results/bench/lm_score_{model}_seed{S}.json.

Runs in the `lm` environment.

    python scripts/p3_bench/lm_score.py --seed 0 --model dapt     # L1: the DAPT model of that seed
    python scripts/p3_bench/lm_score.py --seed 0 --model base     # L1-base: klue/roberta-base as is

For every benchmark item (same items as run_count.py), up to 500 occurrences per camp are drawn (seeded) from the
token-cache id arrays, located by Kiwi character spans in the masked text, and embedded (window ≤ 128 subwords).
Variants, chosen on the dev seed only (docs/LM_COMPARISON.md §5): layer ∈ {last, last4} × score ∈ {prt, apd}.
Also split-half reliability per variant (Pearson r across items of the score on two random halves; target ≥ 0.9).
Embeddings are cached in data/lm/seed{S}/emb_{model}.npz (fp16).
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from assembly.bench import load_corpus  # noqa: E402
from assembly.lm_embed import apd, embed_occurrences, occurrence_index, prt, split_half  # noqa: E402
from run_count import tables  # noqa: E402

MAX_OCC = 500
LAYERS, SCORES = ("last", "last4"), {"prt": prt, "apd": apd}
LABEL = {"dapt": "L1 회의록 도메인 적응 인코더", "base": "L1-base 도메인 적응 없음"}

_tok = None


def _init():
    global _tok
    from assembly.tokenizer import Tokenizer
    _tok = Tokenizer(num_workers=1)


def _locate(job):
    """job: list of (key, text, {form: [k, ...]}) → list of (key, form, k, span or None)."""
    from assembly.lm_embed import kiwi_occurrences
    out = []
    for key, text, want in job:
        for form, ks in want.items():
            spans = kiwi_occurrences(text, _tok, form)
            out.extend((key, form, k, spans[k] if k < len(spans) else None) for k in ks)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--model", choices=["dapt", "base"], required=True)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    t0 = time.time()
    c = load_corpus(a.seed)
    stoi = {w: i for i, w in enumerate(c.itos)}
    skipped = {x["word"] for x in c.report["items"] if x["kind"] == "positive" and x["skipped"]}
    skip_c4 = {x["word"] for x in c.report["items"] if x["kind"] == "resample" and x["skipped"]}
    items = ([{"role": "positive", **x} for x in c.roles["positive"] if x["word"] not in skipped]
             + [{"role": "c1", **x} for x in c.roles["c1"]] + [{"role": "c2", **x} for x in c.roles["c2"]]
             + [{"role": "c3", **x} for x in c.roles["c3"]]
             + [{"role": "c4", **x} for x in c.roles.get("c4", []) if x["word"] not in skip_c4])

    # ---- sample occurrences per camp
    rng = np.random.default_rng([a.seed, 3])
    camps = {"A": (c.ids_a, c.off_a, c.rows_a), "B": (c.ids_b, c.off_b, c.rows_b)}
    samples = {}                                        # (word, camp) -> list of (row, k)
    for it in items:
        w = it["word"]
        for camp, (ids, off, rows) in camps.items():
            doc, k = occurrence_index(ids, off, stoi[w])
            pick = np.sort(rng.choice(len(doc), min(MAX_OCC, len(doc)), replace=False)) if len(doc) else []
            samples[(w, camp)] = [(int(rows[doc[j]]), int(k[j])) for j in pick]
    print(f"sampled {sum(map(len, samples.values())):,} occurrences for {len(items)} items; {time.time() - t0:.0f}s", flush=True)

    # ---- texts and Kiwi spans
    texts = {}
    for camp in camps:
        rows = {r for (w, cp), v in samples.items() if cp == camp for r, _ in v}
        texts[camp] = c.texts(rows, camp)
    want = defaultdict(lambda: defaultdict(list))       # (camp, row) -> form -> [k]
    for (w, camp), v in samples.items():
        for r, k in v:
            want[(camp, r)][w].append(k)
    jobs = [(key, texts[key[0]][key[1]], dict(f)) for key, f in want.items()]
    jobs = [jobs[i:i + 500] for i in range(0, len(jobs), 500)]
    span = {}
    with Pool(a.workers, initializer=_init) as pool:
        for part in pool.imap(_locate, jobs):
            for key, form, k, sp in part:
                span[(key, form, k)] = sp
    missing = sum(v is None for v in span.values())
    print(f"located spans in {len(want):,} speeches, {missing} not found; {time.time() - t0:.0f}s", flush=True)

    # ---- embed
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    path = ROOT / "data" / "lm" / f"seed{a.seed}" / "dapt" if a.model == "dapt" else "klue/roberta-base"
    hf_tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForMaskedLM.from_pretrained(path).to("cuda")
    occs, owner = [], []
    for it in items:
        for camp in camps:
            for r, k in samples[(it["word"], camp)]:
                sp = span[((camp, r), it["word"], k)]
                if sp is not None:
                    occs.append((texts[camp][r], sp))
                    owner.append((it["word"], camp))
    emb = embed_occurrences(model, hf_tok, occs, max_len=128, batch=128, device="cuda", layers=LAYERS)
    del model
    torch.cuda.empty_cache()
    print(f"embedded {len(occs):,} occurrences; {time.time() - t0:.0f}s", flush=True)
    out_dir = ROOT / "data" / "lm" / f"seed{a.seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"emb_{a.model}.npz", **emb,
                        word=np.array([o[0] for o in owner]), camp=np.array([o[1] for o in owner]))

    # ---- scores
    by = defaultdict(list)
    for j, (w, cp) in enumerate(owner):
        by[(w, cp)].append(j)
    res = {"seed": a.seed, "dev": a.seed == 0, "model": a.model, "n_items": {r: sum(it["role"] == r for it in items)
                                                                       for r in ("positive", "c1", "c2", "c3", "c4")},
           "skipped_pairs": sorted(skipped), "occurrences": len(occs), "spans_not_found": missing,
           "occ_per_camp_median": {cp: float(np.median([len(by[(it['word'], cp)]) for it in items])) for cp in camps},
           "methods": {}, "split_half_r": {}, "items": items}
    hrng = np.random.default_rng([a.seed, 6])
    prefix = "l1" if a.model == "dapt" else "l1base"
    for layer in LAYERS:
        X = emb[layer].astype(np.float32)
        for sname, f in SCORES.items():
            s, h1, h2 = [], [], []
            for it in items:
                xa, xb = X[by[(it["word"], "A")]], X[by[(it["word"], "B")]]
                s.append(f(xa, xb))
                u, v = split_half(xa, xb, f, hrng)
                h1.append(u); h2.append(v)
            m = f"{prefix}_{layer}_{sname}"
            res["methods"][m] = {"label": f"{LABEL[a.model]} ({layer}, {sname.upper()})",
                                 "auc": tables(items, s), "scores": [round(float(x), 6) for x in s]}
            res["split_half_r"][m] = round(float(np.corrcoef(h1, h2)[0, 1]), 4)
            t = res["methods"][m]["auc"]
            print(f"  {m:<20} all c1 {t['all']['c1']:.3f} c2 {t['all']['c2']:.3f} c3 {t['all']['c3']:.3f} | main c1 "
                  f"{t['main']['c1']:.3f} c2 {t['main']['c2']:.3f} c3 {t['main']['c3']:.3f} c4 {t['main']['c4']:.3f} | C4 vs C1 "
                  f"{t['c4_vs_c1']['all']:.3f} | split-half r {res['split_half_r'][m]:.3f}",
                  flush=True)
    res["seconds"] = round(time.time() - t0)
    f = ROOT / "results" / "bench" / f"lm_score_{a.model}_seed{a.seed}.json"
    f.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {f.relative_to(ROOT)}, {res['seconds']}s")


if __name__ == "__main__":
    main()
