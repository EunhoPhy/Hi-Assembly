"""Smoke check of the text injector on real minutes (R1 and R2 of docs/LM_COMPARISON.md §3.3).

Not the benchmark: no camp split and no pair rule beyond the final-consonant class. Takes the first N member-role
speeches of the crawl, masks party names, picks common nouns (Kiwi NNG) in a frequency band, pairs them
within each final-consonant class (words with ≥ 50 % free-standing occurrences; donor free count ≥ 2·p·target count), injects positives + C2 + C3 at rate p, then
  R1  share of content tokens touched (reported) and, as decided 2026-12-10 (option 가), collateral loss of
      untouched words vs random thinning (text_inject.collateral)                    — criterion in its docstring
  R2  rewritten targets re-tokenised as one NNG at the logged offset, particle rule  — criterion ≥ 98 %, 0 mismatches

    python scripts/p2_prep/inject_smoke.py [N=20000] [p=0.2]     # → results/text_inject_smoke.json
"""
from __future__ import annotations

import gzip
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from assembly.committees import committee_info  # noqa: E402
from assembly.masking import mask  # noqa: E402
from assembly.parties import is_member_speech  # noqa: E402
from assembly.text_inject import check_r2, collateral, final_class, inject_text, noun_stats  # noqa: E402
from assembly.tokenizer import Tokenizer  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
P = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
BAND = (40, 400)
MIN_FREE = 0.5          # share of free-standing occurrences a pool word needs (text_inject.noun_stats)
N_POS, N_THIN, N_TOPIC = 30, 15, 5
OUT = ROOT / "results/text_inject_smoke.json"


def main():
    t0 = time.time()
    docs = []
    with gzip.open(ROOT / "data/speeches.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            s = json.loads(line)
            if not is_member_speech(s) or not s.get("comm") or s.get("kind") == "국회본회의":
                continue
            try:
                stratum = committee_info(s["comm"], s["date"])["stratum"]
            except ValueError:
                continue
            docs.append({"text": mask(s["text"], s["date"]), "stratum": stratum})
            if len(docs) >= N:
                break
    tok = Tokenizer()
    ntok = sum(len(tok.spans(d["text"])) for d in docs)
    cnt, free = noun_stats(docs, tok)
    by_cls = defaultdict(list)
    for w, c in sorted(cnt.items()):
        if BAND[0] <= c <= BAND[1] and final_class(w) and free[w] >= MIN_FREE * c:
            by_cls[final_class(w)].append(w)
    rng = np.random.default_rng(0)
    pool = [w for cls in sorted(by_cls) for w in by_cls[cls]]
    rng.shuffle(pool)
    thin, topic = pool[:N_THIN], pool[N_THIN:N_THIN + N_TOPIC]
    rest = defaultdict(list)
    for w in pool[N_THIN + N_TOPIC:]:
        rest[final_class(w)].append(w)
    pairs = []                         # donor = a later word of the same class with enough free occurrences
    for cls, ws in sorted(rest.items()):
        k = round(N_POS * len(ws) / sum(map(len, rest.values())))
        used = set()
        for t in ws:
            if len(pairs) >= N_POS or sum(final_class(x) == cls for x, _ in pairs) >= k or t in used:
                continue
            d = next((d for d in ws if d not in used and d != t and free[d] >= 2 * P * cnt[t]), None)
            if d:
                pairs.append((t, d)); used |= {t, d}
    print(f"{len(docs)} speeches, {ntok} content tokens, band words {len(pool)}; pairs {len(pairs)} "
          f"({Counter(final_class(t) for t, _ in pairs)}), parse {time.time() - t0:.0f}s", flush=True)

    out, rep = inject_text(docs, tok, pairs=pairs, thin=thin, topic=topic, p=P, rng=np.random.default_rng(1))
    r2 = check_r2(out, rep, tok)
    touched = rep["deleted_tokens"] + rep["rewritten_tokens"]
    gone = set(rep["removed_idx"])
    nb, _ = noun_stats([d for i, d in enumerate(docs) if i not in gone], tok)
    na, _ = noun_stats(out, tok)
    coll = collateral(nb, na, {w for pr in pairs for w in pr} | set(thin) | set(topic))
    res = {"n_speeches": len(docs), "content_tokens": ntok, "p": P, "band": BAND,
           "pairs": pairs, "thin": thin, "topic": topic,
           "R1_touched_share": touched / ntok, "R1_deleted_tokens": rep["deleted_tokens"],
           "R1_rewritten_tokens": rep["rewritten_tokens"], "removed_docs_C3": rep["removed_docs"],
           "skipped_pairs": [i for i in rep["items"] if i.get("skipped")],
           "R1_collateral": coll, "R2": r2, "items": rep["items"], "seconds": round(time.time() - t0)}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"R1 touched {touched}/{ntok} = {touched / ntok:.3%} (C3 removed {rep['removed_docs']} docs on top)")
    print(f"R1 (가) untouched words {coll['n_words']}: pooled loss q {coll['q']:.2%}, median {coll['median_loss']:.2%}, "
          f"p90 {coll['p90_loss']:.2%}; flagged {coll['flagged']} ({coll['flagged_share']:.1%}); JSD {coll['jsd_bits']:.2e} bits; "
          f"pass {coll['pass']}")
    print("  flagged top:", coll["flagged_top"][:10])
    print(f"R2 recovered {r2['recovered']}/{r2['n']} = {r2['recovery_rate']:.2%}; particles checked "
          f"{r2['particle_checked']}, mismatches {r2['particle_mismatch']}")
    for fl in r2["failures"][:15]:
        print("  FAIL", fl)
    print("→", OUT.relative_to(ROOT), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
