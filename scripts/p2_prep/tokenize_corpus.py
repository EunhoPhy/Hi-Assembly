"""Tokenise the analysis corpus once: member-role speeches with a party on the speech date → token cache.

Pipeline per speech: speaker → member → party on date (src/assembly/parties.py) → mask party names
(src/assembly/masking.py) → Kiwi content tokens per sentence (src/assembly/tokenizer.py, ``segments``).
All camps are kept (the main analysis uses camp con/dem, the sensitivity analyses the others).

Output, data/tokens/ (gitignored, rebuilt by this script):
  speeches.jsonl.gz   one line per kept speech, in input order: meta + "seg" (list of sentences, each a list
                      of tokens). Readable; the input of build_ids().
  meta.csv.gz         one row per speech: i, conf, seq, dae, date, kind, comm, stratum, pos, naas_cd, party,
                      camp, camp_wide, chars, ntok
  vocab.tsv           token, count — all tokens, by count (ties by first occurrence), id = line number − 1
  ids.npy, offsets.npy   int32 ids of all speeches concatenated, PAD (=3) × −1 after every sentence, as
                      src/core/embed.tokenize_to_ids produces; speech i is ids[offsets[i]:offsets[i+1]]
  summary.json        counts, timing, versions

    python scripts/p2_prep/tokenize_corpus.py [--workers 12] [--limit N]

Deterministic: workers get fixed chunks and results are written in input order; the tokenizer is pinned.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from assembly.committees import committee_info  # noqa: E402
from assembly.parties import PartyResolver, SpeakerJoin, is_member_speech  # noqa: E402

OUT = ROOT / "data" / "tokens"
SRC = ROOT / "data" / "speeches.jsonl.gz"
CHUNK = 2000
PAD = 3
META = ["i", "conf", "seq", "dae", "date", "kind", "comm", "stratum", "pos", "naas_cd", "party",
        "camp", "camp_wide", "chars", "ntok"]

_tok = None


def _init():
    global _tok
    from assembly.tokenizer import Tokenizer
    _tok = Tokenizer(num_workers=1)


def _work(chunk):
    from assembly.masking import mask
    out = []
    for meta, text in chunk:
        seg = _tok.segments(mask(text, meta["date"]))
        out.append({**meta, "chars": len(text), "ntok": sum(map(len, seg)), "seg": seg})
    return out


def records():
    with gzip.open(SRC, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def kept(limit):
    """(meta, text) for every member-role speech whose speaker has a party on the date."""
    res = PartyResolver()
    join = SpeakerJoin(res)
    join.learn(r for r in records() if is_member_speech(r))
    cache, n = {}, 0
    for r in records():
        if not is_member_speech(r):
            continue
        code, _ = join.member(r)
        if code is None:
            continue
        key = (code, r["dae"], r["date"])
        if key not in cache:
            cache[key] = res.party_on(code, r["dae"], r["date"])
        party = cache[key]
        if party is None:
            continue
        try:
            stratum = committee_info(r["comm"], r["date"])["stratum"] if r.get("comm") and r["comm"] != "본회의" else "본회의"
        except ValueError:
            stratum = "?"
        meta = {"i": n, "conf": r["conf"], "seq": r["seq"], "dae": r["dae"], "date": r["date"], "kind": r["kind"],
                "comm": r["comm"], "stratum": stratum, "pos": r["pos"], "naas_cd": code, "party": party,
                "camp": res.lineage.camp(party), "camp_wide": res.lineage.camp(party, wide=True)}
        yield meta, r["text"]
        n += 1
        if limit and n >= limit:
            return


def chunks(it, size):
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) == size:
            yield buf
            buf = []
    if buf:
        yield buf


def tokenize(workers, limit):
    OUT.mkdir(parents=True, exist_ok=True)
    t0, n, chars, ntok = time.time(), 0, 0, 0
    with gzip.open(OUT / "speeches.jsonl.gz", "wt", encoding="utf-8") as fs, \
            gzip.open(OUT / "meta.csv.gz", "wt", encoding="utf-8", newline="") as fm, \
            Pool(workers, initializer=_init) as pool:
        w = csv.DictWriter(fm, fieldnames=META, extrasaction="ignore")
        w.writeheader()
        for out in pool.imap(_work, chunks(kept(limit), CHUNK)):
            for s in out:
                fs.write(json.dumps(s, ensure_ascii=False) + "\n")
                w.writerow(s)
                n += 1; chars += s["chars"]; ntok += s["ntok"]
            if n % 100000 < CHUNK:
                print(f"{n:,} speeches, {chars / 1e6:.0f}M chars, {time.time() - t0:.0f}s", flush=True)
    return {"speeches": n, "chars": chars, "tokens": ntok, "tokenize_seconds": round(time.time() - t0)}


def build_ids():
    """Second pass: global vocab by count (ties by first occurrence) and int32 id arrays."""
    t0 = time.time()
    prov, parts, offsets, pos = {}, [], [0], 0
    with gzip.open(OUT / "speeches.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            seg = json.loads(line)["seg"]
            a = []
            for s in seg:
                a.extend(prov.setdefault(t, len(prov)) for t in s)
                a.extend((-1,) * PAD)
            parts.append(np.asarray(a, dtype=np.int32))
            pos += len(a)
            offsets.append(pos)
    ids = np.concatenate(parts) if parts else np.zeros(0, np.int32)
    del parts
    counts = np.bincount(ids[ids >= 0], minlength=len(prov))
    order = sorted(range(len(prov)), key=lambda j: (-counts[j], j))      # by count, ties by first occurrence
    lut = np.empty(len(prov) + 1, dtype=np.int32)
    lut[np.array(order, dtype=np.int64)] = np.arange(len(order), dtype=np.int32)
    lut[-1] = -1
    ids = lut[ids]
    itos = list(prov)
    with open(OUT / "vocab.tsv", "w", encoding="utf-8") as f:
        for j in order:
            f.write(f"{itos[j]}\t{counts[j]}\n")
    np.save(OUT / "ids.npy", ids)
    np.save(OUT / "offsets.npy", np.asarray(offsets, dtype=np.int64))
    return {"vocab": len(prov), "id_array_len": int(len(ids)), "build_seconds": round(time.time() - t0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import kiwipiepy
    summ = {"kiwipiepy": kiwipiepy.__version__, "workers": a.workers, "limit": a.limit}
    summ.update(tokenize(a.workers, a.limit))
    summ.update(build_ids())
    (OUT / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False))


if __name__ == "__main__":
    main()
