"""Text-level synthetic injection for the LM comparison benchmark (docs/LM_COMPARISON.md §3).

src/core/synthetic.py edits id arrays, which only the count models can read. A language model reads text,
so here the same pseudo-word design (Shoemark et al. 2019) is applied to the speech text itself; both the
count models (after re-tokenising) and the LM then see exactly the same corpus. Only group B's documents
are passed in and edited; group A is left as it is.

Items (all words are common nouns, Kiwi tag NNG, as the tokenizer emits them):
  positive (t, d)   delete a fraction p of t's occurrences **with their whole sentence**; then rewrite as many
                    occurrences of donor d as t lost through its own deletions, so that share of its B-usages now
                    carries d's meaning. Planted split. Occurrences t loses because a sentence was deleted for another
                    item are background thinning, as for every untouched word: they are not replaced, so t's
                    frequency moves only by that background rate (2026-12-14; before, they were replaced too, which
                    raised the planted share far above p when many items share a corpus).
  C2  thin w        delete a fraction p of w's occurrences with their sentences. Frequency moves, meaning not.
  C3  topic w       remove a fraction p of B's documents in the committee stratum where w is most frequent.
                    Mimics camps speaking in different committees; meaning does not change.
  C4  resample w     (2026-12-15) the rewrite null: delete a fraction p of w's sentences as for a target, then put
                    in each deleted sentence's place verbatim copies of other B sentences in which w stands free
                    (once, and with no other item word), one copy per occurrence lost. Sources are used once each
                    before any is used again (at large p a word has fewer such sentences than it lost).
                    Same deletion (with the targets, any sentence), the same number of new free-standing
                    occurrences as a target gets, but drawn from B's own usage of w: the editing is the same, the
                    meaning is not changed. A model that scores C4 above C1 reads the editing, not the meaning.
                    Copies are drawn with ``resample_rng`` (default ``rng``).
  C3  strata {s: p} (benchmark form, 2026-12-14) remove a fraction p of B's documents of stratum s directly; the
                    caller then takes the words most concentrated in s as C3 items. With ~20 strata, 100 per-word
                    removals would take most of B away; a few stratum removals give many C3 items cheaply.

``p`` is one fraction for all items or a mapping word → fraction (targets and C2 words), so one corpus can hold
items at several p. ``parse`` (optional) replaces the serial parser: ``parse(items, words) -> {i: _Doc}`` for
``items`` = [(doc index, text)], e.g. a process pool; the result must equal the serial one.

Korean particles: the particle after a noun depends on its final consonant (복지가 / 정책이, 복지로 / 정책으로,
노동으로 vs 물로). A donor rewritten into a target with another final class would leave a broken particle that a
LM spots at once, which would favour the LM for the wrong reason. So a pair must share ``final_class``
(none / ㄹ / other). ``check_r2`` re-tokenises every rewritten sentence and checks the particle rules (R2).

Free-standing donors only: a donor occurrence is rewritten only if it starts its word and is followed by a
particle, the copula, an ending or punctuation (``FREE_NEXT``), and only if Kiwi then reads the target back at
that place (rejection sampling; pairs with more than ``max_reject`` rejections are skipped and reported).

Order of operations (fixed, all random draws from one ``rng``): C3 document removal → sentence deletions for
targets and C2 words (sorted word order) → donor rewrites. Counts are realised, not nominal: the report gives,
per item, how many occurrences there were, how many were lost and how many were rewritten, and the
expected counts after the edit, which tests/test_text_inject.py checks by re-tokenising.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from .tokenizer import SENT_RE

NOUN_TAG = "NNG"
# A donor occurrence is rewritten only when it stands free: it starts its word (no Hangul right before it) and
# the next morpheme is a particle, the copula, an ending, punctuation or nothing. Otherwise the rewrite would
# break a derived verb or a compound (개발하면 → 의원실하면, 예산편성 → 예산실적) and Kiwi would not recover it.
FREE_NEXT = ("J", "VCP", "E", "S", "END")

# particle pairs (after a consonant, after a vowel); for 으로/로 a final ㄹ takes the vowel form
PARTICLES = [("을", "를"), ("은", "는"), ("과", "와"), ("으로", "로"), ("이", "가"), ("아", "야"),
             ("이나", "나"), ("이랑", "랑"), ("이라고", "라고"), ("이라는", "라는"), ("이라도", "라도")]


def final_class(word: str) -> str | None:
    """'none' (no final consonant), 'rieul' (ㄹ) or 'other'; None if the word does not end in a Hangul syllable."""
    if not word or not ("가" <= word[-1] <= "힣"):
        return None
    j = (ord(word[-1]) - 0xAC00) % 28
    return "none" if j == 0 else "rieul" if j == 8 else "other"


def _particle_at(rest: str):
    """The particle pair whose either form starts ``rest`` and is followed by a non-Hangul char (or the end):
    returns (consonant_form, vowel_form, form_found) or None. Longest forms first, so 으로 wins over 으."""
    best = None
    for c, v in PARTICLES:
        for form in (c, v):
            if rest.startswith(form) and (len(rest) == len(form) or not ("가" <= rest[len(form)] <= "힣")):
                if best is None or len(form) > len(best[2]):
                    best = (c, v, form)
    return best


def particle_ok(noun: str, rest: str) -> bool | None:
    """Does the particle at the start of ``rest`` agree with ``noun``'s final consonant?
    None if ``rest`` does not start with a known particle (nothing to check)."""
    hit = _particle_at(rest)
    cls = final_class(noun)
    if hit is None or cls is None:
        return None
    c, v, form = hit
    if c == v:
        return True
    want = v if cls == "none" or (cls == "rieul" and c == "으로") else c
    if c == "이" and form == "이" and cls == "none":
        return False                       # 복지이 + space: subject particle after a vowel
    return form == want


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of the sentences ``Tokenizer.segments`` would use (same separator ``SENT_RE``)."""
    out, pos = [], 0
    for m in SENT_RE.finditer(text):
        if m.start() > pos:
            out.append((pos, m.start()))
        pos = m.end()
    if pos < len(text):
        out.append((pos, len(text)))
    return out


class _Doc:
    """One parsed document: sentences and the NNG occurrences of the words of interest."""

    def __init__(self, text, tok, words):
        self.text = text
        self.sents = sentence_spans(text)
        self.ntok = []                         # content tokens per sentence (for R1)
        self.occ = defaultdict(list)           # word -> [(sent_idx, start, end)]
        self.free = set()                      # (start) of occurrences that stand free (FREE_NEXT)
        for i, (a, b) in enumerate(self.sents):
            sp = tok.spans(text[a:b], next_tag=True)
            self.ntok.append(len(sp))
            for form, tag, s, e, nxt in sp:
                if tag == NOUN_TAG and form in words:
                    self.occ[form].append((i, a + s, a + e))
                    before = text[a + s - 1] if a + s > 0 else " "
                    if not ("가" <= before <= "힣") and nxt.startswith(FREE_NEXT) and text[a + s:a + e] == form:
                        self.free.add(a + s)


def noun_stats(docs, tok, min_len=2):
    """Per NNG word: occurrences and free-standing occurrences (the ones a donor rewrite may use).
    Returns (n: Counter, free: Counter). The benchmark's item pool should keep words that are mostly free
    (e.g. free / n ≥ 0.5): 정지, 단순, 다양 occur almost only inside 정지하다 / 단순하다 and cannot be donors."""
    n, free = Counter(), Counter()
    for doc in docs:
        text = doc["text"]
        for a, b in sentence_spans(text):
            for form, tag, s, e, nxt in tok.spans(text[a:b], next_tag=True):
                if tag != NOUN_TAG or len(form) < min_len:
                    continue
                n[form] += 1
                before = text[a + s - 1] if a + s > 0 else " "
                if not ("가" <= before <= "힣") and nxt.startswith(FREE_NEXT) and text[a + s:a + e] == form:
                    free[form] += 1
    return n, free


def parse_serial(items, words, tok):
    """{doc index: _Doc} for the documents that contain one of ``words`` as NNG."""
    out = {}
    for i, text in items:
        pd = _Doc(text, tok, words)
        if pd.occ:
            out[i] = pd
    return out


def inject_text(docs, tok, pairs=(), thin=(), topic=(), p=0.2, rng=None, stratum_key="stratum", max_reject=0.2,
                strata=None, parse=None, resample=(), resample_rng=None):
    """Edit group B's documents. ``docs``: list of dicts with "text" (masked speech) and, for C3, ``stratum_key``.
    Returns (new_docs, report). Input dicts are not modified; removed documents are left out of new_docs and
    edited ones get "edited": True. See the module docstring for the design.

    Each donor rewrite is accepted only if Kiwi reads the target back as one NNG at that place in the rewritten
    sentence; otherwise another donor occurrence is tried. A pair whose rejection share exceeds ``max_reject``
    (or that runs out of donor occurrences) is marked ``skipped``: its target lost occurrences but got no
    rewrites, so it is neither a positive nor a clean negative and the benchmark must leave it out."""
    rng = rng or np.random.default_rng(0)
    pw = (lambda w: p[w]) if isinstance(p, dict) else (lambda w: p)
    pairs = [tuple(x) for x in pairs]
    for t, d in pairs:
        if final_class(t) is None or final_class(t) != final_class(d):
            raise ValueError(f"pair ({t}, {d}) differs in final-consonant class")
    words = {w for pr in pairs for w in pr} | set(thin) | set(topic) | set(resample)
    if len(words) != 2 * len(pairs) + len(thin) + len(topic) + len(resample):
        raise ValueError("a word is used in more than one role")

    items = [(i, doc["text"]) for i, doc in enumerate(docs) if any(w in doc["text"] for w in words)]
    parsed = parse(items, words) if parse else parse_serial(items, words, tok)  # doc index -> _Doc
    parsed = dict(sorted(parsed.items()))
    where = defaultdict(list)                    # word -> doc indices (ascending) that contain it
    for i, pd in parsed.items():
        for w in pd.occ:
            where[w].append(i)
    n_before = Counter({w: sum(len(pd.occ[w]) for pd in parsed.values()) for w in words})
    report = {"p": p if not isinstance(p, dict) else "per-item", "items": [], "n_docs": len(docs), "removed_docs": 0,
              "deleted_sentences": 0, "deleted_tokens": 0, "rewritten_tokens": 0}

    # --- C3: drop a fraction p of the documents of each topic word's top stratum
    removed = set()
    for s, ps in sorted((strata or {}).items()):
        pool = [i for i, doc in enumerate(docs) if doc.get(stratum_key) == s and i not in removed]
        k = int(round(ps * len(pool)))
        drop = set(rng.choice(len(pool), k, replace=False).tolist()) if k else set()
        removed |= {pool[j] for j in drop}
        report["items"].append({"kind": "stratum", "stratum": s, "p": ps, "stratum_docs": len(pool), "docs_removed": k})
    for w in sorted(topic):
        by_stratum = Counter()
        for i, pd in parsed.items():
            by_stratum[docs[i].get(stratum_key)] += len(pd.occ[w])
        if not by_stratum:
            report["items"].append({"kind": "topic", "word": w, "n_before": 0}); continue
        top = sorted(by_stratum.items(), key=lambda kv: (-kv[1], str(kv[0])))[0][0]
        pool = [i for i, doc in enumerate(docs) if doc.get(stratum_key) == top and i not in removed]
        k = int(round(pw(w) * len(pool)))
        drop = set(rng.choice(len(pool), k, replace=False).tolist()) if k else set()
        removed |= {pool[j] for j in drop}
        report["items"].append({"kind": "topic", "word": w, "stratum": top, "stratum_docs": len(pool), "docs_removed": k})
    report["removed_docs"] = len(removed)
    report["removed_idx"] = sorted(removed)

    # --- sentence deletions for targets and C2 words
    deleted = set()                              # (doc, sent)
    lost = Counter()                             # all losses (own deletions + other items' sentences)
    own = Counter()                              # occurrences lost through the word's own deletions
    slots = {}                                   # word -> its own deleted sentences [(doc, sent, occurrences)]

    def alive(w):
        return [(i, s, a, b) for i in where[w] if i not in removed
                for (s, a, b) in parsed[i].occ[w] if (i, s) not in deleted]

    n_alive0 = {w: len(alive(w)) for w in words}  # after C3, before deletions
    for w in sorted({t for t, _ in pairs} | set(thin) | set(resample)):
        need = int(round(pw(w) * n_alive0[w]))
        dels = []
        sents = sorted({(i, s) for i, s, _, _ in alive(w)})
        order = rng.permutation(len(sents))
        have = 0                                 # own deletions only: losses through other items' sentences are
        for j in order:                          # background thinning, as for every untouched word (2026-12-14)
            if have >= need:
                break
            i, s = sents[j]
            if (i, s) in deleted:
                continue
            deleted.add((i, s))
            c = len([1 for (s2, _, _) in parsed[i].occ[w] if s2 == s])
            have += c
            dels.append((i, s, c))
        own[w], slots[w] = have, dels

    # --- C4: copies of free-standing w-sentences (w once, no other item word) into w's own deleted sentences
    rrng = resample_rng if resample_rng is not None else rng
    fill = defaultdict(list)                     # (doc, sent) -> texts put in place of the deleted sentence
    inserted, short_c4, max_reuse = Counter(), [], Counter()

    def alone(i, s, w):                          # sentence s of doc i holds no item word but w
        return all(v == w or all(s2 != s for s2, _, _ in parsed[i].occ[v]) for v in parsed[i].occ)

    for w in sorted(resample):
        src = [(i, s) for i, s, a, b in alive(w) if a in parsed[i].free and alone(i, s, w)
               and sum(1 for s2, _, _ in parsed[i].occ[w] if s2 == s) == 1]
        if own[w] and not src:
            short_c4.append(w); continue
        reps = -(-own[w] // len(src)) if src else 0      # every source once before any twice
        pick = np.concatenate([rrng.permutation(len(src)) for _ in range(reps)])[:own[w]] if reps else []
        max_reuse[w] = reps
        k = 0
        for i, s, c in slots[w]:
            for _ in range(c):
                i2, s2 = src[pick[k]]; k += 1
                sa, sb = parsed[i2].sents[s2]
                fill[(i, s)].append(parsed[i2].text[sa:sb])
        inserted[w] = own[w]
    for w in words:
        lost[w] = n_alive0[w] - len(alive(w))

    # --- donor rewrites: as many as the target lost through its own deletions
    edits = defaultdict(list)                    # doc -> [(start, end, new_text, target, donor)]
    rewritten = Counter()
    n_cand, rejected = Counter(), {}
    skipped_pairs = []
    for t, d in pairs:
        k = own[t]
        cand = [(i, s, a, b) for (i, s, a, b) in alive(d) if a in parsed[i].free]
        n_cand[d] = len(cand)
        chosen, rej = [], 0
        for j in rng.permutation(len(cand)) if k else []:
            if len(chosen) == k:
                break
            i, s, a, b = cand[j]
            sa, sb = parsed[i].sents[s]
            sent = parsed[i].text[sa:a] + t + parsed[i].text[b:sb]
            if any(f == t and tag == NOUN_TAG and s0 == a - sa for f, tag, s0, _ in tok.spans(sent)):
                chosen.append((i, a, b))
            else:
                rej += 1                         # Kiwi would not read t here: try another donor occurrence
        rejected[(t, d)] = rej
        if len(chosen) < k or (k and rej / (rej + len(chosen)) > max_reject):
            skipped_pairs.append((t, d)); continue
        for i, a, b in chosen:
            edits[i].append((a, b, t, t, d))
        rewritten[t] = rewritten[d] = k

    # --- apply: delete sentences, rewrite spans left to right, log rewritten positions in the new text
    new_docs, rewrites = [], []
    for i, doc in enumerate(docs):
        if i in removed:
            continue
        if i not in parsed or (not edits[i] and not any((i, s) in deleted for s in range(len(parsed[i].sents)))):
            new_docs.append(doc); continue
        pd = parsed[i]
        dels = [s for s in range(len(pd.sents)) if (i, s) in deleted]
        report["deleted_sentences"] += len(dels)
        report["deleted_tokens"] += sum(pd.ntok[s] for s in dels)
        ops = _merge([_cut_range(pd, s, fill.get((i, s))) for s in dels]) + [(a, b, new) for a, b, new, _, _ in edits[i]]
        ops.sort()
        text, delta, pos = pd.text, 0, []
        for (a, b, new), meta in zip(ops, [_meta(edits[i], a) for a, _, _ in ops]):
            text = text[:a + delta] + new + text[b + delta:]
            if meta is not None:
                pos.append((a + delta, *meta))
            delta += len(new) - (b - a)
        new_docs.append(dict(doc, text=text, edited=True))
        rewrites += [(len(new_docs) - 1, a, t, d) for a, t, d in pos]
        report["rewritten_tokens"] += len(pos)

    for t, d in pairs:
        ok = (t, d) not in skipped_pairs
        report["items"].append({"kind": "positive", "word": t, "donor": d, "skipped": not ok, "p": pw(t),
                                "donor_rejected": rejected.get((t, d), 0),
                                "n_before": n_alive0[t], "n_lost": lost[t], "n_lost_own": own[t],
                                "n_rewritten": rewritten[t],
                                "p_real": own[t] / n_alive0[t] if n_alive0[t] else 0.0,
                                "expect_after": n_alive0[t] - lost[t] + rewritten[t],
                                "donor_before": n_alive0[d], "donor_free": n_cand[d],
                                "donor_expect_after": n_alive0[d] - lost[d] - rewritten[d]})
    for w in sorted(thin):
        report["items"].append({"kind": "thin", "word": w, "p": pw(w), "n_before": n_alive0[w], "n_lost": lost[w],
                                "n_lost_own": own[w], "p_real": own[w] / n_alive0[w] if n_alive0[w] else 0.0,
                                "expect_after": n_alive0[w] - lost[w]})
    for w in sorted(resample):
        report["items"].append({"kind": "resample", "word": w, "p": pw(w), "skipped": w in short_c4,
                                "n_before": n_alive0[w], "n_lost": lost[w], "n_lost_own": own[w],
                                "n_inserted": inserted[w], "max_reuse": max_reuse[w],
                                "p_real": own[w] / n_alive0[w] if n_alive0[w] else 0.0,
                                "expect_after": n_alive0[w] - lost[w] + inserted[w]})
    report["inserted_sentences"] = sum(inserted.values())
    report["n_before_all"] = dict(n_before)
    report["rewrites"] = rewrites                # (new_doc index, char offset, target, donor)
    return new_docs, report


def _sep(t):
    return " " if t[-1:] in ".?!…" else "\n"


def _cut_range(pd, s, fill=None):
    """Sentence s together with the separator after it (or, for the last sentence, the one before it), replaced
    by ``fill`` (C4 copies, each kept a sentence of its own) or by nothing."""
    a, b = pd.sents[s]
    fill = fill or []
    if s + 1 < len(pd.sents):
        return (a, pd.sents[s + 1][0], "".join(t + _sep(t) for t in fill))
    if s > 0:
        return (pd.sents[s - 1][1], b, "".join(_sep(pd.text[:pd.sents[s - 1][1]]) + t for t in fill))
    return (0, len(pd.text), "".join(t + _sep(t) for t in fill).rstrip())


def _merge(cuts):
    """Merge overlapping cuts; their replacement texts are joined in order."""
    out = []
    for a, b, new in sorted(cuts):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b), out[-1][2] + new)
        else:
            out.append((a, b, new))
    return out


def _meta(doc_edits, a):
    """(target, donor) if a rewrite starts at offset a, else None (a deletion)."""
    return next(((t, d) for a2, _, _, t, d in doc_edits if a2 == a), None)


def collateral(n_before, n_after, item_words, min_n=20, alpha=0.01):
    """R1 as decided 2026-12-10 (option 가): sentence deletion is kept, and what must hold is that words *not*
    in the trial lose occurrences only as random thinning would make them.

    ``n_before`` / ``n_after``: per-word counts in group B over the same documents (exclude C3-removed documents
    from ``n_before``), e.g. from ``noun_stats``. For every untouched word with ≥ ``min_n`` occurrences, its loss
    share is compared with the pooled loss share q of all untouched words: one-sided binomial test of "loses
    more than q", Benjamini–Hochberg at ``alpha``. Also the Jensen–Shannon divergence between the before and
    after distributions of untouched words (0 = same shape, bits).

    Pre-registered criterion (docs/LM_COMPARISON.md §3.3 R1): median loss share within q ± 50 %, and at most
    5 % of untouched words flagged. Flagged words are the ones that co-occur with items in the same sentence
    (their contexts lose the item); the share says how much of the vocabulary that touches."""
    from scipy.stats import binom
    words = [w for w, c in n_before.items() if w not in item_words and c >= min_n]
    nb = np.array([n_before[w] for w in words], dtype=float)
    na = np.array([n_after.get(w, 0) for w in words], dtype=float)
    lost = nb - na
    q = lost.sum() / nb.sum() if nb.sum() else 0.0
    pv = binom.sf(lost - 1, nb, q)                       # P(X >= lost)
    order = np.argsort(pv)
    m = len(pv)
    thresh = alpha * np.arange(1, m + 1) / m
    passed = pv[order] <= thresh
    k = passed.nonzero()[0].max() + 1 if passed.any() else 0
    flagged = [words[i] for i in order[:k]]
    pb, pa = nb / nb.sum(), na / na.sum()
    mid = (pb + pa) / 2
    def kl(x, y):
        nz = x > 0
        return float((x[nz] * np.log2(x[nz] / y[nz])).sum())
    share = lost / nb
    return {"n_words": m, "q": float(q), "median_loss": float(np.median(share)) if m else 0.0,
            "p90_loss": float(np.quantile(share, 0.9)) if m else 0.0,
            "flagged": len(flagged), "flagged_share": len(flagged) / m if m else 0.0,
            "flagged_top": [(words[i], int(nb[i]), round(float(share[i]), 3)) for i in order[:min(k, 20)]],
            "jsd_bits": 0.5 * kl(pb, mid) + 0.5 * kl(pa, mid),
            "pass": bool(m and abs(np.median(share) - q) <= 0.5 * q and len(flagged) / m <= 0.05)}


def check_r2(new_docs, report, tok):
    """R2 (model-free naturalness): every rewritten occurrence must re-tokenise as one NNG token equal to the
    target at the logged offset, and a following particle must agree with the target's final consonant.
    Returns {"n", "recovered", "recovery_rate", "particle_checked", "particle_mismatch", "failures"}."""
    n = rec = chk = bad = 0
    fails = []
    for di, a, t, d in report["rewrites"]:
        text = new_docs[di]["text"]
        n += 1
        sa, sb = next(((x, y) for x, y in sentence_spans(text) if x <= a < y), (0, len(text)))
        sp = tok.spans(text[sa:sb])
        hit = any(f == t and tag == NOUN_TAG and sa + s == a for f, tag, s, _ in sp)
        rec += hit
        ok = particle_ok(t, text[a + len(t):a + len(t) + 4])
        if ok is not None:
            chk += 1
            bad += not ok
        if not hit or ok is False:
            fails.append({"doc": di, "offset": a, "target": t, "donor": d, "context": text[max(0, a - 15):a + len(t) + 15],
                          "recovered": hit, "particle_ok": ok})
    return {"n": n, "recovered": rec, "recovery_rate": rec / n if n else 1.0,
            "particle_checked": chk, "particle_mismatch": bad, "failures": fails[:50]}
