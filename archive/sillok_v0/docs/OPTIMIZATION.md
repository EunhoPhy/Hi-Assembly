# Optimisation plan (memory part implemented 2026-12-02, see bottom)

## Baseline profile (cloud sandbox, 2 cores, snippet corpus)
`python scripts/profile_pipeline.py` → V=3,257 tokens, TR matrix 19,542×3,257, nnz(M)=2.44M, nnz(PPMI)=1.69M.

| step | time | note |
|---|---|---|
| tokenize_all | 2.12 s | once per run — cacheable |
| tokenizer_fit | 1.31 s | once per run — cacheable |
| load_jsonl | 0.65 s | once per run |
| build_vocab | 0.44 s | once per run |
| **encode** (python loop) | 0.84 s | **per fit** |
| **cooc** (sparse build) | 0.96 s | **per fit** |
| ppmi | 0.06 s | per fit |
| **svds k=100** | 1.92 s | **per fit** |
| [alt] sklearn randomized_svd | 3.54 s | slower — rejected |

One TR fit ≈ 3.8 s. A full run does ≈ 200 refits (30 null permutations, 60 sense subsamples/permutations,
~110 synthetic/scaling fits incl. PeriodSVD). Wall time ≈ 45 min. With the full XML (~13.5× text,
larger V) per-fit cost will grow several-fold, so the refit count is what must be attacked.

## Targets, in order of expected payoff
1. **Parallel refits** (embarrassingly parallel): permutations, subsamples, synthetic seeds/p-values.
   `joblib.Parallel(n_jobs=-1, backend="loky")` works on Windows (needs the existing `if __name__ == "__main__"` guard).
   Pass seeds explicitly per task so results stay identical regardless of worker order.
   Watch memory: each worker holds the docs; prefer passing pre-encoded int arrays (see 2).
   Expected: ≈ n_cores× on null/senses/synth.
2. **Encode once, relabel per fit.** Encode every document once to (int token array, doc id). A permutation
   or subsample only changes doc→period labels, so the TR row index is `token + V*period[doc]` — rebuild the
   COO matrix from cached triplets (or cache per-doc co-occurrence triplets and just remap rows).
   Removes the python `encode` loop (0.84 s) from every fit and most of `cooc`.
3. **Cache tokenisation** (pickle/npz of `toks` + vocab keyed by corpus hash + tokenizer settings): −3.4 s per run;
   matters more for the 41.3M-char XML corpus (load_official_xml alone ≈ 85 s).
4. **SVD**: try `scipy.sparse.linalg.svds(..., solver="propack")`, float32 PPMI, and warm start (`v0` from the
   unpermuted fit's leading vector) for permutation refits. Measure; keep only if check_regression passes
   within tolerance (sign/rotation of SVD factors must not matter downstream — cosine distances and
   neighbour lists are invariant to it).
5. `local_neighbourhood` is a python loop over V; vectorise with batched argpartition if it shows up in profiles.

## Protocol for every optimisation
```
python run_all.py --quick --tag opt
python scripts\check_regression.py results_opt     # must be all PASS
python scripts\profile_pipeline.py                 # record new timings in this file
```
Permutation-based outputs (z, null bands) may change if permutation order changes; that is acceptable only if
seeds are still fixed per task (reproducible run-to-run).


## Done 2026-12-02: memory (full XML, `python scripts/mem_profile.py --xml-dir ...`)
The full XML run was killed by memory pressure: one TR fit peaked at 15 GB, so even 2 parallel
processes exceeded 31 GB RAM.  Causes and fixes (all in `src/embed.py`, `src/experiments.py`):

| step | before | after | fix |
|---|---|---|---|
| tokenize + vocab | 4.7 GB, 104 s | 1.7 GB, 87 s | `tokenize_to_ids`: int32 id array per doc (41M CJK 1-char `str` objects ≈ 3.3 GB) |
| TR fit, 6 eras | 15.1 GB, 51 s | 4.9 GB, 21 s | `encode` = `np.concatenate` of cached ids (no Python int lists); `cooc` adds one (distance, direction) COO block at a time instead of concatenating 6 blocks of 45M entries |
| inject | 36 s | 1.2 s | edit one int array (`np.flatnonzero` positions, same rng order) instead of `copy.deepcopy` of all late token lists |
| tr+ps early/late | 15.8 GB, 88 s | 5.1 GB, 37 s | (same) |

Regression: `results_opt` 8/8 PASS (max |Δ| 6e-14: summation order in `cooc` changed). gold/null/senses
bands/change-point eval identical to 1e-13. Only B2 `unaligned` AUCs moved (arbitrary SVD basis flips
under 1e-14 perturbations; already excluded from the gate) → B2 numbers are not reproducible by design.
Still open: parallel refits inside a stage (joblib), SVD solver tweaks.
