# CLAUDE.md — Sillok semantic-change project (archived) → Assembly-minutes pivot

> **Layout since 2026-12-07:** the Sillok v0 project lives in `archive/sillok_v0/` (run its commands from there);
> the corpus-agnostic engine (embed + baselines) is `src/core/`, shared by the archive and the Assembly project.
> Assembly-minutes work: `scripts/p0_feasibility/` (Phase 0), `scripts/p1_collect/` (Phase 1), `data/`, `docs/DATA_SOURCES.md`, `docs/api_specs/`,
> `scripts/p2_prep/` (tokenizer comparison, institution user dictionary), `results/` (Assembly result JSON),
> `src/assembly/` (masking, committee lineage, `parties.py` speaker→member→party-on-date; analyse member-role speeches only;
> `tokenizer.py` Kiwi content morphemes + prefix glue + `data/tokenizer_userdict.txt`, kiwipiepy pinned — docs/TOKENIZER.md;
> `text_inject.py` text-level injection for the LM benchmark — docs/LM_COMPARISON.md §3; `tokcache.py` reads the token cache `data/tokens/`; `bench.py` loads a benchmark corpus; `lm_embed.py` L1 occurrence embeddings + PRT/APD), `scripts/p3_bench/` (benchmark corpora with controls C1–C4 + count-model scoring + L1 DAPT/scoring in the separate `lm` env `/c/Anaconda3/envs/lm`; dev seed 0, test seeds 1–3 run once — verdict 2026-12-20: L1 (last layer, PRT) is the measuring device, M2 the comparison; run long chains in a separate terminal via `run_rebuild.sh` / `run_test_lm.sh`, since Claude Code kills background jobs under memory pressure), `src/core/synthetic.py` (injection with positive/negative controls), `tests/` (`python -m pytest tests -q`),
> `scripts/p4_real/` (real-concept P2: real-corpus DAPT, occurrence embeddings, `p2_analysis.py --phase F1|F2`; F2 runs once, plan §6.1; `src/assembly/fieldrev.py` + `glmm.py` random-intercept logit by adaptive Gauss–Hermite),
> `report/sections/` (report prose in Markdown). Analysis plan `docs/ANALYSIS_PLAN.md` (2026-12-14; constants in `src/assembly/plan.py`, camps in `camp`/`camp_wide` of `data/party_lineage.csv`): F2 is tested once, benchmark test seeds run once after dev seed 0, hypotheses written before results; other changes by commits that give the reason and a line in its change log.
> Comparison-model candidates and references: `docs/COMPARISON_MODELS.md`.
> Each top-level folder has a README.md for teammates (repo is shared publicly) — keep them in step when you add or move files.
> Any change to `src/core/` must keep `archive/sillok_v0` passing `scripts/check_regression.py`.

ML course group project (Chung-Ang Univ., 머신러닝 실습). Measure how Hanja concept words in the
Joseon Annals (조선왕조실록) changed meaning (e.g. 淸: purity → the Qing state) with diachronic
count-based embeddings. Current state: **v0 prototype done** (results, figures, docx report);
next phase is (1) the full NIKH XML corpus and (2) speed optimisation. Full history: `docs/HANDOFF.md`.

## Submission rules (course)
- Any library except generative-AI APIs (no openai/anthropic calls). External APIs OK for preprocessing/data.
- Must ship: README (how to run), group report **.docx**, test data (≥10 items), **a comparison/baseline
  model** to test our hypothesis, requirements.txt. Reasons for choosing out-of-syllabus models must be in the report.

## Commands (Windows, from C:\InML\Sillok\Sillok\archive\sillok_v0)
```powershell
.\setup_windows.ps1                       # venv + deps + quick smoke run
python run_all.py --quick                 # ~3 min, all stages, small budget
python run_all.py                         # full v0 experiments (~45 min on 2 cores)
python run_all.py --stages senses,figures # subset; stages: eras,gold,senses,synth,scaling,changepoint,vizprep,figures
python run_all.py --xml-dir D:\sillok_xml # full NIKH XML (data.go.kr 15053647) instead of snippets
python run_all.py --quick --tag opt; python scripts\check_regression.py results_opt   # after ANY optimisation
python scripts\profile_pipeline.py        # stage timings
python scripts\mem_profile.py --xml-dir D:\sillok_xml   # per-step peak memory (full XML: ~5.1 GB/process)
.\scripts\run_full_parallel.ps1 -XmlDir D:\sillok_xml    # full XML run, 3 processes (~16 GB, ~1-1.3 h)
cd report; npm install; node gen_report.js # rebuild the docx from results\*.json
```
Set `PYTHONUTF8=1` (setup script does) — logs and JSON contain Hanja.

## Layout
- (paths below are relative to `archive/sillok_v0/` unless marked repo root)
- `src/corpus.py` loaders (snippet CSV → jsonl; official XML), `Tokenizer` (char tokens, toponym fusion, person-name → 〈人〉), eras E1–E6, `frame_weights` (keyword-mix importance weights)
- `src/core/embed.py` (repo root) co-occurrence (±3, 1/d, weighted), PPMI (α=.75), `svds` k=100, `PeriodSVD`+`align_chain` (M1 Procrustes), `TemporalReferencing` (M2: stacked [word@period × shared context], one SVD), `local_neighbourhood` (M3)
- `src/core/baselines.py` (repo root) B0 random, B1 |Δlog freq|, B2 unaligned SVD, B3 raw PPMI cosine
- `src/experiments.py` `Fitted` (all methods on one split), `permutation_null`, `inject`/`synthetic_trial`, `change_point`
- `src/gold.py` **pre-registered** hypotheses: CHANGED (12 chars + expected transition + event year), STABLE (33), SENSE_AXES
- `run_all.py` stage orchestration → `results/` + `figures/`; `--tag X` writes `results_X/`, `figures_X/`
- `report/gen_report.js` docx built *from results JSON* (never hand-copy numbers into the report)
- `tests/golden_quick/` reference outputs of `--quick`; `tests/2nd_wpa_000.xml` mock NIKH XML
- `scripts/exploratory/` early ad-hoc scripts — stale APIs, do not run as-is

## Invariants — do not break
- Determinism: every fit is seeded; `--quick` must reproduce `tests/golden_quick` exactly (check_regression.py).
- `src/gold.py` is pre-registration. Don't edit CHANGED/STABLE/SENSE_AXES to fit results; add new hypotheses
  as a new, dated block and say so in the report. (淸's axes were chosen after seeing its neighbours → reported as exploratory.)
- Never rank "semantic change" by raw distance across frequencies: noise floor ∝ 1/√n (fig_noise_floor). Use
  permutation-null excess or sense-axis tests. z-scores are significance, not a ranking (hurt synthetic AUC).
- Snippet corpus needs `frame_weights` (keyword mix shifts massively by era). Full XML gets weight 1.
- Ordinary bootstrap biases PPMI (duplicated docs) → use 80% subsampling without replacement.
- Gojong/Sunjong (king_no > 25) are KOGL type 4: never use their text.

## Key v0 numbers (results/, snippet corpus 3.07M chars = 4.5% of the Annals)
- Synthetic injection p=0.35 (freq 100–3000): M2 TR AUC 0.799, M1 0.755, B3 0.728, B1 0.489, B2 0.533. TR best at every p.
- Scaling: TR AUC +~0.05 per doubling of text, not saturated (full corpus, main editions only = 41.3M chars ≈ 13.5×).
- 淸 '국가' axis: E1–E3 0.13–0.18 → E4 0.44 (> shuffle-null hi 0.31). 倭 piracy→war(E3)→diplomacy(E4) confirmed;
  黨 faction axis peaks E5 (later than predicted); 錢, 邪 not confirmed.
- Whole-vector displacement does NOT separate pre-registered changed vs stable words (≈ freq baseline);
  20-yr change-point strength does (AUC 0.83 after regressing out log-freq) but split *years* are off by ~80 yr median.

## Next steps (priority)
1. Full corpus: get data.go.kr 15053647 XML (`2nd_*.xml`, 673 files) → `--xml-dir`. Verify loader on real files
   (only tested on the mock); check 수정실록 handling and person tags; rerun everything; regenerate report.
2. Optimisation per `docs/OPTIMIZATION.md` (parallel refits, cached per-doc co-occurrence), gated by check_regression.
3. Sense-axis sensitivity analysis (swap anchor sets), more pre-registered concepts, NIKH subject-class stratification.
