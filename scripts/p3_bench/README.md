# scripts/p3_bench — 합성 주입 벤치마크 (P1)

`docs/ANALYSIS_PLAN.md` P1과 `docs/LM_COMPARISON.md` 3–4절의 벤치마크다. 설계를 실제로 정하면서 바뀐 부분은 `docs/LM_COMPARISON.md` 3.6절에 있다.

**셀:** 21대. 민주 계열(`dem`, A)은 그대로 두고, 보수 계열(`con`, B)만 고친다.
**시드:** 0은 개발용, 1–3은 시험용이다. 시험 시드는 설정을 고정한 뒤 한 번만 돌린다.

```
python scripts/p2_prep/tokenize_corpus.py --workers 12   # 먼저 토큰 캐시 (data/tokens/)
python scripts/p3_bench/build_corpus.py --seed 0         # 주입 말뭉치 → data/bench/seed0/, 점검 → results/bench/checks_seed0.json
python scripts/p3_bench/run_count.py --seed 0            # 계수 모델 B0–B4, M1–M3 → results/bench/count_seed0.json
python scripts/p3_bench/summarize.py --seeds 1 2 3       # 시험 시드를 합친 AUC·표준오차·DeLong 쌍체 검정 → results/bench/summary_test_count.json
```

| 파일 | 내용 |
|---|---|
| `build_corpus.py` | 역할 추출(양성·C1·C2·C3, p 다섯 단계, 가까운/먼 기증어), 텍스트 주입, 고친 발언만 다시 토큰화, R1·R2·R3 점검 |
| `run_count.py` | 계수 모델을 한 번 학습하고 항목별 점수와 AUC 표를 저장 |
| `lm_l0.py` | L0: `lm` 환경에서 KLUE 토큰/글자 비율, DAPT 학습·추론 처리량, VRAM 측정 → `results/bench/lm_l0.json` |
| `summarize.py` | 시험 시드를 합쳐 AUC(DeLong 표준오차)와 방법 간 쌍체 검정(`src/core/stats.py`)을 계산 |

`data/bench/`는 커밋하지 않는다(다시 만들 수 있고 크다). 고친 발언의 텍스트는 `data/bench/seed{S}/edited.jsonl.gz`에 있고, LM이 이것을 읽는다.
