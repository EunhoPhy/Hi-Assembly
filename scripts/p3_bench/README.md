# scripts/p3_bench — 합성 주입 벤치마크 (P1)

`docs/ANALYSIS_PLAN.md` P1과 `docs/LM_COMPARISON.md` 3–4절의 벤치마크다. 설계를 실제로 정하면서 바뀐 부분은 `docs/LM_COMPARISON.md` 3.6절에 있다.

**셀:** 21대. 민주 계열(`dem`, A)은 그대로 두고, 보수 계열(`con`, B)만 고친다.
**시드:** 0은 개발용, 1–3은 시험용이다. 시험 시드는 설정을 고정한 뒤 한 번만 돌린다.

```
python scripts/p2_prep/tokenize_corpus.py --workers 12   # 먼저 토큰 캐시 (data/tokens/)
python scripts/p3_bench/build_corpus.py --seed 0         # 주입 말뭉치 → data/bench/seed0/, 점검 → results/bench/checks_seed0.json
python scripts/p3_bench/run_count.py --seed 0            # 계수 모델 B0–B4, M1–M3 → results/bench/count_seed0.json
python scripts/p3_bench/summarize.py --seeds 1 2 3       # 시험 시드를 합친 AUC·표준오차·DeLong 쌍체 검정 → results/bench/summary_test_count.json

# L1 (lm 환경: /c/Anaconda3/envs/lm/python.exe, requirements-lm.txt)
python scripts/p3_bench/lm_dapt.py --seed 0              # klue/roberta-base DAPT(MLM, 5천만 토큰) → data/lm/seed0/dapt, results/bench/lm_dapt_seed0.json
python scripts/p3_bench/lm_score.py --seed 0 --model dapt --workers 4   # L1 출현 임베딩·PRT/APD → results/bench/lm_score_dapt_seed0.json
python scripts/p3_bench/lm_score.py --seed 0 --model base --workers 4   # L1-base (DAPT 없음) → results/bench/lm_score_base_seed0.json
python scripts/p3_bench/summarize.py --source count lm_score_dapt lm_score_base   # 시드마다 항목별로 합쳐 L1 vs M2, L1 vs L1-base 쌍체 검정
                                                                                  # → results/bench/summary_test_count+lm_score_dapt+lm_score_base.json
```

긴 작업은 Claude Code 밖의 별도 터미널에서 돌린다. 메모리가 잠깐 부족해지면 Claude Code가 백그라운드 작업을 끊는다.
- `run_rebuild.sh`: 시드 0–3의 말뭉치와 계수 모델, 요약, 개발 시드 DAPT·채점을 한 번에 돌린다(약 4시간).
- `run_test_lm.sh`: 시험 시드 1–3의 DAPT, L1·L1-base 채점을 돌린다(약 9시간).
- 진행 상황은 `logs/*.status`에, 단계별 로그는 `logs/`에 남는다.

| 파일 | 내용 |
|---|---|
| `build_corpus.py` | 역할 추출(양성·C1·C2·C3·C4, p 다섯 단계, 가까운/먼 기증어), 텍스트 주입, 고친 발언만 다시 토큰화, R1·R2·R3 점검 |
| `run_count.py` | 계수 모델을 한 번 학습하고 항목별 점수와 AUC 표를 저장 |
| `lm_l0.py` | L0: `lm` 환경에서 KLUE 토큰/글자 비율, DAPT 학습·추론 처리량, VRAM 측정 → `results/bench/lm_l0.json` |
| `lm_dapt.py` | L1 1단계: 주입 말뭉치(두 진영)로 klue/roberta-base를 MLM 15%로 추가 학습. 30분마다 체크포인트(`--resume`) |
| `lm_score.py` | L1 2단계: 항목마다 진영별 출현 ≤ 500개를 뽑아 Kiwi 글자 위치로 찾고, 하위어 창 128로 임베딩해 PRT/APD 점수와 분할 신뢰도를 계산. 임베딩은 `data/lm/seed{S}/`에 캐시 |
| `run_rebuild.sh`, `run_test_lm.sh` | 위 단계를 묶은 실행 스크립트(별도 터미널용) |
| `summarize.py` | 시험 시드를 합쳐 AUC(DeLong 표준오차)와 방법 간 쌍체 검정(`src/core/stats.py`)을 계산. `--source`를 여러 개 주면 시드마다 항목 목록이 같은지 확인하고 합친다 |

`data/bench/`와 `data/lm/`(학습한 가중치, 임베딩 캐시)은 커밋하지 않는다(다시 만들 수 있고 크다). 고친 발언의 텍스트는 `data/bench/seed{S}/edited.jsonl.gz`에 있고, LM이 이것을 읽는다.
