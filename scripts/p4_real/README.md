# scripts/p4_real — 실제 개념어 분석 (P2 장 반전)

`docs/ANALYSIS_PLAN.md` 6절 P2와 6.1절(구현 세부)의 분석이다. 측정 장치는 벤치마크에서 고른 L1(마지막 층, PRT)이고, M2는 순위 일치 비교에만 쓴다.

**규칙.** F1(2017년 교체)은 탐색 단계로, 2021-05-10 이전 자료로 계산한 결과만 본다. F2(2022년 교체) 검정은 **한 번만** 실행하고 그 커밋에 `F2-test` 태그를 단다. `p2_analysis.py --phase F2`는 결과 파일이 있으면 멈춘다.

긴 작업과 GPU 작업은 Claude Code 밖의 별도 터미널에서 돌린다.

```
bash scripts/p4_real/run_real_f1.sh      # DAPT → 출현 임베딩 → F1 탐색 (약 2.5–3시간). F2는 돌리지 않는다

# 개별 단계
/c/Anaconda3/envs/lm/python.exe scripts/p4_real/dapt_real.py            # 두 계열 전체 기간으로 DAPT → data/lm/real/dapt, results/real/lm_dapt_real.json
/c/Anaconda3/envs/lm/python.exe scripts/p4_real/embed_real.py           # 단어 57개 출현 표본 + L1 벡터 → data/lm/real/, results/real/embed_real.json
python scripts/p4_real/p2_analysis.py --phase F1                        # 진영 축(창마다), 혼합 로지스틱, 순열, 분류기, 가짜 교체일, M2 순위 일치 → results/real/p2_F1.json
python scripts/p4_real/p2_analysis.py --phase F2 --once                 # F2 검정, 한 번만 → results/real/p2_F2.json (실행함, 태그 F2-test)

# F2 뒤 탐색 (계획 6.2–6.3절)
python scripts/p4_real/p4_shape.py                                      # P4 시간 모양 → results/real/p4_shape.json
python scripts/p4_real/p2_sensitivity.py --s2                           # 민감도 S2 → results/real/p2_sens_S2.json
bash scripts/p4_real/run_real_extra.sh                                  # (외부, GPU) P3·S1용 출현 임베딩 → data/lm/real/{p3,wide}/
python scripts/p4_real/p3_events.py                                     # P3 사건 대칭 → results/real/p3_events.json
python scripts/p4_real/p2_sensitivity.py --s1                           # 민감도 S1 → results/real/p2_sens_S1.json
python scripts/p4_real/p3_events.py --variant volume                    # P3 사후 변형(E3 사건 전 창을 발언량으로 맞춤)
python scripts/p4_real/coupling_test.py                                 # 결합 항(계획 8.1절) → results/real/coupling.json
python scripts/p4_real/coupling_reliability.py                          # 분기별 m_s 반분 신뢰도(사후 진단)
python scripts/p4_real/coupling_power.py; python scripts/p4_real/coupling_ss.py   # 8.2절: 검정력, 상태공간
bash scripts/p4_real/run_turns.sh                                       # (외부, GPU) 8.3절: 모든 출현 임베딩 → 회의 안 발언 순서 결합
```

| 파일 | 내용 |
|---|---|
| `dapt_real.py` | 벤치마크와 같은 DAPT 방법(`scripts/p3_bench/lm_dapt.py`의 `train`)을 실제 말뭉치에 적용 |
| `embed_real.py` | (진영 × 월)마다 최대 150개 출현을 뽑아 Kiwi 글자 위치로 찾고 L1 벡터를 만든다 |
| `p2_analysis.py` | 분석 본체. 함수는 `src/assembly/fieldrev.py`(진영 축, 회귀, 순열, 분류기, PRT), `src/assembly/glmm.py`(화자 임의절편 로지스틱, 적응 가우스–에르미트 구적) |
| `run_real_f1.sh` | 위 세 단계를 묶은 실행 스크립트 |
| `p4_shape.py` | P4: 분기별 m_s, 상수·계단·지연 계단 BIC |
| `p2_sensitivity.py` | 민감도 S1(넓은 진영), S2(당적 변경 의원 제외): 실제 교체 적합과 주 검정 표 |
| `p3_events.py` | P3: E2·E3 앞뒤 Δm_s, 거울상 TOST |
| `coupling_test.py`, `coupling_reliability.py` | 진영 단위 결합 λ = J + K(`src/assembly/coupling.py`)와 그 식별 가능성 진단 |
| `coupling_power.py`, `coupling_ss.py` | 결합 검정력 모의, 상태공간 AR(1)과 단어 통합(8.2절) |
| `turn_coupling.py`, `run_turns.sh` | 회의 안 앞뒤 출현 비교로 결합 식별(8.3절, `src/assembly/turns.py`) |
| `run_real_extra.sh` | `embed_real.py --set p3`, `--set wide`를 묶은 외부 실행 스크립트 |

`data/lm/real/`(가중치, 임베딩)은 커밋하지 않는다.
