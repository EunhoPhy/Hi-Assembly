# 비교 모델 후보와 참고문헌

2026-12-14 정리. 지금까지 논의한 비교(기준) 모델 후보를 한곳에 모은 문서다. 상태, 역할, 선택 이유, 코드 위치를 적는다.
과제 규정상 "가설을 시험할 비교 모델"과 "수업 범위 밖 모델을 고른 이유"가 보고서에 있어야 하므로, 보고서의 모델 선택 절은 이 문서를 바탕으로 쓴다.
세부 설계는 링크한 문서에 있다.

**상태 표기:** ✅ 구현됨 · 🔜 구현 예정 · ⭕ 선택(여유가 있을 때) · ⏸ 잠정(남은 자원에 따라 범위 결정) · ❌ 쓰지 않음(이유 기재)

## 1. 의미 분화 탐지: 주 방법과 기준 모델

모두 같은 합성 주입 벤치마크(양성, C1, C2 빈도, C3 주제)와 같은 지표(AUC, DeLong 쌍체 검정)로 비교한다.
벤치마크는 `docs/LM_COMPARISON.md` 3–4절, 판정 규칙은 `docs/ANALYSIS_PLAN.md` P1에 있다.

| 기호 | 모델 | 상태 | 무엇을 보나 | 왜 넣었나 | 코드 |
|---|---|---|---|---|---|
| B0 | 무작위 점수 | ✅ | — | 우연 수준. 모든 방법이 넘어야 할 바닥 | `src/core/baselines.py` `random_scores` |
| B1 | 빈도 변화 \|Δ log 상대빈도\| | ✅ | 빈도 | "의미 분화는 사용량 차이일 뿐"이라는 귀무가설. C2(빈도만 줄임)에 걸려야 정상 | `freq_scores` |
| B2 | 정렬하지 않은 SVD | ✅ | 문맥(공간 정렬 없음) | 따로 학습한 임베딩 공간은 서로 임의로 회전되어 있다. 그래서 정렬(M1)이나 공유 공간(M2)이 꼭 필요함을 보인다 | `unaligned_scores` |
| B3 | PPMI 원시 문맥벡터 코사인 | ✅ | 문맥(저차원 표현 없음) | SVD 없이도 되는가. 강한 계수 기반 기준선 | `ppmi_raw_scores` |
| **B4** | **Fightin' Words**: 정보적 디리클레 사전분포를 둔 로그 오즈비의 \|z\| (Monroe, Colaresi & Quinn 2008) | ✅ 2026-12-10 | 빈도 | 정치학에서 "두 집단이 어떤 단어를 다르게 *많이* 쓰는가"를 재는 표준 지표다. 분야의 기존 답보다 의미 수준 방법이 나은지 보인다. B1처럼 C2에 걸려야 정상 | `fightin_words_scores` |
| M1 | 시기·진영별 SVD + Procrustes 정렬 | ✅ | 문맥 | 통시적 임베딩의 표준 기준선(Hamilton et al. 2016) | `src/core/embed.py` `PeriodSVD`, `align_chain` |
| **M2** | **Temporal Referencing**: 중심어에만 꼬리표를 단 [단어@셀 × 문맥] 행렬을 한 번 분해 | ✅ (주 방법 후보) | 문맥 | 정렬 단계가 없어 정렬 오차가 없다(Dubossarsky et al. 2019를 계수 모델에 이식). 실록 v0에서 모든 p에서 가장 좋았다 | `TemporalReferencing` |
| M3 | M2 + 국소 이웃 비교 | ✅ | 문맥(2차 유사도) | 공간 전체의 표류에 둔감하다(Hamilton et al. 2016b) | `local_neighbourhood` |
| **L1** | 회의록 도메인 적응 인코더: `klue/roberta-base`에 회의록으로 MLM 사전학습을 이어 함(DAPT). 점수는 PRT/APD | 🔜 (주 방법 후보) | 출현별 문맥 | 가장 강한 대립가설 "문맥 LM이 더 잘한다". 출현마다 표현이 있어 한 단어의 여러 뜻을 직접 다룬다. 다만 의미 변화 공동과제에서는 정적 방법이 자주 이겼다(Schlechtweg et al. 2020) | 예정 (`docs/LM_COMPARISON.md`) |
| L1-base | L1과 같되 도메인 적응 없음 | 🔜 | 출현별 문맥 | 회의록으로 학습한 효과를 분리하는 절제 실험 | 예정 |
| L2 | `Qwen2.5-0.5B` + 진영별 LoRA, 놀람도 차이 | ⭕ | 진영별 언어모델 확률 | 생성형 LM 계열의 대표. 주제 차이가 그대로 섞이므로 C3 검사가 핵심이다. 질서변수 측정에는 쓰지 않는다 | 예정(GPU 15시간 이상 여유 시) |

**M2와 L1 중 주 방법은 미리 정한 규칙으로 고른다.** "가까운 기증어, p ≤ 0.2" 영역에서 L1이 M2보다 유의하게 높고 특이도(C2·C3 AUC ≥ 0.6)도 지키면 L1을 고른다.
그렇지 않으면 더 싸고 해석이 쉬운 M2를 고른다(`docs/LM_COMPARISON.md` 4절).

## 2. 장 반전(정당 정체성 대 여야 지위): 비교 모델

| 모델 | 상태 | 내용 | 왜 넣었나 |
|---|---|---|---|
| **교체 교차 분류기** (Hirst et al. 2014 방식) | 🔜 | 교체 전 자료로 "이 용례는 어느 진영의 발언인가"를 학습하고 교체 후 자료에 적용한다. 지위어면 정확도가 0.5 아래로 뒤집힌다 | 의미 기저나 임베딩 없이 같은 질문(P2)에 독립적으로 답한다. 구현이 싸다. 정당명은 마스킹돼 있어 정당명을 단서로 쓰지 못한다 |
| 가짜 교체일 귀무분포 | 🔜 | 실제 교체에서 12개월 이상 떨어진 날짜를 교체일로 놓고 같은 r을 계산한다 | 교체가 아니어도 생기는 변동의 크기를 잰다 |
| 셔플 귀무분포 | ✅ (실록 v0) | 문서의 집단 라벨을 섞어 다시 학습한다 | 드문 단어가 "변해 보이는" 착시를 통제한다(Dubossarsky et al. 2017). 빈도별 잡음 바닥 |

## 3. 동역학(운동학적 이징) 모델 비교 — 잠정 (`docs/ANALYSIS_PLAN.md` 8절)

상전이 설계 문서 5절의 모델 비교다. 기호가 위의 M1과 겹치지 않도록 여기서는 I0/I_RF/I1로 쓴다.

| 기호 (원 문서) | 모델 | 상태 | 역할 |
|---|---|---|---|
| I0 (M0) | 장만 있는 모델(J = K = 0) = 진영 × 집권 혼합 로지스틱 회귀 | ✅ P2의 회귀가 이것 | 결합 없이 외부장만으로 설명되는가 |
| I_RF (M_RF) | 단어별 무작위장 모델 | ⏸ | 협동 효과 없이 단어마다 장만 다른 경우 |
| I1 (M1) | 전체 운동학적 이징: 위원회 네트워크 결합 J_ij(같은 정당 +J, 다른 정당 −K) + 장 | ⏸ | 결합 항(대칭 깨짐)을 주장하려면 I0·I_RF보다 화자×시기 블록 교차검증 ELPD에서 2·SE 넘게 앞서야 한다 |

위원회 네트워크에 필요한 날짜별 위원회 소속은 확보했다(`data/committee_membership.csv`, 회의록 발언과 99.97% 일치).

## 4. 검토했지만 쓰지 않거나 미룬 것

| 후보 | 결정 | 이유 |
|---|---|---|
| TF-IDF | ❌ | 문서 안 빈도와 문서 간 희소성을 곱한 빈도 지표라서 뜻의 차이를 재지 못한다. 빈도 계열은 정치학 표준인 B4로 대표한다 |
| 생성형 LLM으로 합성 문장 생성 | ❌ | 평가 대상 LM이 만든 자료로 LM을 평가하는 순환이 생기고, 실존 의원 발언을 흉내 내는 문장이 생긴다. 합성 자료는 실제 문장에 단어를 심는 방식만 쓴다(`docs/LM_COMPARISON.md` 3.1절) |
| 생성형 AI API (OpenAI, Anthropic 등) | ❌ | 과제 규정 위반. 로컬 공개 가중치만 쓴다 |
| 오피니언 마이닝(입장·긍부정 분류) | 보조만 | 재는 것이 의미가 아니라 입장이다. 판별 타당도(입장을 통제해도 의미 차이가 남는가)와 장 후보로만 쓴다(상전이 설계 6절) |
| 표결 기반 이념 점수(NOMINATE·PCA 이상점) | ⏸ 축소안에서 뺌 | 이념의 장 γθ를 따로 추정하는 데 필요했다. 축소안에서는 여야 지위와 정당만 쓴다. 표결 API는 표결일 당적을 주지 않는다(`docs/DATA_SOURCES.md`) |
| WORDFISH 등 텍스트 이념 척도 | ❌ | 문서 단위 위치 추정이다. 단어 의미 분화와 다른 질문이다. 선행연구(법사위 회의록 분석)로만 인용한다 |
| 지지층 게시판 텍스트(외부 요동 ξ) | ⏸ 후속 연구 | 약관·개인정보·IRB 문제. 축소안에서 뺐다 |

## 5. 참고문헌

### 의미 변화 탐지 방법
- Dubossarsky, H., Weinshall, D. & Grossman, E. 2017. Outta control: Laws of semantic change and inherent biases in word representation models. *EMNLP*.
- Dubossarsky, H., Hengchen, S., Tahmasebi, N. & Schlechtweg, D. 2019. Time-out: Temporal referencing for robust modeling of lexical semantic change. *ACL*. (M2)
- Hamilton, W. L., Leskovec, J. & Jurafsky, D. 2016. Diachronic word embeddings reveal statistical laws of semantic change. *ACL*. (M1)
- Hamilton, W. L., Leskovec, J. & Jurafsky, D. 2016b. Cultural shift or linguistic drift? Comparing two computational measures of semantic change. *EMNLP*. (M3)
- Levy, O., Goldberg, Y. & Dagan, I. 2015. Improving distributional similarity with lessons learned from word embeddings. *TACL*. (PPMI–SVD)
- Schlechtweg, D. et al. 2020. SemEval-2020 Task 1: Unsupervised lexical semantic change detection. *SemEval*.
- Shoemark, P., Liza, F. F., Nguyen, D., Hale, S. & McGillivray, B. 2019. Room to Glo: A systematic comparison of semantic change detection approaches with word embeddings. *EMNLP*. (가짜단어 주입)

### 문맥 언어모델
- Giulianelli, M., Del Tredici, M. & Fernández, R. 2020. Analysing lexical semantic change with contextualised word representations. *ACL*.
- Gururangan, S. et al. 2020. Don't stop pretraining: Adapt language models to domains and tasks. *ACL*. (DAPT)
- Kutuzov, A. & Giulianelli, M. 2020. UiO-UvA at SemEval-2020 Task 1: Contextualised embeddings for lexical semantic change detection. *SemEval*.
- Laicher, S., Kurtyigit, S., Schlechtweg, D., Kuhn, J. & Schulte im Walde, S. 2021. Explaining and improving BERT performance on lexical semantic change detection. *EACL SRW*.

### 정치 텍스트
- Azarbonyad, H., Dehghani, M., Beelen, K. et al. 2017. Words are malleable: Computing semantic shifts in political and media discourse. *CIKM*. https://arxiv.org/abs/1711.05603
- Han (2022; 저자 정보 본문 확인 필요). Elite polarization in South Korea: Evidence from a natural language processing model. *Journal of East Asian Studies*.
- Hirst, G., Riabinin, Y., Graham, J., Boizot-Roche, M. & Morris, C. 2014. Text to ideology or text to party status? In *From Text to Political Positions*, John Benjamins. (교체 교차 분류기)
- Hix, S. & Noury, A. 2016. Government-opposition or left-right? The institutional determinants of voting in legislatures. *Political Science Research and Methods* 4(2), 249–273.
- Jurafsky, D., Chahuneau, V., Routledge, B. R. & Smith, N. A. 2014. Narrative framing of consumer sentiment in online restaurant reviews. *First Monday* 19(4). (B4에서 말뭉치 자체를 사전분포로 쓰는 방식)
- Monroe, B. L., Colaresi, M. P. & Quinn, K. M. 2008. Fightin' words: Lexical feature selection and evaluation for identifying the content of political conflict. *Political Analysis* 16(4), 372–403. (B4)
- Rheault, L. & Cochrane, C. 2020. Word embeddings for the analysis of ideological placement in parliamentary corpora. *Political Analysis* 28(1).
- 법사위 회의록 WORDFISH 분석(2021). https://koreascience.or.kr/article/JAKO202128557472160.page (본문 확인 필요)

### 양극화 동역학과 통계물리
- Lee, E. D., Broedersz, C. P. & Bialek, W. 2015. Statistical mechanics of the US Supreme Court. *J. Stat. Phys.* 160, 275–301.
- Leonard, N. E., Lipsitz, K., Bizyaeva, A., Franci, A. & Lelkes, Y. 2021. The nonlinear feedback dynamics of asymmetric political polarization. *PNAS* 118(50).
- Macy, M., Deri, S., Ruch, A. & Tong, N. 2019. Opinion cascades and the unpredictability of partisan polarization. *Science Advances* 5.
- Macy, M. W., Ma, M., Tabin, D. R., Gao, J. & Szymanski, B. K. 2021. Polarization and tipping points. *PNAS* 118(50).
- Mora, T. & Bialek, W. 2011. Are biological systems poised at criticality? *J. Stat. Phys.* 144.
- Schwab, D. J., Nemenman, I. & Mehta, P. 2014. Zipf's law and criticality in multivariate data without fine-tuning. *Phys. Rev. Lett.* 113.

### 통계 방법
- DeLong, E. R., DeLong, D. M. & Clarke-Pearson, D. L. 1988. Comparing the areas under two or more correlated ROC curves. *Biometrics* 44. (쌍체 AUC 비교)
- Hanley, J. A. & McNeil, B. J. 1982. The meaning and use of the area under a ROC curve. *Radiology* 143. (AUC 표준오차, 항목 수 계산)

한국 선행연구 두 편(Han 2022, 법사위 WORDFISH)은 검색 요약만 확인했다. 인용하기 전에 본문을 읽는다.
