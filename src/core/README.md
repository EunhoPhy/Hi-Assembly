# src/core/ — 공용 임베딩 엔진

말뭉치와 무관한 계수 기반 시기별 임베딩 엔진입니다. 실록 v0(`archive/sillok_v0`)에서 만들었고 국회 회의록 프로젝트에서도 씁니다.
numpy/scipy만 쓰며, 시드를 주면 결과가 항상 같습니다.

| 파일 | 내용 |
|---|---|
| `embed.py` | 공출현 행렬(창 ±3, 거리 가중 1/d) → PPMI(α=0.75) → 절단 SVD(k=100) |
| | **M1** `PeriodSVD` + `align_chain`: 시기마다 공간을 따로 만들고 Procrustes 회전으로 정렬 (Hamilton et al. 2016) |
| | **M2** `TemporalReferencing`: 중심어에 시기 꼬리표(`공정@2017`)를 붙여 한 번의 SVD로 같은 공간에 놓음 (Dubossarsky et al. 2019) |
| | **M3** `local_neighbourhood`: 최근접 이웃 구성의 변화 |
| `baselines.py` | 비교 모델. **B0** 무작위, **B1** 빈도 변화, **B2** 정렬하지 않은 SVD, **B3** PPMI 원시 문맥벡터, **B4** Fightin' Words(정보적 디리클레 사전분포를 둔 로그 오즈비의 \|z\|, Monroe·Colaresi·Quinn 2008). B4는 정치학에서 "두 집단이 어떤 단어를 다르게 *많이* 쓰는가"를 재는 표준 지표로, B1처럼 빈도만 보므로 빈도 대조(C2)에 걸려야 정상 |
| `stats.py` | 같은 항목에서 두 AUC를 비교하는 DeLong 쌍체 검정(DeLong 외 1988, 중간 순위로 빠르게 계산하는 Sun·Xu 2014 방식)과 AUC 표준오차. 합성 벤치마크 요약(`scripts/p3_bench/summarize.py`)이 쓴다 |
| `synthetic.py` | 합성 주입 검증(실록 v0에서 이식). 집단 B에서만 목표어 일부를 다른 단어의 뜻으로 바꿔 넣고(양성), 손대지 않은 단어(음성)·빈도만 줄인 단어(빈도 대조)와 섞어 방법별 AUC를 잼. 집단은 시기·진영·진영×시기 무엇이든 됨 |

국회 프로젝트에서는 "시기" 자리에 진영×시기(예: `공정@보수@2019`)를 넣어 같은 방식으로 비교하는 것이 기본 구상입니다.

## 사용 예

```python
import sys; sys.path.insert(0, "src")          # 저장소 루트에서
from core.embed import build_vocab, encode, TemporalReferencing
from core.baselines import freq_scores
```

`synthetic.py`의 `inject_ids`는 실록 v0의 `_inject_ids`와 같은 난수에서 똑같이 편집합니다(`tests/test_synthetic.py`가 확인).
실록 v0는 자기 복사본(`archive/sillok_v0/src/experiments.py`)을 그대로 씁니다.

## 이 폴더를 고칠 때

실록 v0의 결과가 바뀌면 안 됩니다. 고친 뒤 반드시 회귀 테스트를 돌리세요.

```bash
cd archive/sillok_v0
python run_all.py --quick --tag chk
python scripts/check_regression.py results_chk    # tests/golden_quick 과 모두 일치해야 함
```
