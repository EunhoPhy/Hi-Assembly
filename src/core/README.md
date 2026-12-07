# src/core/ — 공용 임베딩 엔진

말뭉치와 무관한 계수 기반 시기별 임베딩 엔진입니다. 실록 v0(`archive/sillok_v0`)에서 만들었고 국회 회의록 프로젝트에서도 씁니다.
numpy/scipy만 쓰며, 시드를 주면 결과가 항상 같습니다.

| 파일 | 내용 |
|---|---|
| `embed.py` | 공출현 행렬(창 ±3, 거리 가중 1/d) → PPMI(α=0.75) → 절단 SVD(k=100) |
| | **M1** `PeriodSVD` + `align_chain`: 시기마다 공간을 따로 만들고 Procrustes 회전으로 정렬 (Hamilton et al. 2016) |
| | **M2** `TemporalReferencing`: 중심어에 시기 꼬리표(`공정@2017`)를 붙여 한 번의 SVD로 같은 공간에 놓음 (Dubossarsky et al. 2019) |
| | **M3** `local_neighbourhood`: 최근접 이웃 구성의 변화 |
| `baselines.py` | 비교 모델. **B0** 무작위, **B1** 빈도 변화, **B2** 정렬하지 않은 SVD, **B3** PPMI 원시 문맥벡터 |

국회 프로젝트에서는 "시기" 자리에 진영×시기(예: `공정@보수@2019`)를 넣어 같은 방식으로 비교하는 것이 기본 구상입니다.

## 사용 예

```python
import sys; sys.path.insert(0, "src")          # 저장소 루트에서
from core.embed import build_vocab, encode, TemporalReferencing
from core.baselines import freq_scores
```

## 이 폴더를 고칠 때

실록 v0의 결과가 바뀌면 안 됩니다. 고친 뒤 반드시 회귀 테스트를 돌리세요.

```bash
cd archive/sillok_v0
python run_all.py --quick --tag chk
python scripts/check_regression.py results_chk    # tests/golden_quick 과 모두 일치해야 함
```
