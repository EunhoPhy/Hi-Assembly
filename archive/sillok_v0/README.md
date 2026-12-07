# 실록 개념어의 의미 변천: 시대별 단어 임베딩 (v0 프로토타입)

조선왕조실록 한문 원문에 **시대별 공출현 임베딩(PPMI → SVD)**을 학습하고, 시대 간 벡터를 비교 가능하게 만든 뒤(Procrustes 정렬 / Temporal Referencing), 개념어가 언제 어떻게 다른 의미를 얻었는지 측정합니다. 예를 들어 `淸`이 '맑다·청렴'에서 '청나라'로 바뀌는 시점을 찾습니다.

> 이 폴더는 보관용입니다(국회 회의록 프로젝트로 전환, 저장소 루트 `README.md` 참고). 로컬 Claude Code 작업자는 저장소 루트의 `CLAUDE.md`(작업 규칙·불변 조건), `docs/HANDOFF.md`(지금까지의 결정과 경위), `docs/OPTIMIZATION.md`(최적화 계획)를 먼저 읽으세요.
> Windows 최초 설정: `powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1`

## 빠른 실행

```bash
pip install -r requirements.txt
python run_all.py --quick          # 약 3분. 축소 예산으로 모든 단계 실행
python run_all.py                  # 전체 실험. 2코어 기준 약 45분
python run_all.py --stages senses,vizprep,figures   # 일부 단계만 실행
python run_all.py --no-weight --tag nw              # 표본틀 가중 없이(ablation) → results_nw/
```

결과는 `results/`(json·npz)와 `figures/`(png)에 저장됩니다.

## 데이터

| 파일 | 내용 |
|---|---|
| `data/sillok_snippets.jsonl.gz` | **기본 테스트 데이터.** 실록 한문 원문 83,936개 문맥, 307만 자, 1392–1863(태조–철종). 문서마다 `king_no, year, pattern, text`가 들어 있음 |
| `tests/2nd_wpa_000.xml` | 국사편찬위원회 공식 XML 형식의 모의 파일. 로더 단위 테스트용 |

**출처.** 국사편찬위원회, 「조선왕조실록 정보_실록원문」(공공데이터포털 15053647, 공공누리 제1유형: 출처 표시). 키워드 문맥 추출은 BowonKwon/Sillok-Metrics(데이터 CC BY 4.0)를 따랐습니다. 고종·순종실록(공공누리 제4유형)의 본문은 쓰지 않았습니다.

**테스트 데이터를 다시 만들기.** 용량 때문에 원자료는 동봉하지 않았습니다. [BowonKwon/Sillok-Metrics](https://github.com/BowonKwon/Sillok-Metrics)의 `data/keyword_hits.csv.gz`와 `data/articles.csv.gz`를 `data/`에 두고 다음을 실행합니다.

```bash
python -c "import sys; sys.path.insert(0,'src'); from corpus import *; save_jsonl(load_snippets('data/keyword_hits.csv.gz','data/articles.csv.gz'),'data/sillok_snippets.jsonl.gz')"
```

**전체 원문으로 돌리기.** 공공데이터포털에서 XML(`2nd_*.xml`, 673개 파일)을 내려받아 폴더에 두고 다음을 실행합니다. 정본만 씁니다(수정·개수·보궐정오실록과 광해군일기 중초본은 같은 시기를 중복하므로 제외). 실제 사용량은 346,035개 기사, 4,131만 자(스니펫의 약 13.5배)입니다.

```bash
python run_all.py --xml-dir path/to/xml_folder
```

공식 XML에서는 인명 태그(`<index type="이름">`)를 그대로 써서 인명을 가리고, 지명 결합 후보는 지명 태그(`<index type="지명">`)로 한 번 더 거릅니다(출현의 30% 이상이 지명 태그의 시작일 때만 결합). 표본틀 가중은 필요 없어 자동으로 1이 됩니다.

## 코드 구성

| 파일 | 역할 |
|---|---|
| `src/corpus.py` | 로더(스니펫·공식 XML), 지명 결합·인명 마스킹 토크나이저, 시대 구분, 표본틀 가중 |
| `../../src/core/embed.py` | 공출현 행렬, PPMI, SVD, **M1** Procrustes 정렬, **M2** Temporal Referencing, **M3** 국소이웃 측도 |
| `../../src/core/baselines.py` | **비교대상 모델**: B0 무작위, B1 빈도 변화, B2 비정렬 SVD, B3 PPMI 원시 문맥벡터 |
| `src/experiments.py` | 변화 점수, 셔플 귀무분포, 합성 의미주입 실험, 변화시점 탐지 |
| `src/gold.py` | **결과를 보기 전에 고정한** 역사 가설(변화어·안정어·의미 축) |
| `src/figures.py` | 보고서 그림 |
| `scripts/profile_pipeline.py` | 단계별 소요 시간 측정 |
| `scripts/check_regression.py` | `--quick` 결과를 `tests/golden_quick/`과 비교(최적화 후 필수) |
| `report/gen_report.js` | `results/`의 수치를 읽어 docx 보고서를 생성(`node report/gen_report.js`, npm `docx` 필요) |
| `run_all.py` | 전체 파이프라인(단계: `eras, gold, senses, synth, scaling, changepoint, vizprep, figures`) |

## 단계별 출력

- `eras` → `neighbours.json`(시대별 최근접 이웃), `discovery.json`(비지도 상위 변화어), `era_scores.npz`, `null_tr.npy`
- `gold` → `gold.json`(사전등록 변화어 vs 안정어 AUC, 시점 일치)
- `senses` → `senses.json`(의미 축 투영 + 80% 부분표본 구간 + 셔플 귀무 구간)
- `synth` → `synthetic.json`(의미를 인위로 주입해 정답을 아는 실험; 방법별 AUC)
- `scaling` → `scaling.json`(데이터 양에 따른 탐지력 곡선)
- `changepoint` → `changepoints.json`(20년 구간 궤적의 최적 분할 연도)

모든 단계는 시드를 고정해 결정론적으로 실행됩니다.
