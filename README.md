# 국회 회의록에서 정당 진영별 개념어 의미 분열 측정

중앙대학교 머신러닝 실습 조별 프로젝트입니다. 20·21대 국회(2016–2024) 회의록 발언에 시기별 단어 임베딩을 학습해,
같은 개념어(`공정`, `자유`, `복지`, `안보` 등)를 진영마다 다른 뜻으로 쓰는지, 그렇다면 언제부터 갈라졌는지 측정합니다.

> 이 저장소에는 프로젝트가 **두 개** 있습니다. 지금 작업하는 것은 **국회 회의록 프로젝트**(저장소 루트)이고,
> 이전 주제였던 **조선왕조실록 의미 변천 v0**는 `archive/sillok_v0/`에 보관돼 있습니다. 두 프로젝트는 임베딩 엔진 `src/core/`를 함께 씁니다.

## 저장소 지도

| 경로 | 프로젝트 | 내용 | 안내 |
|---|---|---|---|
| `scripts/p0_feasibility/` | 국회 | Phase 0: 회의록 표본 60개로 규모·정당 조인 가능성 확인 | [scripts/README.md](scripts/README.md) |
| `scripts/p1_collect/` | 국회 | Phase 1: 회의 목록(Open API) → 회의록 크롤링 → 발언 단위 파싱 | [scripts/README.md](scripts/README.md) |
| `scripts/p2_prep/` | 국회 | Phase 2 준비: 토크나이저 비교, 기관명 사용자 사전 생성, 토큰 캐시, 개념어 관문 | [scripts/README.md](scripts/README.md) |
| `scripts/p3_bench/` | 국회 | 합성 주입 벤치마크(P1): 주입 말뭉치 생성·점검, 계수 모델 채점, L1(도메인 적응 RoBERTa) 학습·채점 | [scripts/p3_bench/README.md](scripts/p3_bench/README.md) |
| `data/` | 국회 | 회의 목록, API 카탈로그, 발언 표본(테스트 데이터) | [data/README.md](data/README.md) |
| `docs/DATA_SOURCES.md` | 국회 | 데이터 출처 조사 결과, 이용 조건, 규모 추정 | |
| `docs/api_specs/` | 국회 | 열린국회정보 Open API 명세서(xls) | |
| `docs/MASKING.md` | 국회 | 정당명·여야 표현 마스킹 규칙과 판단 근거 | |
| `docs/TOKENIZER.md` | 국회 | 토크나이저 비교 결과와 선택 근거, 개념군 규칙의 근거 | |
| `docs/ANALYSIS_PLAN.md` | 국회 | **분석 계획**(2026-12-14): 자료 범위, 진영, 개념어와 두 단계 관문, 사건 날짜, 측정, 가설 P1–P4와 판정 기준, 이징 모형 비교(잠정). 고정 항목은 F2 한 번 시험·벤치마크 시드 분리·가설 선기록 | |
| `docs/COMPARISON_MODELS.md` | 국회 | 비교 모델 후보 전체(B0–B4, M1–M3, L1/L2, 교체 교차 분류기, 이징 모델 비교, 쓰지 않은 후보와 이유)와 참고문헌 모음 | |
| `docs/LM_COMPARISON.md` | 국회 | 언어모델 비교 모델(L1 도메인 적응 인코더, L2 선택) 설계, 텍스트 수준 합성 주입, 계산 자원 | |
| `docs/GATE_COUNTS.md` | 국회 | 장 반전 설계 관문 집계 결과: 후보 개념어별 진영 × 정권 교체 전후 화자·용례 수, '공정' 2019 사건 연구, 거울 사건 후보 | |
| `docs/PHYSICS_PRIMER.md` | 국회 | 비전공자용 물리 입문: 두 진영 이징 모델, 문턱·대칭 깨짐·히스테리시스 유도, 역문제 = 로지스틱 회귀 | |
| `docs/physics_primer/` | 국회 | 입문서 그림(`make_figures.py`)과 팀 발표 자료(`물리_입문_발표.pptx`, `build_deck.js`) | |
| `results/` | 국회 | 실험 결과 JSON(`tokenizers.json` 등) | [results/README.md](results/README.md) |
| `src/core/` | 공용 | PPMI → SVD 임베딩, 시기 정렬, 비교 모델(B0–B3), 합성 주입 검증(`synthetic.py`) | [src/core/README.md](src/core/README.md) |
| `src/assembly/` | 국회 | 분석 계획 상수(`plan.py`), 토큰 캐시 읽기(`tokcache.py`), 정당명 마스킹(`masking.py`), 위원회 계보(`committees.py`), 발언자→의원→날짜별 정당(`parties.py`), 토크나이저(`tokenizer.py`), LM 벤치마크용 텍스트 수준 합성 주입(`text_inject.py`), 벤치마크 말뭉치 읽기(`bench.py`), L1 출현 임베딩·PRT/APD(`lm_embed.py`) | 각 파일 머리 주석 |
| `tests/` | 국회 | 단위 테스트(`python -m pytest tests -q`) | |
| `report/sections/` | 국회 | 보고서 원고 절(마크다운). docx 생성기가 가져다 씀 | |
| `archive/sillok_v0/` | 실록(보관) | 실록 v0 코드·결과·보고서 | [archive/README.md](archive/README.md) |
| `연구 방향 재검토 - 장 반전과 사건 대칭.md` | 국회 | 원 설계(SSB·임계지수) 비판과 대안: 정권 교체 장 반전 실험, 사건 대칭 검정 | |
| `CLAUDE.md` | 공용 | Claude Code용 작업 규칙(사람이 읽어도 됨) | |

처음 보는 팀원은 이 README → `docs/DATA_SOURCES.md` → `scripts/README.md` 순서로 읽으면 됩니다.

## 진행 상황

- [x] Phase 0: 데이터 경로 조사. 국회회의록시스템 HTML에 발언이 이미 분절돼 있고, 발언자 → 정당 조인이 99.6% 성공함
- [x] Phase 1: 20·21대 회의 목록 7,293개 확보(`data/api/meetings.csv`), 크롤러·파서 완성(회의 유형별 9개로 검증)
- [ ] 전체 크롤링 (1회의당 1.5초 이상 간격, 약 3시간 이상)
- [x] 정당명 마스킹 모듈 + 단위 테스트 (`src/assembly/masking.py`)
- [x] 위원회 계보표 `data/committee_lineage.csv` (7,293회의 전부 층위에 배정됨)
- [x] 정당 계보표 `data/party_lineage.csv` (진영 `camp`·`camp_wide` 열은 2026-12-14 분석 계획대로 채움; 날짜는 2026-12-07 언론·위키백과로 확인, `verified` 열 참고)
- [x] 합성 주입 검증 틀을 공용 엔진으로 이식 (`src/core/synthetic.py`, 양성·음성 대조)
- [x] 보고서 절 "LLM을 택하지 않은 이유" (`report/sections/why_not_llm.md`)
- [x] 의원별 당적 변경표 `data/member_party_events.csv` (459건, 한국어 위키백과 의석 변동 표에서 파싱)
- [x] 발언자 → 의원 → 날짜별 정당 조인 (`src/assembly/parties.py`; 의원 발언 99.99% 연결, 위키 의석수와 194일 중 183일 일치)
- [x] 날짜별 위원회 소속(사보임 이력) `data/committee_membership.csv` (열린국회정보 위원회 경력 API; 위원·위원장 역할 발언의 99.97%와 일치)
- [x] 토크나이저 선택: Kiwi 내용어 + 접두사 결합 + 기관명 사용자 사전 (`src/assembly/tokenizer.py`, 근거 `docs/TOKENIZER.md`)
- [x] 분석 계획: 진영(주요 두 계열 + 민감도), 개념군(합치지 않음), 개념어 후보·두 단계 관문(분석 대상 23개, 핵심 18개), 사건 날짜, 가설 P1–P4 (`docs/ANALYSIS_PLAN.md`)
- [x] 합성 벤치마크(P1): 계수 모델 B0–B4·M1–M3과 L1·L1-base, 대조군 C1–C4, 개발 시드 0 + 시험 시드 1–3 (`scripts/p3_bench/`, `docs/LM_COMPARISON.md` 3.6절).
  시험 시드 주 영역 양성 대 C1: L1 0.766, M2 0.630(DeLong p = 0.0011), 특이도 모두 ≥ 0.6 → **실제 분석의 측정 장치는 L1**, M2는 비교 모델(4절)
- [ ] 이징 모형 비교와 의안 단위 분석: 잠정, 남은 자원에 따라 범위 결정 (`docs/ANALYSIS_PLAN.md` 8절)
- [x] 텍스트 수준 합성 주입 + 단위 테스트 (`src/assembly/text_inject.py`; 표본에서 R2 복원 100%, 조사 불일치 0. R1은 편집 비율 대신 손대지 않은 단어의 부수 손실로 판정(통과), `docs/LM_COMPARISON.md` 3.3절)
- [x] 언어모델 비교 모델 L1(도메인 적응 klue/roberta-base) (설계·결과 `docs/LM_COMPARISON.md`). L2는 선택
- [ ] 진영×시기 임베딩 → 비교 모델 대비 검증 → 보고서 생성기

## 설치

Python 3.12 기준입니다.

```bash
pip install -r requirements.txt      # numpy, scipy, scikit-learn, matplotlib
# (선택) 언어모델 비교만: 별도 환경에 CUDA판 torch + requirements-lm.txt (파일 머리 주석 참고)
```

수집 스크립트(`scripts/`)는 표준 라이브러리만 씁니다. Windows에서는 한글 로그가 깨지지 않도록 `PYTHONUTF8=1`을 설정하세요.

**API 키.** 회의 목록을 다시 받을 때만 필요합니다(크롤링·파싱에는 필요 없음). [열린국회정보](https://open.assembly.go.kr)에서
인증키를 발급받아 환경변수 `OpenAssembly`(또는 `ASSEMBLY_API_KEY`)에 넣으세요. **키를 코드·파일·커밋에 적지 마세요.**

## 테스트

```bash
python -m pytest tests -q        # 마스킹·위원회 계보·정당 계보·합성 주입 (수 초)
```

## 빠른 실행

```bash
# 저장소 루트에서
python scripts/p1_collect/crawl_minutes.py --limit 10    # 회의록 10개 내려받기 → data/raw/
python scripts/p1_collect/parse_minutes.py               # → data/speeches.jsonl.gz
```

크롤러는 중단 후 다시 실행해도 이미 받은 회의를 건너뜁니다. 전체 크롤링은 시간이 오래 걸리므로 한 사람만 돌리고 결과를 공유합니다.

## 팀 규칙

- **중립성.** 보고서·코드 주석에서 정당이나 정치인을 평가하는 표현을 쓰지 않습니다. 진영 구분(범보수/범진보/제3지대)과 경계 정당 처리는 팀 합의 사항입니다.
- **학습/시험 분리.** 2017년 교체로 설정과 방향을 정하고 2022년 교체로 한 번만 시험합니다. 벤치마크도 개발 시드와 시험 시드를 나눕니다. 그 밖의 분석은 탐색으로 표시합니다.
- **정당명 마스킹.** 정당명에 개념어가 들어 있으므로(더불어**민주**당, **국민**의힘 등) 분석 전에 정당명·여당/야당 표현을 가립니다.
- **커밋하지 않는 것.** `data/raw/`, `data/speeches.jsonl.gz`, `logs/`, `.env` (이미 `.gitignore`에 있음). 큰 데이터는 따로 공유합니다.
- **`src/core/`를 고치면** `archive/sillok_v0`의 회귀 테스트를 통과해야 합니다([src/core/README.md](src/core/README.md)).
- 과제 규정상 생성형 AI API(openai/anthropic 등)를 분석에 쓰지 않습니다.

## 데이터 출처

국회사무처 국회회의록시스템(record.assembly.go.kr), 열린국회정보(open.assembly.go.kr). 공공누리 제1유형(출처 표시).
국회에서 공개적으로 한 진술은 저작권법 제24조에 따라 이용할 수 있습니다. 자세한 내용은 `docs/DATA_SOURCES.md`를 보세요.
