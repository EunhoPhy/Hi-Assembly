# scripts/ — 국회 회의록 데이터 수집

모든 명령은 **저장소 루트**에서 실행합니다. 폴더 이름의 `p0`, `p1`은 프로젝트 단계(Phase 0, Phase 1)입니다.

## `p0_feasibility/` — Phase 0: 가능성 확인 (완료, 다시 돌릴 필요 없음)

| 스크립트 | 하는 일 |
|---|---|
| `sample_minutes.py OUTDIR N` | 21대 회의록 N개를 무작위로 받아 규모(발언 수·글자 수·개념어 빈도)를 집계 |
| `join_test.py OUTDIR` | 표본의 발언자 이름을 `ALLNAMEMBER` API와 조인해 정당별 셀 크기를 추정 |

결과는 `docs/DATA_SOURCES.md`의 "21대 규모" 절에 정리돼 있습니다.

## `p1_collect/` — Phase 1: 수집 파이프라인

실행 순서대로 정리했습니다. 1–3은 이미 실행해 결과가 `data/api/`에 커밋돼 있으므로, 보통은 4–5만 돌리면 됩니다.

| 순서 | 스크립트 | 입력 → 출력 | API 키 |
|---|---|---|---|
| 1 | `fetch_catalog.py` | 열린국회정보 API 목록 → `data/api/catalog.json` | 필요 |
| 2 | `spec_codes.py` | API 명세서(xlsx)에서 호출 코드 추출 → `data/api/endpoints.json` | 불필요 |
| 3 | `fetch_meetings.py` | 20·21대 회의 목록 → `data/api/meetings.csv` (7,293개) | 필요 |
| 4 | `crawl_minutes.py` | `meetings.csv` → `data/raw/<회의ID>.html.gz` | 불필요 |
| 5 | `parse_minutes.py` | `data/raw/` → `data/speeches.jsonl.gz` (발언 1개 = 1줄) | 불필요 |
| 6 | `fetch_party_events.py` | 한국어 위키백과 의석 변동 표·의원 목록 → `data/member_party_events.csv`, `data/member_elected_party.csv` | 불필요 |
| 7 | `fetch_members.py` | `ALLNAMEMBER` → `data/api/members.csv` (의원×대수) | 처음 한 번 필요(원본은 커밋 안 함) |
| 8 | `fetch_committee_careers.py` | 「역대 국회의원 위원회 경력」·「국회의원 위원회 경력」 → `data/committee_membership.csv` (날짜별 위원회 소속 = 사보임 이력) | 캐시(`data/api/committee_careers_raw.json`)가 없을 때만 |
| 9 | `check_committee_membership.py` | 위 표를 상임위·국감·예결 회의의 실제 발언자와 대조 → `results/committee_membership_check.json` | 불필요 |

`assembly_api.py`는 1·3이 쓰는 API 클라이언트입니다. 키는 환경변수 `OpenAssembly`(또는 `ASSEMBLY_API_KEY`)에서만 읽고 출력하지 않습니다.

### 크롤링

```bash
python scripts/p1_collect/crawl_minutes.py --limit 10      # 시험: 아직 안 받은 회의 10개
python scripts/p1_collect/crawl_minutes.py                 # 전체 (중단 후 재실행하면 이어서 받음)
python scripts/p1_collect/crawl_minutes.py --ids 45039,48055
```
**전체 크롤링은 VS Code 밖에서:** 탐색기에서 `scripts\p1_collect\start_crawl.bat`을 더블클릭하면 별도 PowerShell 창이 열려 실행됩니다
(VS Code·Claude Code를 닫아도 계속 실행). 로그는 `logs\crawl.log`(UTF-8), 중단 후 다시 더블클릭하면 이어받습니다.
중복 실행은 잠금 파일(`data/raw/.crawl.lock`)로 막히고, 실행 중에는 Windows 절전이 해제됩니다. 약 6시간 이상(실측 1,100회의에 1.5시간), 압축 저장 약 5–6 GB(실측 1,100회의 850 MB).

- 요청 간격은 기본 1.5초입니다. 서버 예절을 위해 줄이지 말고, **여러 사람이 동시에 돌리지 마세요.**
- 텍스트 보기가 없는 회의(PDF/HWP만 있는 경우 등)는 `logs/crawl_failed.txt`에 남습니다.

### 파싱

```bash
python scripts/p1_collect/parse_minutes.py                 # 받은 회의 전부
python scripts/p1_collect/parse_minutes.py --ids 42791     # 일부만, 짧은 보고 출력
```

**주의:** `--ids`를 주면 결과가 `data/speeches_sample.jsonl.gz`(커밋된 테스트 데이터)를 **덮어씁니다.**
테스트 데이터를 다시 만들 때는 `--ids 40793,41210,42678,42791,44885,46463,47336,47515,47803`(9개 회의 전부)으로 실행하세요.

출력 필드는 [data/README.md](../data/README.md)를 보세요. 정당 정보는 아직 붙지 않습니다(다음 단계).

### 의원별 당적 변경

```bash
python scripts/p1_collect/fetch_party_events.py            # 캐시(data/api/wiki_raw/)가 있으면 그대로 사용
python scripts/p1_collect/fetch_party_events.py --refresh  # 위키백과 최신 판으로 다시 받기
```
어떤 API도 임기 중 탈당·입당 날짜를 주지 않아서 위키백과의 당적 변동 표를 씁니다. 받은 문서의 판 번호(`source_rev`)를 행마다 적으므로
같은 캐시에서는 항상 같은 결과가 나옵니다. 위키 표의 오류는 `data/member_party_events_fixes.csv`에 사유·출처와 함께 적으면
스크립트가 적용합니다.

**검증.** `tests/test_party_events.py`는 위키 표의 날짜마다 적힌 정당별 의석수를 우리 계산(`src/assembly/parties.py`)으로
다시 세어 맞춰 봅니다. 194일 중 183일이 정확히 일치하고, 나머지 11일은 위키 표 자체의 집계 오류(테스트에 사유와 함께 고정)입니다.

### 발언자 → 의원 → 정당

`src/assembly/parties.py`의 `SpeakerJoin`(발언자 → 의원 코드)과 `PartyResolver.party_on(코드, 대수, 날짜)`(그날 정당).
크롤링 1,287회의(2026-12-07)에서 의원 직위 발언 505,217건 중 99.99%가 연결됨. **분석에는 의원 직위 발언(`is_member_speech`)만
씁니다.** 의원을 겸한 장관의 장관 자격 발언은 정부 발언이므로 제외됩니다.

## `p2_prep/` — Phase 2 준비: 토크나이저

```powershell
python scripts/p2_prep/build_userdict.py        # data/tokenizer_userdict.txt (기관·직위명 NNP 사전) 다시 만들기
python scripts/p2_prep/compare_tokenizers.py    # 후보 5개 비교 → results/tokenizers.json (약 3분)
python scripts/p2_prep/tokenize_corpus.py --workers 12   # 분석 말뭉치 토큰 캐시: 의원 발언 → 발언일 정당·진영 → 마스킹 → Kiwi → data/tokens/ (약 25분, 워커당 0.7 GB)
python scripts/p2_prep/concept_gate.py         # 개념어 관문(Kiwi 토큰 기준, 두 단계) + 무작위 대조어 30개 추출 → results/concept_gate.json
python scripts/p2_prep/inject_smoke.py         # 텍스트 주입 연기 시험: 발언 2만 건에 주입 → R1 편집 비율·R2 복원 → results/text_inject_smoke.json (약 2분)
python scripts/p2_prep/gate_counts.py           # 장 반전 설계 관문: 후보 단어 × 임시 진영 × 교체 전후 화자·용례 수 → results/gate_counts.json (약 3분)
```
Kiwi(`kiwipiepy`)와 비교용 `soynlp`가 필요합니다(`pip install kiwipiepy==0.25.1 soynlp`). 결과와 선택 근거는
`docs/TOKENIZER.md`에 있습니다. 둘 다 `data/speeches.jsonl.gz`를 읽으므로 크롤링이 끝나면 다시 돌립니다.

## `p3_bench/` — 합성 주입 벤치마크 (P1)

사용법과 파일 설명은 [p3_bench/README.md](p3_bench/README.md)에 있습니다. 설계는 `docs/LM_COMPARISON.md` 3절(3.6절이 구현하면서 정한 것)입니다.

## `p4_real/` — 실제 개념어 분석 (P2 장 반전)

사용법과 파일 설명은 [p4_real/README.md](p4_real/README.md)에 있습니다. 구현 세부는 `docs/ANALYSIS_PLAN.md` 6.1절입니다. F2 검정은 한 번만 실행합니다.
