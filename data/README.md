# data/ — 국회 회의록 프로젝트 데이터

실록 프로젝트 데이터는 여기가 아니라 `archive/sillok_v0/data/`에 있습니다.

## 저장소에 들어 있는 것

| 파일 | 내용 | 만든 스크립트 |
|---|---|---|
| `speeches_sample.jsonl.gz` | **테스트 데이터.** 검증용 9개 회의(회의 유형별)의 발언 7,235건 (회의 ID는 `scripts/README.md`) | `parse_minutes.py --ids …` |
| `api/meetings.csv` | 20·21대 회의 목록 7,293개. `CONFER_NUM`이 크롤링 ID | `fetch_meetings.py` |
| `committee_lineage.csv` | 상임위 계보표. 이름이 바뀐 위원회(미방→과방, 안행→행안, 산업→산자, 교문→교육·문체)를 하나의 분석 층위(`stratum`)로 묶음. 소위·특위는 `src/assembly/committees.py`가 규칙으로 처리 | 수작업 (날짜 근거: 국회법 법률 제14840호·제15713호 제37조, 회의 날짜) |
| `party_lineage.csv` | 정당 계보표(정당 1개 = 1행): 창당·종료일, 합당·개명 후계, 위성정당의 모정당, 약칭. **진영:** `camp`(본 분석: `con` 보수 계열, `dem` 민주 계열, `other` 제외), `camp_wide`(민감도: `con`/`pro`/`third`/`none`). 2026-12-14 분석 계획(`docs/ANALYSIS_PLAN.md` 2절). `verified`: `news` 언론 보도로 확인, `wiki` 위키백과만, `month` 월까지만 확인, `conflict` 자료끼리 날짜가 다름(`note`에 양쪽 기재) | 수작업 |
| `api/catalog.json`, `api/catalog_filtered.txt` | 열린국회정보 Open API 목록 | `fetch_catalog.py` |
| `api/endpoints.json`, `api/endpoints.txt` | 회의록·의원 관련 API의 호출 코드와 필드 | `spec_codes.py` |

| `api/members.csv` | 20·21대 의원 642명×대수(20대 320, 21대 322): 의원 코드(`naas_cd` = 회의록 사진 파일명), 이름, 한자 이름, 선거구, API 정당(`party_plpt`, 참고용) | `fetch_members.py` (열린국회정보 `ALLNAMEMBER`; 연락처 필드 제외) |
| `committee_membership.csv` | 20·21대 의원의 **날짜별 위원회 소속**(사보임 이력) 4,383행(20대 2,367, 21대 2,016; 의원 320·322명 전원): 의원 코드, 이름, 대수, 위원회명("제NN대" 접두 제거), 시작·종료일(포함). 상임위·특위·예결 모두 포함, 소위원회 구성은 없음. 회의록 대조 결과 `docs/DATA_SOURCES.md` | `scripts/p1_collect/fetch_committee_careers.py` (열린국회정보 `nqbeopthavwwfbekw` + `nyzrglyvagmrypezq`; 원본 `api/committee_careers_raw.json`) |
| `member_elected_party.csv` | 의원별 **당선 시 정당** 642명 (위키백과 「제20/21대 국회의원 목록」). API의 `PLPT_NM`은 나중 정당일 때가 있어 이 표를 출발점으로 씀 | `fetch_party_events.py` |
| `member_party_events_fixes.csv` | 위키 변동표의 손 정정(현재 1건: 민형배 복당 2022-04-26 → 2023-04-26). 행마다 사유·출처 | 수작업 |
| `member_party_events.csv` | 20·21대 의원 당적 변동 459건(개인 탈당·입당·제명 342, 의석 획득 42, 의석 상실 55, 정당 단위 합당·개명 20). 날짜·이름·위키 문서명(동명이인 구분)·이전→이후 정당·사유 | `fetch_party_events.py` (출처: 한국어 위키백과, CC BY-SA 4.0, 판 번호 `source_rev`) |
| `tokens/` (커밋 안 함) | 분석 말뭉치 토큰 캐시: `speeches.jsonl.gz`(발언별 메타 + 문장별 토큰), `meta.csv.gz`, `vocab.tsv`, `ids.npy`·`offsets.npy`(int32 id, 문장 뒤 −1 세 개) | `scripts/p2_prep/tokenize_corpus.py` |
| `bench/` (커밋 안 함) | 합성 주입 벤치마크 말뭉치: `shared/`(명사 통계, 기증어용 PPMI–SVD 공간), `seed{S}/`(역할, 주입 보고, 고친 B의 id 배열, 고친 발언 텍스트) | `scripts/p3_bench/build_corpus.py` |
| `lm/` (커밋 안 함) | L1: 시드별 DAPT 가중치 `seed{S}/dapt/`, 출현 임베딩 캐시 `seed{S}/emb_{dapt,base}.npz`(fp16) | `scripts/p3_bench/lm_dapt.py`, `lm_score.py` |
| `tokenizer_userdict.txt` | 토크나이저가 한 토큰으로 묶는 기관·직위명 453개(`보건복지부`, `공정거래위원회`, `서울시장` …). 없으면 Kiwi가 `보건/복지/부`로 쪼개 개념어 빈도에 섞임 | `scripts/p2_prep/build_userdict.py` (발언자 직위에서 20회 이상 + 광역시장) |
| `api/wiki_raw/` | 위 표의 원본 위키 문서(판 고정 캐시) | `fetch_party_events.py` |

## 저장소에 없는 것 (각자 생성하거나 따로 공유)

| 경로 | 내용 | 크기 |
|---|---|---|
| `raw/<CONFER_NUM>.html.gz` | 회의록 원문 HTML. 2026-12-07 크롤링 완료: 7,293개 중 7,278개(15개는 서버가 HTTP 400을 돌려줌, 목록 `logs/crawl_failed.txt`: 20대 본회의 9·상임위 3·국정조사 1·특위 1, 21대 상임위 1) | 압축 664 MB(풀면 5.4 GB) |
| `speeches.jsonl.gz` | 전체 파싱 결과: 발언 4,510,954건, 529M자. 그중 의원 역할 발언 2,685,893건(350M자), 정당 조인 99.98% | 446 MB |
| `api/meetings_raw/`, `api/specs/` | API 원시 응답 캐시, 명세서 xlsx | 약 126 MB |

## 발언 레코드 형식 (`speeches*.jsonl.gz`, 한 줄에 JSON 하나)

| 필드 | 뜻 |
|---|---|
| `conf` | 회의 ID (`CONFER_NUM`) |
| `dae`, `date`, `kind`, `comm` | 대수, 회의 날짜, 회의 종류(상임위원회·국정감사 등), 위원회 이름 |
| `seq` | 회의 안에서 발언 순서 |
| `mem_id`, `name`, `pos` | 회의록 안 발언자 ID, 이름(한자일 수 있음), 직위(위원·위원장·장관 등) |
| `photo` | 의원 코드(= `ALLNAMEMBER`의 `NAAS_CD`). 사진 파일명이 코드가 아니면 `null` → 이름+대수로 조인 |
| `cls` | 발언 블록의 CSS 클래스 |
| `text` | 공백을 정리한 발언 본문 |

정당은 들어 있지 않습니다. 회의록 원문에 정당이 없고 API도 날짜별 당적을 주지 않으므로, 의원별 당적 변경 이벤트표
`member_party_events.csv`와 정당 계보표 `party_lineage.csv`를 조인해 날짜별 당적을 붙일 예정입니다(`docs/DATA_SOURCES.md`).

## 출처·이용 조건

국회사무처 국회회의록시스템, 열린국회정보. 공공누리 제1유형(출처 표시). 국회에서 공개적으로 한 진술은 저작권법 제24조에 따라
이용할 수 있습니다. 출처 표기: "국회사무처 국회회의록시스템, 공공누리 제1유형".
