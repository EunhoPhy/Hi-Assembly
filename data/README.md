# data/ — 국회 회의록 프로젝트 데이터

실록 프로젝트 데이터는 여기가 아니라 `archive/sillok_v0/data/`에 있습니다.

## 저장소에 들어 있는 것

| 파일 | 내용 | 만든 스크립트 |
|---|---|---|
| `speeches_sample.jsonl.gz` | **테스트 데이터.** 검증용 9개 회의(회의 유형별)의 발언 7,235건 (회의 ID는 `scripts/README.md`) | `parse_minutes.py --ids …` |
| `api/meetings.csv` | 20·21대 회의 목록 7,293개. `CONFER_NUM`이 크롤링 ID | `fetch_meetings.py` |
| `api/catalog.json`, `api/catalog_filtered.txt` | 열린국회정보 Open API 목록 | `fetch_catalog.py` |
| `api/endpoints.json`, `api/endpoints.txt` | 회의록·의원 관련 API의 호출 코드와 필드 | `spec_codes.py` |

## 저장소에 없는 것 (각자 생성하거나 따로 공유)

| 경로 | 내용 | 크기 |
|---|---|---|
| `raw/<CONFER_NUM>.html.gz` | 회의록 원문 HTML | 전체 약 1 GB 예상(회의당 약 120 KB) |
| `speeches.jsonl.gz` | 전체 파싱 결과 | |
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

정당은 들어 있지 않습니다. 회의록 원문에 정당이 없고 API도 날짜별 당적을 주지 않으므로, 의원별 당적 변경표
`party_lineage.csv`를 따로 만들어 조인할 예정입니다(`docs/DATA_SOURCES.md`).

## 출처·이용 조건

국회사무처 국회회의록시스템, 열린국회정보. 공공누리 제1유형(출처 표시). 국회에서 공개적으로 한 진술은 저작권법 제24조에 따라
이용할 수 있습니다. 출처 표기: "국회사무처 국회회의록시스템, 공공누리 제1유형".
