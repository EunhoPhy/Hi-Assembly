# 인수인계: 클라우드 세션(2026-11-30) → 로컬 Claude Code

## 1. 작업 원 경로 (클라우드 작업공간, Linux)
| 클라우드 경로 | 내용 | 이식 위치 |
|---|---|---|
| `/home/claude/sillok_semshift/` | 프로젝트 본체(코드·데이터·결과·그림·보고서) | `C:\InML\Sillok\` (루트) |
| `/home/claude/sillok_semshift/data/keyword_hits.csv.gz`, `articles.csv.gz` | 원자료(Sillok-Metrics에서 받음) | `data\` |
| `/home/claude/sillok_semshift_v0.zip` | 1차 제출용 압축본 | `deliverables\` |
| `/home/claude/보고서_실록_의미변천_v0.docx` | 보고서 | `report\`, `deliverables\` |
| `/home/claude/ext/` (458MB) | 탐색용으로 클론한 외부 저장소들 | **이식 안 함**(아래 §3의 URL로 재현 가능) |
| `/tmp/clean/` | `--quick` 재현성 검증용 깨끗한 복사본 | 결과만 `tests\golden_quick\`로 보존 |

## 2. 무엇을 했고, 왜 그렇게 했나 (시간순)
1. **데이터 확보.** 작업 환경에서는 GitHub과 패키지 저장소만 접속됐습니다. 공공데이터포털·국편 사이트·HuggingFace·Google Drive는 막혀 있었습니다.
   - HUE(haneul-yoo/HUE)의 왕대 라벨 데이터는 Google Drive에 있어 받을 수 없었습니다.
   - tsarkr/sillok에는 XML 파서만 있고 원문은 커밋돼 있지 않았습니다.
   - BowonKwon/Sillok-Metrics의 `keyword_hits.csv.gz`(14개 키워드 주변 한문 문맥, 태조–철종)를 채택했습니다. 수정실록 중복을 제거하고 문맥 포함관계로 중복을 없앤 결과 83,936개 문맥, 307만 자입니다(`load_snippets`).
2. **첫 시도(smoke)에서 드러난 문제와 대응.**
   - 淸의 다수 용례가 지명(忠淸道, 淸州)이었습니다 → 행정 접미사 통계 기반 지명 결합(`Tokenizer`, 111개).
   - 비지도 상위 변화어를 인명 글자(彦·吉·恒…)가 점령했습니다 → 성씨 + 이름을 〈人〉로 마스킹. 金은 後金(후금) 보호를 위해 제외했습니다.
   - 시대마다 키워드 구성이 크게 달라(노비 33%→4%) 안정어까지 '변한' 것처럼 나왔습니다 → `frame_weights`(중요도 가중).
   - 셔플 z-점수로 순위를 매기니 고빈도 안정어가 상위로 왔습니다(실제 장르 변화가 작은 잡음 대비 거대 z로 보임) → 순위는 원시 거리 또는 (거리 − 귀무 평균), z는 유의성 판정에만 씁니다.
   - 복원추출 부트스트랩은 PPMI를 편향시켰습니다(관측값이 CI 밖으로 나감) → 80% 비복원 부분표본.
3. **핵심 발견.** 단어 벡터 전체의 이동량은 소수 의미의 출현(淸의 청나라 의미)을 희석해 잡지 못합니다. 반면 가설 방향의 **의미 축 투영 + 셔플 귀무 구간**은 잡습니다. 따라서 본 프로젝트의 기여 방향은 이쪽입니다.
4. **사전등록.** `src/gold.py`의 CHANGED/STABLE은 결과를 보기 전에 작성했습니다(服의 예상 시대만 작성 직후, 결과 보기 전에 E4>E5 → E3>E4로 수정). SENSE_AXES 중 淸은 이웃 목록을 본 뒤 정했으므로 탐색적 결과로 보고했고, 倭·黨·錢·邪는 투영을 보기 전에 고정했습니다.
5. **변화시점 강도 AUC(0.83, 빈도 통제)**는 사후 추가 분석입니다. 보고서에 그렇게 밝혀 두었습니다.

## 3. 외부 자료와 라이선스
- 국사편찬위원회 「조선왕조실록 정보_실록원문」, 공공데이터포털 15053647, 공공누리 제1유형(출처 표시). 고종·순종실록은 제4유형이라 본문을 쓰지 않습니다.
- https://github.com/BowonKwon/Sillok-Metrics — `data/keyword_hits.csv.gz`, `data/articles.csv.gz` (파생 데이터 CC BY 4.0)
- 참고만 함(코드 복사 없음): https://github.com/tsarkr/sillok (XML 구조 파악), https://github.com/haneul-yoo/HUE (왕대 라벨 데이터, Google Drive 배포)
- 공식 XML 구조: 기사 = `biblioData[@type="T"]`, 연도 = `dateOccured[@type="서기"]`, 본문 = `text/content/paragraph`, 사론 = `postScript`(제외), 인명 = `index[@type="이름"]`.

## 4. 환경 차이 (Linux → Windows)
- `python3` → `python`. 콘솔 인코딩 때문에 `PYTHONUTF8=1`을 권장합니다(`setup_windows.ps1`이 설정).
- 그림 폰트: 클라우드에서는 Noto Sans CJK를 썼고, Windows에서는 맑은 고딕으로 대체되도록 `src/figures.py`를 수정했습니다. 그림 모양이 미세하게 다를 수 있습니다.
- 보고서 생성: `report\`에서 `npm install` 후 `node gen_report.js`. Node 18+ 필요.
- 수치 결과는 BLAS 구현에 따라 SVD 부호·반올림이 다를 수 있습니다. `check_regression.py`가 허용오차로 비교하며, 실패하면 먼저 이것을 의심하세요.

## 5. 아직 안 한 것
- 실제 공식 XML로 로더를 검증하지 않았습니다(모의 파일만 검증).
- 최적화: `docs/OPTIMIZATION.md`에 계획과 실측 프로파일만 있습니다.
- 보고서 양식: 과목 공식 양식이 나오면 `report/gen_report.js`의 절 구성을 맞춰야 합니다.
