# NEXT_SESSION — 전체 XML 전환 작업 이어하기 (2026-12-02 기준)

## 지금까지 한 것
1. `.\setup_windows.ps1` 실행 완료 (`.venv`, numpy 2.5.5 / scipy 1.18.1 / sklearn 1.9.1 / matplotlib 3.11.2, PYTHONUTF8=1, report npm install).
   - smoke run(`results_setup/`) 회귀검사: 7개 중 6 PASS, **`era distances` FAIL (max|Δ|=0.861)**.
   - 원인: 거의 전부 B2 `unaligned_*` (정렬 안 한 SVD는 BLAS 빌드마다 기저가 달라 단어별 거리 재현 불가) + `procrustes`에서 저빈도 글자 詹 하나 (E2·E3 빈도 0, E6 가중빈도 1.7).
     TR/PPMI/freq는 1e-14 이내 일치. 과학적 결과 영향 없음.
   - 참고: setup 스크립트는 검사 실패에도 exit 0 (`$ErrorActionPreference`는 네이티브 exit code를 못 잡음).
2. 공식 XML을 `C:\InML\Sillok\Sillok\dataset\xml\`에 둠 (`2nd_*.xml` 673개 + history.dtd, ~814MB). 고종·순종(wz*) 파일은 원래 없음.
3. **`src/corpus.py` XML 로더 수정** (snippet 경로는 손대지 않음 → `--quick` golden 영향 없음):
   - `CODE_KING`: 파일 코드 → king_no (기존: 연도로 추정 → 즉위년 오배정, 1863 철종 기사 탈락).
   - `NON_MAIN = {wnb, woa, wrb, wsb, wtb, wzc}` 기본 제외 (`main_only=False`로 포함). snippet 메타데이터 `is_main`과 동일 기준. 특히 woa(광해군 중초본)≈wob(정초본) 중복.
   - 주석 `악보` 제외 (黃淸 등 음명이 淸 오염), proofreading `광해군일기중초본_산삭(내수정)` 제외, `(誤)〔正〕` → 正.
   - 검증: 정본 기사 수가 `data/articles.csv.gz`(is_main) 와 일치 (wia −2, wka −3: 빈 본문으로 추정). 346,035 docs, 41.3M 자, 연도 없는 문서 1,680 (세종 오례·지리지, 태조 총서; 20년 bin에서만 빠짐). 로딩 ~85초.
   - 참고 사실: 청나라 淸은 `<index type="지명">` (淸 1,875 / 淸國 706 / 淸人 547) → 인명 마스킹에 안 지워짐. `이름` 태그 안 淸은 대부분 인명(淸正=가토 기요마사 1,134 등).
   - 문서의 "6,770만 자 / 22배"는 비정본 포함 수치로 보임. 정본만 41.3M ≈ snippet의 13.5배 → README/CLAUDE.md/보고서 수치 고쳐야 함.
4. 전체 XML `--quick` 실행 완료: `python run_all.py --quick --xml-dir C:\InML\Sillok\Sillok\dataset\xml --tag xmlq`
   → `results_xmlq/`, `figures_xmlq/`, 로그 `logs/xmlq_run.log`. 약 26분, exit 0.

## XML quick 예비 결과 (n_perm=8, 반복 5 — 최종 아님)
| 항목 | v0 snippet | XML quick |
|---|---|---|
| 합성 AUC p=0.35 | TR 0.799 | TR 0.817, M1 0.813, B3 0.735, B1 0.544 |
| 합성 AUC p=0.1 | TR 최고 | M1 0.624 > TR 0.608 (← "TR이 모든 p에서 최고" 재확인 필요) |
| gold AUC (사전등록 변화 vs 안정) | — | **freq B1 0.904** > TR 0.833 > M1 0.854 |
| change-point AUC (빈도 회귀 후) | 0.83 | 0.64 |
| 淸 국가 축 E1–E6 | .16 .13 .18 **.44** .37 .13 | .11 .08 .10 **.29** .24 .11 |
| 倭 교린 축 | E4 정점 | .32 .33 .24 .46 .54 .52 (계속 상승) |
| 黨 붕당 축 | E5 정점 | .39 .48 .59 **.69** .64 .50 (E4 정점) |

## 남은 결정 / 할 일 (우선순위)
1. **[결정 필요] 토크나이저 지명 결합**: 전체 말뭉치에서 merges 806개 (snippet 111). `Tokenizer.fit`의 `min_count=5`가 너무 낮아
   國義·前義·下王·上松·太宰 같은 비지명 쌍이 결합됨. 권장: XML에서는 `<index type="지명">` 태그로 결합 대상을 정하기
   (로더가 지명 span을 표시 → Tokenizer가 사용). 대안: min_count/ratio 상향. 바꾼 뒤 `--quick --xml-dir ... --tag xmlq2`로 재확인.
2. **[승인 대기] `scripts/check_regression.py`**: era distances 비교에서 `unaligned_*` 키 제외 + 어느 시대든 가중빈도 < 5인 단어 마스크.
   `tests/golden_quick`은 그대로 둠. (setup 스크립트에 `if ($LASTEXITCODE) { throw }` 추가도 고려.)
3. 전체 실행: `python run_all.py --xml-dir C:\InML\Sillok\Sillok\dataset\xml --tag full` — 예상 4–5시간, 백그라운드로.
   (`docs/OPTIMIZATION.md` 최적화를 먼저 하면 단축 가능; 최적화 후 반드시 check_regression.)
4. 보고서: `report/gen_report.js`를 XML 결과로 재생성. 서술 수정: 말뭉치 규모(41.3M, 13.5×), 정본만 사용·판본 제외 이유,
   B1이 사전등록 판별에서 최고인 점, change-point 약화, 黨/倭 시기 변화. `src/gold.py`는 수정 금지(사전등록).
5. CLAUDE.md "Key v0 numbers"/"Next steps"를 XML 결과로 갱신.

## 재현용 임시 스크립트
세션 scratchpad에 있었음(재부팅 시 소실): inventory*.py(태그/판본 집계), validate.py(로더 검증). 필요하면 다시 작성:
로더 검증 = `load_official_xml(dir)` 후 코드별 기사 수를 `data/articles.csv.gz`의 `is_main=="True"`, king_no≤25 집계와 비교.

---
# 세션 2 진행 (2026-12-02)

## 끝낸 것
1. **토크나이저 지명 결합 → 지명 태그 필터 채택** (`src/corpus.py`). XML 로더가 문서마다 `places`(`<index type="지명">` 내용)를 붙이고,
   `Tokenizer.fit`은 기존 통계 규칙 후보 중 *출현의 ≥30%가 지명 태그의 시작*인 쌍만 결합(`Tokenizer.PLACE_SHARE`). snippet 경로는 태그가 없어 그대로.
   - 태그 비율은 양봉형(≈0 vs ≈1): 중간값 0, 0.2–0.5 사이 10여 개뿐. merges 806 → **313**.
   - 제거된 오결합 예: **中樞(9,127회, 中樞+府)**, 判X/前X/任X(判+義州 등), 國義, 太宰, 下王. 유지: 淸州 義州 濟州 光州 對州 …; 淸國은 원래부터 미결합.
   - snippet `--quick`(results_tokchk) golden 대비 8/8 PASS.
2. **check_regression 수정 적용**: era distances에서 `unaligned_*` 제외 + 어느 시대든 가중빈도<5 단어 마스크, `era counts` 정확 비교 추가.
   setup 스크립트에 `$LASTEXITCODE` 검사 추가. results_setup / results_tokchk 모두 8/8 PASS.
3. 말뭉치 규모 수치 수정(41.3M, 13.5×): README, CLAUDE.md, corpus.py/run_all.py docstring, OPTIMIZATION.md, figures.py(fig_scaling 점선 41,310,719).
   **report/gen_report.js는 아직** (XML 결과로 재작성할 때 같이).
4. **synth 샤딩**: `run_all.py --stages synth --synth-shard K/N` → `synthetic.shardKofN.json`, `--stages synthmerge`로 정규 순서 병합.
   각 trial이 (band,p,seed)로 시드되므로 결과 동일(snippet에서 비샤딩 실행과 일치 확인; B2 unaligned만 golden과 다름 = 기존 BLAS 문제).
5. `scripts/run_full_parallel.ps1 -XmlDir ...` : 4 프로세스(eras/gold/changepoint/vizprep/scaling/senses + synth 3샤드, ~24GB RAM) → synthmerge,figures.
   로그 `logs/full_*.log`, 결과 `results_full/`, `figures_full/`.

## xmlq2 (새 토크나이저, quick) vs xmlq
- 의미 축·gold·change-point: 거의 동일 (淸 국가축 E4 .29, gold B1 .904 > M1 .851 > TR .838, cp resid AUC .641).
- 합성 AUC(1 seed): p=.35 TR .817→**.732**, M1 .813→.707, B3 .735→**.773**; p=.1 TR .608→.507. 어휘가 바뀌어 표적 100자 추출이 달라진 탓일 수 있음(1 seed).
  → full(5 seeds)에서 TR>B3가 유지되는지 확인 필요. 유지 안 되면 보고서의 "TR 최고" 서술 수정.

## 새로 발견한 문제 (결정 필요)
**지명 미결합(under-merge)**: 접미사 규칙은 淸風·釜山 같은 지명을 못 잡음. 지명 태그 기준(태그 비율≥.5, ≥20회)으로 보면 대상 글자 중
山 47.5%, 河 44.7%, 江 40.2%, 東 23.3%, 淸 19%(淸國/淸人 포함; 순수 지명 淸風·淸道·淸安·淸川·淸河만 ≈6.6%), 倭 41.9%(倭人·倭賊·倭奴 = 개념 그 자체).
태그만으로 결합하면 倭人/淸國 같은 **국가·종족명까지 결합돼 측정 대상 의미가 사라짐** → 국가/종족 접미(人國賊奴寇館兵使 등) 제외 규칙이 필요한 방법론 결정.
안정 단어(山 江 河 東)의 기준선에 영향 → 하려면 full 재실행 필요.

## full 실행 메모
- 4 프로세스로 시작 → 커밋 메모리 45.1/46GB → synth 샤드 2/3 수동 중단, 슬롯이 비면 `logs/full_s2b.log`로 재실행.
  런처(ps1)는 그래서 실패로 끝남 → 끝난 뒤 `python run_all.py --xml-dir ... --tag full --stages synthmerge,figures` 수동 실행.
- run_full_parallel.ps1은 3 프로세스(a + synth 2샤드), `python -u`로 수정. (.venv python.exe는 런처라 실제 프로세스는 Anaconda 인터프리터)
- (14:4x) synth 프로세스는 private 15.3GB까지 커짐(inject가 late 문서 복사) → 샤드 1/3도 중단. 지금: a 그룹 + synth 0/3 동시 실행,
  0/3 종료 후 1/3, 2/3을 순차 실행(`logs/full_s1b.log`, `full_s2b.log`). 런처 ps1은 2 프로세스(a + synth 전체)로 수정.
  메모리 최적화 후보: inject()가 바뀐 문서만 복사하도록(OPTIMIZATION.md 2번 "encode once"와 함께).
- (14:4x) **메모리 부족으로 Claude Code가 백그라운드 실행을 모두 강제 종료**. 남은 결과: `results_full/corpus_stats.json`,
  `synthetic.shard0of3.json`(trial 몇 개뿐) — 재실행하면 덮어씀. a 그룹(permutation null 30 진행 중)은 저장된 것 없음.
  관찰된 최대 메모리: a 그룹 15GB(permutation null 중), synth 15GB → 둘 동시 ≈ 물리 31GB 한계.
  **재시작 권장**: Claude Code 밖의 별도 PowerShell 창에서, 브라우저 닫고, 직렬로:
  `python -u run_all.py --xml-dir C:\InML\Sillok\Sillok\dataset\xml --tag full *> logs\full_serial.log` (예상 6–7시간, 최대 ~15GB).
  더 빨리 하려면 먼저 메모리 최적화(inject/permutation이 문서 dict를 통째로 복사하지 않게 → OPTIMIZATION.md 2번).

- (18:xx) **메모리 최적화 완료** (사용자 지시): 프로세스 최대 15.8 → 5.1GB, TR 적합 2.4× 빠름. 표·검증은 OPTIMIZATION.md 하단.
  run_full_parallel.ps1 = 3 프로세스(a + synth 2샤드), 예상 1–1.3시간 (직렬 ~2.4시간). full 실행은 아직 시작 안 함.
