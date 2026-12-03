---
name: pipeline-bottlenecks
description: Diagnose and fix memory/time bottlenecks in long-running Python data/ML pipelines (numpy/scipy, large text corpora, many refits), and plan whether a long run fits this machine before starting it. Use when a run is killed or swaps for memory, a full-data run must be scaled up from a small prototype, the user asks "will it fit / how long will it take", or before running experiment stages in parallel. Includes a per-step peak-memory probe, a capacity/time calculator, and proven code patterns (id arrays instead of token lists, blockwise sparse accumulation, copy-free perturbation, deterministic sharding, regression gate).
---

# 파이프라인 병목(메모리·시간) 진단과 해결

Sillok 프로젝트(2026-12)에서 스니펫 307만 자 → 전체 XML 4,131만 자로 키울 때 실제로 겪은 과정을 일반화한 것.
결과: 프로세스 최대 메모리 15.8 → 5.1 GB, TR 적합 51 → 21 s, inject 36 → 1.2 s, 과학적 결과는 그대로(회귀 8/8 PASS).

## 0. 원칙
1. **추측 말고 측정.** 단계별 *최대(peak)* 메모리를 잰다. 현재값 스냅샷이나 작업관리자 숫자는 일시적 최고점을 놓친다.
2. **장시간 실행 전에 용량·시간을 계산해서 먼저 말한다.** "돌려보고 터지면"은 몇 시간을 날린다.
3. **최적화는 결과를 바꾸면 안 된다.** 골든 출력 + 회귀 게이트를 먼저 갖추고, 매 변경 후 통과시킨다.
4. 같은 알고리즘이면 **자료구조(파이썬 객체 → numpy 배열)** 가 메모리의 대부분을 결정한다.

## 1. 진단 절차
1. 작은 데이터에서 시간 프로파일이 있어도, **큰 데이터에서 단계별 peak 메모리**를 따로 잰다.
   `scripts/memprobe.py`의 `step(...)` 컨텍스트로 load → tokenize → fit → perturb → refit을 감싼다.
   peak는 단조증가하므로 **peak가 뛰는 단계가 범인**이다.
2. 범인 단계 안에서 큰 임시 객체를 세어 본다 (원소 수 × 바이트):
   - 파이썬 `str` 1글자(CJK) ≈ 76–80 B, `int` ≈ 28 B + 리스트 포인터 8 B → 4,000만 토큰이면 3–4 GB.
   - scipy COO: 원소당 (row 8 + col 8 + val 8) B. `np.concatenate`로 모으면 원본 + 결합본이 동시에 존재 → 2배.
   - `copy.deepcopy`는 리스트 안의 모든 객체를 복제.
3. 병렬 가능 수 = (아무것도 안 돌 때의 **여유** RAM − 여유분 2–4 GB) ÷ 프로세스 peak. 총 RAM이 아니다.
   `python scripts/capacity.py --peak-gb 5.1` 로 계산.
4. 시간 = Σ(단계별 적합 횟수 × 적합 1회 측정시간). 병렬 wall time = 프로세스 그룹 중 최댓값 × 경합계수(1.2–1.4).

## 2. 해결 패턴 (코드는 `patterns.md`)
| 증상 | 패턴 |
|---|---|
| 토큰 리스트가 수 GB | **한 번에 int32 id 배열로 토큰화** (임시 id → 빈도순 vocab → LUT 재매핑, 동점 순서 보존) |
| 매 적합마다 파이썬 encode 루프 | 문서별 id 배열 캐시 → `np.concatenate` (pad ≥ window면 결과 동일) |
| 희소행렬 생성 순간 peak | **블록별 COO→CSR 누적** (`M = M + block.tocsr()`), 전부 concatenate 금지 |
| 교란(perturbation)용 deepcopy | 한 배열만 복사해 위치 편집, 문서는 **뷰 + 얕은 dict 복사**. 위치 순서를 원본과 같게 해 RNG 추출 동일 |
| 긴 단계 하나가 병목 | **결정적 샤딩**: 각 trial이 자기 seed를 가지면 `trials[k::n]`로 나누고 정규 순서로 병합 |

## 3. 검증 (필수)
- 골든 출력 대비 `check_regression`: 정확 비교(이웃 목록, 연도, 카운트) + 허용오차 비교(거리 1e-6, AUC 1e-9).
- **원래 재현 불가능한 양은 게이트에서 뺀다**: 정렬 안 한 SVD 기저(B2)는 1e-14 섭동에도 회전 → AUC가 0.14씩 바뀜.
  빈도 < 5인 단어처럼 수치적으로 불안정한 항목은 마스크.
- 게이트가 안 보는 출력(순열 null, 부트스트랩 밴드, gold AUC)도 한 번은 최적화 전/후로 직접 diff.
- 합산 순서가 바뀌면 1e-14 수준 차이는 정상. 그 이상이면 버그.

## 4. 실행 운영 교훈 (Windows + Claude Code)
- **Claude Code 백그라운드 작업은 시스템 메모리가 부족하면 강제 종료된다.** 커밋 메모리가 한도에 가까우면(작업관리자/`Win32_OperatingSystem`) 미리 줄이거나, 수 시간짜리는 별도 터미널에서 돌린다.
- 페이지 파일이 커지기 시작하면(TotalVirtualMemorySize 증가) 이미 위험 신호.
- `.venv\Scripts\python.exe`는 런처: 실제 작업은 자식 프로세스(base 인터프리터). PID 대신 `CommandLine`으로 찾아 둘 다 종료.
- 리다이렉트된 로그는 블록 버퍼링 → `python -u`. 결과 JSON은 단계마다 덤프해서 중간 결과를 남긴다.
- PowerShell `$ErrorActionPreference="Stop"`은 네이티브 exe 실패를 못 잡는다 → `if ($LASTEXITCODE) { throw }`.
- Git Bash heredoc → python stdin으로 한글/한자 치환 문자열을 넘기면 매칭 실패가 난다 → 스크립트 파일로 저장 후 실행.
- ctypes로 Win32 API 호출 시 `argtypes/restype` 미지정이면 핸들이 잘려 조용히 0을 돌려준다(측정값 0.00 GB).

## 5. 데이터 휴리스틱 교훈
- 통계 규칙(예: "뒤에 행정 접미사가 오는 쌍 = 지명")은 데이터가 커지면 **오탐이 폭증**(111 → 806쌍, 中樞+府).
  원자료에 메타데이터(태그)가 있으면 **후보별 태그 비율**을 보라: 보통 0 근처와 1 근처로 갈리는 양봉 분포 → 임계값이 쉽게 정해진다.
- 반대로 태그만으로 결합하면 측정 대상 자체(倭人, 淸國)가 사라질 수 있다 → 연구 질문과 충돌하는 필터는 사용자 결정 사항.

## 사용 순서 요약
1. `python .claude/skills/pipeline-bottlenecks/scripts/memprobe.py`의 `step`을 파이프라인 단계에 끼워 peak 측정.
2. `capacity.py --peak-gb X --stages stages.json`으로 병렬 수·시간 계산 → 사용자에게 먼저 보고.
   예시 입력: `stages_sillok_full.json` (Sillok 전체 XML 실측값, `--groups "a=load,eras,...;s=load,synth"`).
3. `patterns.md`에서 해당 패턴 적용 → 골든 회귀 게이트 → 게이트 밖 출력 diff → 다시 peak 측정.
