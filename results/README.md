# results/ — 국회 프로젝트 실험 결과

스크립트가 쓰는 JSON입니다. 손으로 고치지 않고, 보고서·문서의 숫자는 여기서 가져옵니다.

| 파일 | 내용 | 만드는 스크립트 |
|---|---|---|
| `tokenizers.json` | 토크나이저 후보 5개의 속도·어휘 수·개념어 회수율·접두사 보존 (`docs/TOKENIZER.md`) | `scripts/p2_prep/compare_tokenizers.py` |
| `gate_counts.json` | 장 반전 설계 관문: 후보 개념어 30개의 진영(임시)×정권 교체(2017·2022) 전후 12개월·분기별 용례·화자 수, '공정' 2019 주간 계열, 자녀+입시 언급 주간 계열. 정규식 근사치 | `scripts/p2_prep/gate_counts.py` |
