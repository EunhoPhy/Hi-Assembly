# 재사용 패턴 (Sillok에서 검증된 코드, 일반화)

## 1. 토큰 리스트 대신 int32 id 배열 (한 번에, vocab 순서 보존)
```python
import numpy as np
from collections import Counter

PAD = 3  # 세그먼트 뒤 -1 패딩 수; 사용하는 최대 window 이상

def tokenize_to_ids(docs, tok, min_count=20):
    prov = {}                                   # 임시 id = 첫 등장 순서
    for d in docs:
        parts, n = [], 0
        for s in tok(d["text"]):
            parts.extend(prov.setdefault(t, len(prov)) for t in s)
            parts.extend((-1,) * PAD)
            n += len(s)
        d["ids"], d["ntok"] = np.asarray(parts, np.int32), n   # 문서 단위로만 파이썬 리스트
    counts = np.zeros(len(prov), np.int64)
    for d in docs:
        a = d["ids"]; counts += np.bincount(a[a >= 0], minlength=len(prov))
    c = Counter(dict(zip(prov, counts.tolist())))  # 삽입순서 = 첫 등장 → most_common 동점 순서가
    itos = [w for w, k in c.most_common() if k >= min_count]  # Counter.update 방식과 동일
    stoi = {w: i for i, w in enumerate(itos)}
    lut = np.array([stoi.get(w, -1) for w in prov] + [-1], np.int32)  # lut[-1] = -1 (패딩)
    for d in docs:
        d["ids"] = lut[d["ids"]]
    return stoi, itos, c
```
핵심: 전체 말뭉치의 토큰 리스트를 동시에 들고 있지 않는다. vocab 순서가 기존과 같아야 골든과 비교 가능.

## 2. 매 적합의 encode = concatenate
```python
def encode(docs, window, with_weights=False):
    assert window <= PAD                         # 패딩이 window 이상이면 공동출현 결과 동일
    arr = np.concatenate([d["ids"] for d in docs])
    if not with_weights:
        return arr
    lens = np.fromiter((len(d["ids"]) for d in docs), np.int64, len(docs))
    w = np.fromiter((d.get("w", 1.0) for d in docs), np.float64, len(docs))
    return arr, np.repeat(w, lens)
```

## 3. 희소 공동출현 행렬: 블록별 누적
```python
import scipy.sparse as sp

def cooc(arr, V, window, row_ids=None, n_rows=None, weights=None):
    if row_ids is None:
        row_ids, n_rows = arr, V
    M = sp.csr_matrix((n_rows, V), dtype=np.float64)
    for dist in range(1, window + 1):
        a, b = arr[:-dist], arr[dist:]
        ok = (a >= 0) & (b >= 0)
        w = (1.0 / dist) * (weights[:-dist][ok] if weights is not None else np.ones(int(ok.sum())))
        a, b = a[ok], b[ok]
        ra, rb = row_ids[:-dist][ok], row_ids[dist:][ok]
        for r, c in ((ra, b), (rb, a)):          # 한 번에 한 블록만 COO로 존재
            M = M + sp.coo_matrix((w, (r, c)), shape=(n_rows, V)).tocsr()
    M.sum_duplicates()
    return M
```
before: 6블록(45M씩) concatenate → peak 15 GB. after: 5 GB. 합산 순서 변화로 1e-14 차이(정상).

## 4. 교란(주입) 실험: deepcopy 대신 배열 편집 + 뷰
```python
def inject_ids(docs, pairs, p, rng, stoi):
    lens = [len(d["ids"]) for d in docs]
    arr = np.concatenate([d["ids"] for d in docs])
    pos = {w: np.flatnonzero(arr == stoi[w]) for pr in pairs for w in pr}  # (문서,세그,토큰) 순서와 동일
    new = arr.copy()
    for t, dn in pairs:
        n = int(round(p * len(pos[t])))
        if n == 0 or len(pos[dn]) < n:
            continue
        new[pos[t][rng.choice(len(pos[t]), n, replace=False)]] = -1        # rng 호출 순서를 원본과 동일하게
        new[pos[dn][rng.choice(len(pos[dn]), n, replace=False)]] = stoi[t]
    out, o = [], 0
    for d, n in zip(docs, lens):
        out.append(dict(d, ids=new[o:o + n]))   # 뷰 + 얕은 복사: 나머지 필드는 공유
        o += n
    return out
```
결정성 포인트: 위치 목록의 *순서*와 rng 호출 *순서*를 기존 구현과 똑같이 맞추면 결과가 비트 단위로 같다.

## 5. 결정적 샤딩 + 정규 순서 병합
```python
trials = [(band, p, s) for band in bands for p in ps for s in range(seeds)]   # 각 trial이 자기 seed 사용
k, n = map(int, args.shard.split("/"))
for band, p, s in trials[k::n]:
    out.append(run_trial(band, p, seed=s)); dump(out, f"synthetic.shard{k}of{n}.json")

# merge
order = {(tuple(b), p, s): i for i, (b, p, s) in enumerate(trials)}
rows = sum((json.load(open(f)) for f in sorted(RES.glob("synthetic.shard*.json"))), [])
rows.sort(key=lambda r: order[(tuple(r["band"]), r["p"], r["seed"])])
assert len(rows) == len(order)
```
z-순열이 붙은 무거운 trial(seed 0,1)이 샤드에 고르게 퍼지도록 `k::n` 라운드로빈을 쓴다.
샤딩 전에 작은 데이터로 "샤딩 결과 == 비샤딩 결과"를 한 번 확인.

## 6. 회귀 게이트 (골든 출력 비교)
```python
stable = (gold["counts"] >= 5).all(axis=0)           # 수치 불안정 단어 마스크
for k in gold.files:
    if k in ("itos", "counts") or k.startswith("unaligned_"):   # 기저가 임의인 양은 제외
        continue
    x, y = gold[k], new[k]; m = np.isfinite(x) & np.isfinite(y) & stable
    worst = max(worst, np.abs(x[m] - y[m]).max())
assert worst < 1e-6
```
+ 정확 비교: 이웃 top-k 목록, change-point 연도, 말뭉치 통계, 카운트. AUC는 1e-9.

## 7. 용량·시간 견적 (보고 형식)
```
프로세스 peak 5.1 GB × 3 = 15.3 GB  ≤  여유 22 GB − 여유분 4 GB  → 3개 병렬 OK
eras 31 fits × 21 s = 11 min | synth 50×48 s + 200×17 s = 97 min | senses 61×19 s = 20 min ...
직렬 2.4 h, 병렬(a + synth 2샤드) max(50, 50) min × 1.2 ≈ 1–1.3 h
```
