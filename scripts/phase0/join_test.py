"""Phase 0: join sampled member speakers to ALLNAMEMBER (keyless, by name) and estimate per-camp cell sizes."""
import json, sys, time, re, collections, urllib.request, urllib.parse, pathlib
S = pathlib.Path(sys.argv[1]); rows = json.load(open(S / "samp/sample.json", encoding="utf-8"))
cache = S / "members.json"; mem = json.load(open(cache, encoding="utf-8")) if cache.exists() else {}
MEMBER_POS = {"위원", "의원", "간사"}
names = sorted({re.sub(r"\(.*\)", "", s["name"]) for r in rows for s in r["speeches"] if s["pos"] in MEMBER_POS})
for n in names:
    if n in mem: continue
    u = "https://open.assembly.go.kr/portal/openapi/ALLNAMEMBER?Type=json&pIndex=1&pSize=5&NAAS_NM=" + urllib.parse.quote(n)
    d = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=30))
    mem[n] = d["ALLNAMEMBER"][1]["row"] if "ALLNAMEMBER" in d else []
    time.sleep(1.0)
json.dump(mem, open(cache, "w", encoding="utf-8"), ensure_ascii=False)

def party21(r):
    eras = [e.strip() for e in (r["GTELT_ERACO"] or "").split(",")]
    parts = (r["PLPT_NM"] or "").split("/")
    if "제21대" not in eras: return None
    return parts[eras.index("제21대")] if len(parts) == len(eras) else parts[-1] + "?"
CONS = ("국민의힘", "미래통합당", "미래한국당"); PROG = ("더불어민주당", "더불어시민당")
status = collections.Counter(); camp_speech = collections.Counter(); parties = collections.Counter()
for r in rows:
    for s in r["speeches"]:
        if s["pos"] not in MEMBER_POS: continue
        n = re.sub(r"\(.*\)", "", s["name"])
        cands = [c for c in mem.get(n, []) if party21(c)]
        if s["photo"]:
            by_code = [c for c in cands if c["NAAS_CD"] == s["photo"]]
            if by_code: cands = by_code
        if not cands: status["no match"] += 1; continue
        if len({party21(c) for c in cands}) > 1: status["ambiguous"] += 1; continue
        status["ok"] += 1; p = party21(cands[0]); parties[p] += 1
        camp_speech["보수" if p.startswith(CONS) else "진보" if p.startswith(PROG) else "기타"] += 1
print("distinct names:", len(names), "| speech join:", dict(status))
print("party (as recorded for 21대, final):", parties.most_common(10))
print("camp share of member speeches:", {k: round(v / sum(camp_speech.values()), 3) for k, v in camp_speech.items()})
