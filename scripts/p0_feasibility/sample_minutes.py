"""Phase 0 feasibility: sample random 21st-Assembly minutes from record.assembly.go.kr and tally scale.
Polite: one request per 1.5 s, raw HTML cached under <outdir>/raw/."""
import json, random, re, sys, time, html, collections, pathlib, urllib.request

OUT = pathlib.Path(sys.argv[1]); N = int(sys.argv[2]); LO, HI = 45070, 48080
(OUT / "raw").mkdir(parents=True, exist_ok=True)
CONCEPTS = "공정 자유 정의 평등 민생 개혁 혁신 규제 복지 분배 성장 시장 안보 평화 민주 국민 법치".split()
CONTROLS = "예산 법률안 회의 위원 조항 시행".split()
UA = {"User-Agent": "Mozilla/5.0 (course research; low-rate)"}

def fetch(i):
    p = OUT / "raw" / f"{i}.html"
    if p.exists():
        return p.read_text(encoding="utf-8")
    url = f"https://record.assembly.go.kr/assembly/viewer/minutes/xml.do?id={i}&type=view"
    t = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read().decode("utf-8", "replace")
    p.write_text(t, encoding="utf-8"); time.sleep(1.5)
    return t

SPK = re.compile(r'<div id="spk_\d+" class="[^"]*speaker ([^"]*)" data-mem_id="([^"]*)" data-name="([^"]*)" data-pos="([^"]*)">(.*?)(?=<div id="spk_\d+" class=|<p class="tit_sm|$)', re.S)
rng = random.Random(0)
ids = rng.sample(range(LO, HI), N)
rows = []
for i in ids:
    try:
        t = fetch(i)
    except Exception as e:
        rows.append({"id": i, "err": str(e)[:80]}); continue
    m = re.search(r"<title>(.*?)</title>", t); title = re.search(r'제\d+대(?:국회)? 제\d+회[^<]{0,120}', t)
    title = title.group(0) if title else ""
    sp = []
    for cls, mid, name, pos, body in SPK.findall(t):
        txt = html.unescape(re.sub(r"<[^>]+>", " ", body.split('<div class="talk">', 1)[-1]))
        txt = re.sub(r"\s+", " ", txt).strip()
        photo = re.search(r"openassm/(?:new/)?([A-Za-z0-9]+)\.jpg", body)
        sp.append({"cls": cls, "mem_id": mid, "name": name, "pos": pos, "photo": photo.group(1) if photo else None, "n": len(txt), "txt": txt})
    rows.append({"id": i, "title": title, "speeches": sp})
    print(i, title[:60], len(sp), flush=True)

json.dump(rows, open(OUT / "sample.json", "w", encoding="utf-8"), ensure_ascii=False)
ok = [r for r in rows if "speeches" in r and r["speeches"]]
d21 = [r for r in ok if r["title"].startswith("제21대")]
json.dump({"d21": len(d21), "ok": len(ok)}, open(OUT / "counts.json", "w"))
print(f"\nfetched {len(rows)}, with speeches {len(ok)}, 21대 {len(d21)}, errors {sum('err' in r for r in rows)}")
pos = collections.Counter(); cls = collections.Counter()
mem_chars = 0; mem_n = 0; all_chars = 0; cnt = collections.Counter(); photo_ok = 0
for r in d21:
    for s in r["speeches"]:
        pos[s["pos"]] += 1; cls[s["cls"]] += 1; all_chars += s["n"]
        if s["pos"] in ("위원", "의원"):
            mem_n += 1; mem_chars += s["n"]; photo_ok += bool(s["photo"])
            for w in CONCEPTS + CONTROLS:
                cnt[w] += s["txt"].count(w)
print("speaker pos:", pos.most_common(15)); print("speaker class:", cls.most_common())
print(f"per 21대 meeting: speeches {sum(len(r['speeches']) for r in d21)/len(d21):.0f}, member(위원/의원) speeches {mem_n/len(d21):.0f}, member chars {mem_chars/len(d21):.0f}, all chars {all_chars/len(d21):.0f}")
print(f"member speeches with photo code (join key): {photo_ok}/{mem_n}")
print("concept counts per 21대 meeting (member speech, substring):", {w: round(cnt[w]/len(d21), 2) for w in CONCEPTS + CONTROLS})
print("kinds:", collections.Counter(re.sub(r"제\d+대(?:국회)? 제\d+회 (?:\([^)]*\) )?제\d+차 ", "", r["title"])[:14] for r in d21).most_common(15))
print("non-21:", [r["title"][:30] for r in ok if r not in d21][:10])
mems = collections.Counter((s["name"], s["photo"]) for r in d21 for s in r["speeches"] if s["pos"] in ("위원", "의원"))
print("distinct member speakers in sample:", len(mems), " no-photo:", sum(1 for k in mems if not k[1]))
lens = sorted(s["n"] for r in d21 for s in r["speeches"] if s["pos"] in ("위원", "의원"))
print("member speech length quartiles:", [lens[int(q * (len(lens) - 1))] for q in (.25, .5, .75, .95)])
