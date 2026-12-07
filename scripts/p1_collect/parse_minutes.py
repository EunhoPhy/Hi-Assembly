"""Phase 1 parser: data/raw/<id>.html.gz → data/speeches.jsonl.gz (one JSON object per speech).

    python scripts/p1_collect/parse_minutes.py              # all downloaded meetings
    python scripts/p1_collect/parse_minutes.py --ids 42791  # selected meetings, print a short report

Fields: conf (CONFER_NUM), dae, date, kind (meeting class from the API), comm, seq (order in meeting),
        mem_id, name, pos (위원/위원장/장관/...), photo (member code = ALLNAMEMBER NAAS_CD when the photo file is code-named, else None → join by name+dae+mem_id),
        cls (CSS class of the speaker block), text (whitespace-normalised speech).
No party information here; joining to parties is a separate step.
"""
import argparse, csv, gzip, html, json, pathlib, re, collections

ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw"
SPK = re.compile(r'<div id="spk_\d+" class="[^"]*speaker ([^"]*)" data-mem_id="([^"]*)" data-name="([^"]*)" '
                 r'data-pos="([^"]*)">(.*?)(?=<div id="spk_\d+" class=|<p class="tit_sm|$)', re.S)
PHOTO = re.compile(r"openassm/(?:new/(?:thumb/)?)?([A-Za-z0-9]+)\.(?:jpg|png|JPG|PNG)")
CODE = re.compile(r"[A-Z0-9]{8}")   # member code; hash-named photos (newer members) are not codes


def parse(page):
    out = []
    for cls, mid, name, pos, body in SPK.findall(page):
        photo = PHOTO.search(body)
        talk = body.split('<div class="talk">', 1)[-1]
        txt = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", talk))).strip()
        out.append({"mem_id": mid, "name": name, "pos": pos, "photo": photo.group(1) if photo and CODE.fullmatch(photo.group(1)) else None,
                    "cls": cls, "text": txt})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="")
    a = ap.parse_args()
    meta = {r["CONFER_NUM"]: r for r in csv.DictReader(open(ROOT / "data/api/meetings.csv", encoding="utf-8-sig"))}
    ids = a.ids.split(",") if a.ids else sorted(p.name.split(".")[0] for p in RAW.glob("*.html.gz"))
    dst = ROOT / ("data/speeches_sample.jsonl.gz" if a.ids else "data/speeches.jsonl.gz")
    stats = collections.Counter(); empty = []
    with gzip.open(dst, "wt", encoding="utf-8") as f:
        for cid in ids:
            p = RAW / f"{cid}.html.gz"
            if not p.exists():
                stats["missing"] += 1; continue
            sp = parse(gzip.open(p, "rt", encoding="utf-8", errors="replace").read())
            if not sp:
                empty.append(cid)
            m = meta.get(cid, {})
            for k, s in enumerate(sp):
                f.write(json.dumps({"conf": cid, "dae": m.get("DAE"), "date": m.get("DATE"), "kind": m.get("CLASS"),
                                    "comm": m.get("COMM"), "seq": k, **s}, ensure_ascii=False) + "\n")
                stats["speeches"] += 1; stats["chars"] += len(s["text"])
                stats["pos:" + s["pos"]] += 1
            stats["meetings"] += 1
    print(f"{stats['meetings']} meetings, {stats['speeches']} speeches, {stats['chars'] / 1e6:.1f}M chars → {dst}")
    print("empty (no speaker blocks):", len(empty), empty[:20])
    print("top positions:", [(k[4:], v) for k, v in stats.most_common() if k.startswith("pos:")][:12])


if __name__ == "__main__":
    main()
