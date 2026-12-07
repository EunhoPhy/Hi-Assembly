"""Per-member party switches (탈당·입당·제명·복당, 20·21대) from Korean Wikipedia → data/member_party_events.csv.

No 열린국회정보 API gives the date of an in-term party switch (docs/DATA_SOURCES.md). Korean Wikipedia keeps
one table per Assembly, "의석 변동" in 「대한민국 제20대 국회」 and 「대한민국 제21대 국회」: date, member,
old → new party, district, reason. This script downloads the wikitext (cached with its revision id, so a
run is reproducible), expands the table's merged cells (rowspan) and writes one row per member event.

Three kinds of rows (column ``kind``):
  member     one member changes party (탈당, 입당, 복당, 제명): from_party → to_party
  seat_gain  a member enters mid-term (승계, 재보궐선거 당선): to_party only
  seat_loss  a member leaves mid-term (사퇴, 의원직 상실, 사망): from_party only
  party      no member name: a whole party is merged or renamed (합당, 당명 변경). Kept to cross-check
             data/party_lineage.csv, which is what the join uses for these.

Output columns:
  dae, date, name, wiki_title, from_party, to_party, district, reason, kind, seats_after, source_rev
  (seats_after = the table's seat count per party after the event, e.g. "새누리당=122; 무소속=12";
   tests/test_party_events.py replays our party assignment against it)
License: Wikipedia text is CC BY-SA 4.0; the CSV is a derived table → cite "한국어 위키백과" with source_rev.

A second output, data/member_elected_party.csv, comes from 「대한민국 제20/21대 국회의원 목록」: every member's
party at election ("당선시 정당"). It is the starting party for members with no event before a date
(the API's PLPT_NM is sometimes a later party, e.g. after a merger).
  columns: dae, name, wiki_title, district, elected_party, source_rev

Usage:  python scripts/p1_collect/fetch_party_events.py [--refresh]
"""
import csv, json, pathlib, re, sys, urllib.parse, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW = ROOT / "data/api/wiki_raw"
OUT = ROOT / "data/member_party_events.csv"
OUT_ELECTED = ROOT / "data/member_elected_party.csv"
FIXES = ROOT / "data/member_party_events_fixes.csv"   # hand corrections, each with a reason and a source
PAGES = {20: "대한민국 제20대 국회", 21: "대한민국 제21대 국회"}
LIST_PAGES = {20: "대한민국 제20대 국회의원 목록", 21: "대한민국 제21대 국회의원 목록"}
API = "https://ko.wikipedia.org/w/api.php?action=parse&format=json&prop=wikitext|revid&page="
UA = {"User-Agent": "assembly-minutes-course-project/0.1 (research; low-rate)"}
COLS = ["date", "name", "party", "district", "reason"]   # the first five of seven table columns


def fetch(dae, refresh=False, pages=PAGES, tag=""):
    RAW.mkdir(parents=True, exist_ok=True)
    p = RAW / f"dae{dae}{tag}.json"
    if refresh or not p.exists():
        url = API + urllib.parse.quote(pages[dae])
        raw = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
        p.write_bytes(raw)
    d = json.loads(p.read_text(encoding="utf-8"))["parse"]
    return d["wikitext"]["*"], d["revid"]


# ------------------------------------------------------------------ wikitext helpers
LINK = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")


def plain(s):
    s = re.sub(r"<br\s*/?>", "; ", s, flags=re.I)
    s = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", "", s, flags=re.S)
    s = re.sub(r"\{\{[^{}]*\}\}", "", s)
    s = LINK.sub(lambda m: m.group(2) or m.group(1), s)
    s = re.sub(r"<[^>]+>|'''?", "", s)
    return re.sub(r"\s+", " ", s).strip(" ;|")


def first_link(s):
    m = LINK.search(s)
    return m.group(1).strip() if m else ""


def to_date(s):
    m = re.search(r"(\d{4})년\]*\s*\[*(\d{1,2})월\s*(\d{1,2})일", s)
    return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}" if m else ""


def split_cells(line):
    """Cells of one '| a || b' line, ignoring '||' inside [[...]] and {{...}}."""
    cells, depth, cur, i = [], 0, "", 0
    while i < len(line):
        two = line[i:i + 2]
        if two in ("[[", "{{"):
            depth += 1; cur += two; i += 2; continue
        if two in ("]]", "}}"):
            depth -= 1; cur += two; i += 2; continue
        if two == "||" and depth == 0:
            cells.append(cur); cur = ""; i += 2; continue
        cur += line[i]; i += 1
    cells.append(cur)
    return cells


ATTR = re.compile(r'^\s*((?:rowspan|colspan|style|align)\s*=\s*"?[^|"]*"?\s*)+\|(?!\|)(.*)$', re.S)


def parse_cell(c):
    m = ATTR.match(c)
    if not m:
        return 1, c
    rs = re.search(r'rowspan\s*=\s*"?(\d+)', m.group(0))
    return (int(rs.group(1)) if rs else 1), m.group(2)


def section_table(wikitext):
    i = wikitext.find("의석 변동")
    j = wikitext.find("{|", i)
    k = wikitext.find("\n|}", j)
    if min(i, j, k) < 0:
        raise ValueError("의석 변동 table not found: page layout changed")
    return wikitext[j:k]


def rows_of(table, ncols=7):
    """Expand a wikitable (with rowspans) into lists of raw cell texts."""
    chunks = re.split(r"\n\|-[^\n]*", table)[1:]       # first chunk = header
    pending = {}                                      # col -> [remaining rows, text]
    out = []
    for ch in chunks:
        cells = []
        for line in ch.strip("\n").split("\n"):
            if line.startswith("|") and not line.startswith("|}"):
                cells += split_cells(line[1:])
            elif cells:                               # continuation line of the previous cell
                cells[-1] += "\n" + line
        row, it = [], iter(cells)
        for col in range(ncols):
            if col in pending and pending[col][0] > 0:
                pending[col][0] -= 1
                row.append(pending[col][1])
                continue
            c = next(it, None)
            if c is None:
                row.append("")
                continue
            span, text = parse_cell(c)
            if span > 1:
                pending[col] = [span - 1, text]
            row.append(text)
        if any(x.strip() for x in row):
            out.append(row)
    return out


def events(dae, refresh=False):
    text, rev = fetch(dae, refresh)
    out = []
    for r in rows_of(section_table(text)):
        date_raw, name_raw, party_raw, district_raw, reason_raw = r[:5]
        seats = "; ".join(f"{n}={k}" for n, k in re.findall(r"([^\s;]+?)\s*(\d+)석", plain(r[6])))
        party, name, reason = plain(party_raw), plain(name_raw), plain(reason_raw)
        if "→" in party:
            a, _, b = (x.strip() for x in party.partition("→"))
            kind = "member" if name else "party"
        elif re.search(r"승계|당선", reason) and "당선무효" not in reason:
            a, b, kind = "", party, "seat_gain"
        else:
            a, b, kind = party, "", "seat_loss"
        out.append({
            "dae": dae, "date": to_date(date_raw), "name": name, "wiki_title": first_link(name_raw),
            "from_party": a, "to_party": b, "district": plain(district_raw),
            "reason": reason, "kind": kind, "seats_after": seats, "source_rev": rev,
        })
    return out


PARTY_TPL = re.compile(r"정당\s*=\s*([^}|]+)")


def elected(dae, refresh=False):
    """(name, wiki_title, district, elected_party) for every member row of the member-list page."""
    text, rev = fetch(dae, refresh, LIST_PAGES, "_list")
    lines = text.split("\n")
    out, district, in_pr = [], "", False
    for i, line in enumerate(lines):
        if line.startswith("== "):
            in_pr = "비례대표" in line
        if line.startswith("!") and "[[" in line and not in_pr:
            district = plain(line.split("|", 1)[1] if re.match(r"!\s*rowspan", line) else line[1:])
        if line.startswith("| [[") and i + 1 < len(lines):
            m = PARTY_TPL.search(lines[i + 1])
            if m:
                cell = line[1:]
                out.append({"dae": dae, "name": plain(cell), "wiki_title": first_link(cell),
                            "district": "비례대표" if in_pr else district,
                            "elected_party": re.sub(r"^(\D+?)(\d{4})$", r"\1(\2)", m.group(1).strip()),
                            "source_rev": rev})
    return out


def main():
    refresh = "--refresh" in sys.argv
    el = elected(20, refresh) + elected(21, refresh)
    with open(OUT_ELECTED, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(el[0]))
        w.writeheader()
        w.writerows(el)
    print(f"{len(el)} members → {OUT_ELECTED.relative_to(ROOT)} "
          f"{ {d: sum(e['dae'] == d for e in el) for d in (20, 21)} }")
    rows = events(20, refresh) + events(21, refresh)
    with open(FIXES, encoding="utf-8") as f:
        for fx in csv.DictReader(f):
            hit = [r for r in rows if str(r["dae"]) == fx["dae"] and r["date"] == fx["date"] and r["name"] == fx["name"]
                   and str(r[fx["field"]]) == fx["old"]]
            if len(hit) != 1:
                raise SystemExit(f"fix does not match exactly one row: {fx}")
            hit[0][fx["field"]] = fx["new"]
            hit[0]["seats_after"] = ""          # the table's counts belong to the wrong date
            hit[0]["reason"] += f" [corrected {fx['field']}: {fx['old']} → {fx['new']}]"
    bad = [r for r in rows if not r["date"] or not (r["from_party"] or r["to_party"])
           or (r["kind"] != "party" and not r["name"])]
    if bad:
        for r in bad[:10]:
            print("UNPARSED", r, file=sys.stderr)
        raise SystemExit(f"{len(bad)} rows without a date, a party or a name: check the parser")
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n = {k: sum(r["kind"] == k for r in rows) for k in ("member", "seat_gain", "seat_loss", "party")}
    print(f"{len(rows)} events → {OUT.relative_to(ROOT)} {n}")


if __name__ == "__main__":
    main()
