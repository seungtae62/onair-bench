"""Fetch and parse KRA race result pages (keyless fallback for API214_1).

Usage:
    uv run python -I src/fetch_kra_results.py fetch FROM_YYYYMMDD TO_YYYYMMDD [MEET]
    uv run python -I src/fetch_kra_results.py parse

`fetch` downloads the Korean result page (ScoretableDetailList.do) and the English
result page (globalEn/resultsRaceDetailSeoul.do, official English horse names) for
every race in data/processed/video_index.csv within the date range into
data/raw/records/kra_html/ and kra_en_html/<race_key>.html (served as EUC-KR, kept as-is,
decoded strictly as CP949, its superset; existing files are skipped). `parse` turns all
saved pages into data/processed/records/ (and exits non-zero, writing nothing, if any page fails):

    races.csv        one row per race (conditions, furlong splits, corner strings)
    runners.csv      one row per runner (finish, ids, odds, gear)
    checkpoints.csv  one row per runner x checkpoint (rank, cumulative time)
    stewards.csv     one row per steward-report sentence

Field names follow the data.go.kr API214_1 response where one exists, so the
API can replace this source later without changing downstream code.
Checkpoints (Seoul running order): S1F, 1C, 2C, 3C, G3F, 4C, G1F, FIN.
A checkpoint the race does not pass is left empty (API value 0).
Columns are mapped by position, so a page whose checkpoint headers differ fails.
"""

import csv
import io
import os
import re
import sys
import time

import pandas as pd
import requests
from lxml import html as lxml_html

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data/raw/records/kra_html")
OUT = os.path.join(ROOT, "data/processed/records")
RAW_EN = os.path.join(ROOT, "data/raw/records/kra_en_html")
URL = "https://race.kra.co.kr/raceScore/ScoretableDetailList.do"
URL_EN = "https://race.kra.co.kr/globalEn/resultsRaceDetailSeoul.do"  # official English horse names
CHECKPOINTS = ["S1F", "1C", "2C", "3C", "G3F", "4C", "G1F"]
CP_TIME_LABELS = ["S1F 지점", "1코너 지점", "2코너 지점", "3코너 지점", "G3F 지점", "4코너 지점", "G1F 지점"]
CIRCLED = {chr(0x2460 + i): str(i + 1) for i in range(20)}  # ① .. ⑳


def to_seconds(v):
    """'1:01.0' or '0:13.8' -> seconds; blanks -> None."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    s = str(v).strip()
    m = re.fullmatch(r"(\d+):(\d{1,2}(?:\.\d+)?)", s)
    if m:
        return round(int(m.group(1)) * 60 + float(m.group(2)), 2)
    try:
        return float(s)
    except ValueError:
        return None


def fetch(lo, hi, meet="1"):
    os.makedirs(RAW, exist_ok=True)
    idx = pd.read_csv(os.path.join(ROOT, "data/processed/video_index.csv"), dtype=str)
    sel = idx[(idx.rc_date >= lo) & (idx.rc_date <= hi) & (idx.meet == meet)]
    keys = sorted(set(sel.race_key))
    sess = requests.Session()
    sess.headers["User-Agent"] = "Mozilla/5.0 (research data collection)"
    os.makedirs(RAW_EN, exist_ok=True)
    n_new = 0
    for key in keys:
        m, d, r = key.split("-")
        for folder, url, params in (
            (RAW, URL, {"meet": m, "realRcDate": d, "realRcNo": int(r)}),
            (RAW_EN, URL_EN, {"meet": m, "rcDate": d, "rcNo": int(r)}),
        ):
            path = os.path.join(folder, f"{key}.html")
            if os.path.exists(path) and os.path.getsize(path) > 20000:
                continue
            resp = sess.get(url, params=params, timeout=30)
            resp.raise_for_status()
            open(path, "wb").write(resp.content)
            n_new += 1
            time.sleep(1.5)  # be polite to the public site
    print(f"races in range={len(keys)} pages fetched={n_new} -> {RAW}, {RAW_EN}")


def parse_en_names(key):
    """Gate -> (hrNo, official English name) from the English result page, if saved."""
    path = os.path.join(RAW_EN, f"{key}.html")
    if not os.path.exists(path):
        return {}
    doc = lxml_html.fromstring(open(path, "rb").read().decode("cp949"))
    out = {}
    for table in doc.xpath("//table[.//th[normalize-space()='Gate']]"):
        ths = [th.text_content().strip() for th in table.xpath(".//th")[:2]]
        if ths != ["Ord", "Gate"]:  # td[1] below is read as the gate
            raise ValueError(f"{key}: English page header starts {ths}, expected ['Ord', 'Gate']")
        for tr in table.xpath("./tbody/tr"):
            tds = tr.xpath("./td")
            link = tr.xpath(".//a[contains(@href,'mabun=')]")
            if len(tds) < 3 or not link:
                continue
            for br in link[0].iter("br"):  # names are split as STORM<br/>WIND
                br.tail = " " + (br.tail or "")
            name = re.sub(r"\s+", " ", link[0].text_content()).strip()
            hr_no = re.search(r"mabun=(\d+)", link[0].get("href")).group(1)
            out[int(tds[1].text_content().strip())] = (hr_no, name)
    return out


def parse_page(key, raw):
    text = raw.decode("cp949")
    tables = pd.read_html(io.StringIO(text))
    doc = lxml_html.fromstring(text)

    # Race header: table 0 rows = [date/race/meet x4, day no, weather, moisture label, moisture %, post time]
    #                              [grade, distance, weight rule, kind, rating band x2, age/sex cond x2, special]
    h = tables[0]
    head0, head1 = [str(x) for x in h.iloc[0]], [str(x) for x in h.iloc[1]]
    meet, rc_date, rc_no = key.split("-")
    race = {
        "race_key": key, "meet": int(meet), "rcDate": rc_date, "rcNo": int(rc_no),
        "ilsu": re.sub(r"\D", "", head0[4]), "weather": head0[5], "track": f"{head0[6]} ({head0[7]})",
        "post_time": head0[8], "rank": head1[0], "rcDist": int(re.sub(r"\D", "", head1[1])),
        "budam": head1[2], "race_kind": head1[3], "rating_band": head1[4], "age_sex_cond": head1[6],
        "special": head1[8] if len(head1) > 8 and head1[8] != "nan" else "",
    }

    # Result table: the one whose header starts with 순위, 마번, 마명.
    res = next(t for t in tables if list(t.columns[:3]) == ["순위", "마번", "마명"])
    # Ids from the JS links in the same table, in row order.
    res_rows = doc.xpath("//table[.//th[normalize-space()='마명']]/tbody/tr")
    ids = []
    for tr in res_rows:
        hrefs = " ".join(tr.xpath(".//a/@href"))
        g = lambda fn: (re.search(fn + r"\('([^']*)'", hrefs) or [None, ""])[1]
        ids.append({"hrNo": g("goHorse"), "jkNo": g("goPerson"), "trNo": g("goTrainer"), "owNo": g("goOwner")})
    if len(ids) != len(res):
        raise ValueError(f"{key}: {len(ids)} id rows vs {len(res)} result rows")
    runners = []
    for (_, r), i in zip(res.iterrows(), ids):
        # A blank 순위 (NaN) means no official placing: scratched, DNF or DQ.
        # 도착차 then holds the reason (e.g. 주행중지); stewards.csv has the details.
        ord_num = pd.to_numeric(r["순위"], errors="coerce")
        ord_ok = not pd.isna(ord_num)
        reason = "" if pd.isna(r["도착차"]) else str(r["도착차"]).strip()
        if ord_ok:
            bigo = ""
        elif not pd.isna(r["순위"]):
            bigo = str(r["순위"]).strip()
        else:
            bigo = f"unplaced:{reason}" if reason else "unplaced"
        # Apprentice weight allowance is a prefix of the jockey name: "(-1)우인철".
        jk = re.fullmatch(r"\((-?\d+(?:\.\d+)?)\)\s*(.+)", str(r["기수명"]).strip())
        if str(r["기수명"]).startswith("(") and not jk:
            raise ValueError(f"{key}: unexpected jockey name {r['기수명']!r}")
        runners.append({
            "race_key": key, "ord": int(ord_num) if ord_ok else "",
            "ordBigo": bigo,
            "chulNo": int(r["마번"]), "hrName": r["마명"], "hrNo": i["hrNo"], "name_origin": r["산지"],
            "sex": r["성별"], "age": r["연령"], "wgBudam": r["중량"],
            "rating": "" if pd.isna(r["레이팅"]) else r["레이팅"],
            "jkName": jk.group(2) if jk else r["기수명"], "jkAllowance": jk.group(1) if jk else "",
            "jkNo": i["jkNo"], "trName": r["조교사명"], "trNo": i["trNo"],
            "owName": r["마주명"], "owNo": i["owNo"], "diffUnit": "" if pd.isna(r["도착차"]) else r["도착차"],
            "wgHr": r["마체중"], "winOdds": r["단승"], "plcOdds": r["연승"],
            "gear": "" if pd.isna(r["장구현황"]) else r["장구현황"],
        })
    en = parse_en_names(key)
    for x in runners:
        hr_no, name = en.get(x["chulNo"], ("", ""))
        if hr_no and hr_no != x["hrNo"]:
            raise ValueError(f"{key}: gate {x['chulNo']} hrNo {x['hrNo']} != English page {hr_no}")
        x["hrNameEn"] = name

    # Passing ranks and cumulative times: two-level header table with '구간별 통과순위'.
    pas = next(t for t in tables if isinstance(t.columns, pd.MultiIndex)
               and any("구간별 통과순위" in str(c[0]) for c in t.columns))
    cols = list(pas.columns)
    rank_col = next(c for c in cols if "구간별 통과순위" in str(c[0]))
    time_cols = [c for c in cols if "통과 누적기록" in str(c[0])]
    final_col = next(c for c in cols if str(c[0]).strip() == "경주 기록")
    got = (str(rank_col[1]).strip(), [str(c[1]).strip() for c in time_cols], str(cols[1][0]).strip())
    if got != ("-".join(CHECKPOINTS), CP_TIME_LABELS, "마번"):
        raise ValueError(f"{key}: checkpoint headers differ from the expected layout: {got}")
    checkpoints = []
    by_no = {x["chulNo"]: x for x in runners}
    for _, r in pas.iterrows():
        no = int(r[cols[1]])
        rank_str = str(r[rank_col])
        if re.fullmatch(r"[-\s]*", rank_str):
            ranks = [""] * 7  # unplaced runner: no checkpoint ranks at all
        else:
            ranks = [p.strip() for p in rank_str.split("-")]
        if len(ranks) != 7:
            raise ValueError(f"{key}: bad rank string {r[rank_col]!r}")
        for cp, rk, tc in zip(CHECKPOINTS, ranks, time_cols):
            checkpoints.append({"race_key": key, "chulNo": no, "checkpoint": cp,
                                "rank": int(rk) if rk.isdigit() else "",
                                "acc_time_s": to_seconds(r[tc]) or ""})
        fin = to_seconds(r[final_col])
        by_no[no]["rcTime"] = fin
        checkpoints.append({"race_key": key, "chulNo": no, "checkpoint": "FIN",
                            "rank": by_no[no]["ord"], "acc_time_s": fin if fin is not None else ""})

    # Leader furlong splits and race-level corner strings.
    for t in tables:
        first = str(t.iloc[0, 0])
        if first == "펄롱타임":
            race["furlong_splits"] = " ".join(str(x) for x in t.iloc[0, 1:] if not pd.isna(x))
            race["furlong_dists"] = " ".join(str(x) for x in t.iloc[1, 1:] if not pd.isna(x))
            race["furlong_acc"] = " ".join(str(x) for x in t.iloc[2, 1:] if not pd.isna(x))
        elif first == "통과순위":
            for _, row in t.iterrows():
                for cell in row.iloc[1:]:
                    cell = str(cell)
                    m = re.match(r"^(S-1F|1코너|2코너|3코너|4코너|G-1F)\s*:\s*(.*)$", cell)
                    if m:
                        race[f"order_{m.group(1)}"] = m.group(2).strip()
                    elif cell in ("3F", "4F", "주로빠르기"):
                        nxt = row.iloc[list(row.iloc[1:]).index(cell) + 2]
                        race[{"3F": "passtime_3f", "4F": "passtime_4f", "주로빠르기": "tempo"}[cell]] = (
                            "".join(CIRCLED.get(ch, ch) for ch in str(nxt)))
    race["n_runners"] = len(runners)

    # Steward report: bullet sentences after the '심판위원 Report' image.
    stewards = []
    node = doc.xpath("//img[contains(@alt,'심판위원')]")
    if node:
        container = node[0].getparent()
        while container is not None and "●" not in container.text_content():
            container = container.getnext() if container.getnext() is not None else container.getparent()
        if container is not None:
            body = container.text_content()
            body = body.split("제재 및 말처분")[0]
            for k, sent in enumerate(s.strip() for s in body.split("●")):
                if sent:
                    sent = re.sub(r"\s+", " ", sent)
                    nos = [CIRCLED[c] for c in sent if c in CIRCLED]
                    stewards.append({"race_key": key, "idx": k, "chulNos": " ".join(nos), "text": sent})
    return race, runners, checkpoints, stewards


def write(name, rows):
    if not rows:
        return
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    path = os.path.join(OUT, name)
    with open(path + ".tmp", "w", newline="", encoding="utf-8") as f:  # temp + rename: no partial reads
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(path + ".tmp", path)


def parse_all():
    os.makedirs(OUT, exist_ok=True)
    races, runners, cps, stw, failed = [], [], [], [], []
    for fn in sorted(os.listdir(RAW)):
        if not fn.endswith(".html"):
            continue
        key = fn[:-5]
        try:
            a, b, c, d = parse_page(key, open(os.path.join(RAW, fn), "rb").read())
        except Exception as e:  # keep going; report at the end
            failed.append((key, f"{type(e).__name__}: {e}"))  # repr of a decode error holds the whole page
            continue
        races.append(a); runners += b; cps += c; stw += d
    print(f"races={len(races)} runners={len(runners)} checkpoints={len(cps)} steward_notes={len(stw)} failed={len(failed)}")
    if failed:  # a dropped race would silently shrink the ground truth: keep the old outputs
        for k, e in failed:
            print(f"  FAILED {k}: {e}", file=sys.stderr)
        sys.exit(f"{len(failed)} page(s) failed; {OUT} not updated")
    write("races.csv", races); write("runners.csv", runners)
    write("checkpoints.csv", cps); write("stewards.csv", stw)


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        fetch(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "1")
    else:
        parse_all()
