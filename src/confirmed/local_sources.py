"""Pre-race card per race from the saved KRA result pages (data/raw/records/kra_en_html, kra_html).

The result pages carry the final entry (jockey changes applied, scratched horses absent) next to result columns.
Only pre-race columns are read: from the English page Gate, HorseName, Age, Origin, Sex, Weight, Jockey, Trainer and
the race header; from the Korean page (parsed by src/fetch_kra_results.parse_page) the whitelisted columns below.
Finish, margin, times, odds, owner, gear and body weight are never copied into the card. Weather and going are
kept, labelled post (the approved APIs carry them only after the race). The two pages are cross-checked (ids,
age, origin, carried weight, distance, class) and the Korean jockey-change table is checked as applied. Sex comes
from the Korean race record (+ age: colt/filly up to 4, horse/mare from 5, as the English codes C/F vs H/M): the
English page shows a gelding for 4 runners the race record lists as entire (likely a registry update after the
race); such differences are reported, not used.
"""

import hashlib
import os
import re

from lxml import html as lxml_html

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW_EN = os.path.join(ROOT, "data/raw/records/kra_en_html")
RAW_KR = os.path.join(ROOT, "data/raw/records/kra_html")

EN_COLS = ["Ord", "Gate", "HorseName", "Age", "Origin", "Sex", "Weight", "Jockey", "Trainer", "Owner", "Finish",
           "Margin", "HorseWeight", "Winodds", "Plcodds", "Gear"]
KR_RACE_PRE = ("rcDate", "rcNo", "rank", "rcDist", "race_kind", "budam", "rating_band", "age_sex_cond", "special",
               "post_time")
KR_RACE_POST_LABELLED = ("weather", "track")
KR_RUNNER_PRE = ("chulNo", "hrNo", "hrName", "name_origin", "sex", "age", "wgBudam", "rating", "jkName",
                 "jkAllowance", "jkNo", "trName", "trNo")
SEX_KR = {"C": "수", "H": "수", "F": "암", "M": "암", "G": "거"}  # English code -> Korean race-record sex
ORIGIN_EN = {"KOR": "Korea", "USA": "USA", "AUS": "Australia", "NZ": "New Zealand", "JPN": "Japan", "IRE": "Ireland",
             "GB": "Great Britain", "FR": "France", "CAN": "Canada"}
ORIGIN_KR = {"KOR": "한", "USA": "미", "AUS": "호", "NZ": "뉴", "JPN": "일", "IRE": "아", "GB": "영", "FR": "프",
             "CAN": "캐"}
HEAD_RE = re.compile(r"(\d{4})\.(\d{2})\.(\d{2})\(\w+\)\s*(\d+)Race\s+(\w+)\s+\d+day\s+(\w+)\s+(\w+)\s*\((\d+)%\)")
COND_RE = re.compile(r"Class\s+(\w+)\s*/\s*(\d+)M\s*/\s*(.+)")
CIRCLED = {chr(0x2460 + i): i + 1 for i in range(20)}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def proper(name):
    """'WINNER RISING' -> 'Winner Rising', 'K-QUEEN' -> 'K-Queen', '(-1)WOO IN CHEOL' -> 'Woo In Cheol'."""
    s = re.sub(r"^\(\s*-?\d+(?:\.\d+)?\s*\)\s*", "", str(name or "")).strip()
    return re.sub(r"[A-Za-z]+", lambda m: m.group(0).capitalize(), re.sub(r"\s+", " ", s))


def sex_word(kr_sex, age):
    """Korean race-record sex + age -> English word (KRA English codes: C/F up to age 4, H/M from 5, G)."""
    words = {"수": ("colt", "horse"), "암": ("filly", "mare"), "거": ("gelding", "gelding")}
    if kr_sex not in words:
        raise ValueError(f"unknown sex {kr_sex!r}")
    return words[kr_sex][int(age) >= 5]


def sex_differences(en, kr_runners):
    """[(gate, English code, Korean sex)] where the English page's sex differs from the race record."""
    by_no = {int(r["chulNo"]): r for r in kr_runners}
    return [(g, e["sex_code"], by_no[g]["sex"]) for g, e in sorted(en["runners"].items())
            if g in by_no and SEX_KR.get(e["sex_code"]) != by_no[g]["sex"]]


def _cells(tr):
    return [re.sub(r"\s+", " ", td.text_content()).strip() for td in tr.xpath("./td")]


def parse_en_page(raw):
    """English result page -> race header + {gate: pre-race runner fields}. Raises ValueError on layout changes."""
    doc = lxml_html.fromstring(raw.decode("cp949"))
    for br in doc.iter("br"):  # names are split as WINNER<br/>RISING
        br.tail = " " + (br.tail or "")
    head = None
    for t in doc.xpath("//table"):
        rows = [_cells(tr) for tr in t.xpath(".//tr")]
        if rows and rows[0] and HEAD_RE.fullmatch(rows[0][0]):
            head = rows
            break
    if head is None or len(head) < 2 or len(head[0]) < 2 or not COND_RE.fullmatch(head[1][0]):
        raise ValueError("English page: race header not found")
    y, mo, d, race_no, course, weather, going, moist = HEAD_RE.fullmatch(head[0][0]).groups()
    cls, dist, weight_rule = COND_RE.fullmatch(head[1][0]).groups()
    name = head[1][1] if len(head[1]) > 1 else ""
    m = re.fullmatch(r"(.*?)\s*\(([^)]*)\)", name)
    race = {"rcDate": f"{y}{mo}{d}", "race_no": int(race_no), "course": course, "weather": weather.lower(),
            "going": going.lower(), "moisture_pct": int(moist), "post_time": head[0][1],
            "class": "Open" if cls.lower() == "open" else f"Class {cls}", "distance_m": int(dist),
            "weight_rule": weight_rule.strip(), "race_name": (m.group(1) if m else name).strip(),
            "grade": m.group(2).strip() if m else "", "age_cond": head[1][2] if len(head[1]) > 2 else ""}
    tables = doc.xpath("//table[.//th[normalize-space()='Gate']]")
    if len(tables) < 1:
        raise ValueError("English page: runner table not found")
    t = tables[0]
    ths = [re.sub(r"\s+", "", th.text_content()) for th in t.xpath(".//th")]
    if ths != EN_COLS:
        raise ValueError(f"English page: runner header {ths} != {EN_COLS}")
    ix = {c: i for i, c in enumerate(EN_COLS)}
    runners = {}
    for tr in t.xpath("./tbody/tr"):
        c = _cells(tr)
        if len(c) != len(EN_COLS):
            continue
        hr = tr.xpath(".//a[contains(@href,'mabun=')]/@href")
        jk = tr.xpath(".//a[@data-jkno]/@data-jkno")
        trn = tr.xpath(".//a[@data-trno]/@data-trno")
        gate = int(c[ix["Gate"]])
        if gate in runners:
            raise ValueError(f"English page: gate {gate} twice")
        runners[gate] = {
            "hrNo": re.search(r"mabun=(\d+)", hr[0]).group(1) if hr else "",
            "horse": proper(c[ix["HorseName"]]), "age": int(c[ix["Age"]]), "origin_code": c[ix["Origin"]],
            "sex_code": c[ix["Sex"]], "weight": float(c[ix["Weight"]].lstrip("*")),  # "*" = API wgBudamBigo mark
            "jockey": proper(c[ix["Jockey"]]), "jkNo": jk[0] if jk else "",
            "trainer": proper(c[ix["Trainer"]]), "trNo": trn[0] if trn else ""}
    if not runners:
        raise ValueError("English page: no runner rows")
    race["runners"] = runners
    return race


def parse_kr_page(race_key, raw):
    """Korean result page -> (race, runners) restricted to the pre-race columns (+ weather/track, labelled post)."""
    import fetch_kra_results  # src/ on sys.path; parses the full page, of which only whitelisted columns are kept
    en_names = fetch_kra_results.parse_en_names
    fetch_kra_results.parse_en_names = lambda key: {}  # English names come from parse_en_page
    try:
        race, runners, _, _ = fetch_kra_results.parse_page(race_key, raw)
    finally:
        fetch_kra_results.parse_en_names = en_names
    race = {k: race.get(k, "") for k in KR_RACE_PRE + KR_RACE_POST_LABELLED}
    return race, [{k: r.get(k, "") for k in KR_RUNNER_PRE} for r in runners]


def jockey_changes(raw):
    """[(saddle no, old jockey, new jockey)] from the Korean page's jockey-change table (기수변경). Raises ValueError
    when the parsed rows differ from the number of '=>' in the section (a row the pattern missed)."""
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", raw.decode("cp949"))).replace("&gt;", ">")
    parts = text.split("기수변경 내용을 제공하는 표", 1)
    if len(parts) < 2:
        return []
    section = parts[1].split("경주별 상세성적표", 1)[0]
    pat = r"([①-⑳])\s*\S+\s*:\s*(\S+?)\(\d+(?:\.\d+)?\)\s*=>\s*(\S+?)\(\d+(?:\.\d+)?\)"
    rows = [(CIRCLED[m[1]], m[2], m[3]) for m in re.finditer(pat, section)]
    if len(rows) != section.count("=>"):
        raise ValueError(f"jockey-change table: {len(rows)} rows parsed, {section.count('=>')} '=>' in the section")
    return rows


def _f(v):
    s = str(v).strip().lstrip("*")
    return float(s) if s not in ("", "nan", "None") else None


def cross_check(race_key, en, kr_race, kr_runners, changes):
    """Problems between the two pages and the key (empty = consistent)."""
    meet, rc_date, rc_no = race_key.split("-")
    out = []
    if (en["rcDate"], en["race_no"], en["course"]) != (rc_date, int(rc_no), "Seoul") or meet != "1":
        out.append(f"English header {en['rcDate']} R{en['race_no']} {en['course']} != key")
    if (str(kr_race["rcDate"]), int(kr_race["rcNo"])) != (rc_date, int(rc_no)):
        out.append("Korean header != key")
    if int(kr_race["rcDist"]) != en["distance_m"]:
        out.append(f"distance {kr_race['rcDist']} != {en['distance_m']}")
    kr_cls = re.fullmatch(r"(?:국|혼)?(\d|OPEN)(?:등급)?", str(kr_race["rank"]))
    if not kr_cls or (en["class"] != ("Open" if kr_cls[1] == "OPEN" else f"Class {kr_cls[1]}")):
        out.append(f"class {kr_race['rank']} != {en['class']}")
    by_no = {int(r["chulNo"]): r for r in kr_runners}
    if set(by_no) != set(en["runners"]):
        out.append(f"gates {sorted(by_no)} != {sorted(en['runners'])}")
    for g, e in en["runners"].items():
        k = by_no.get(g)
        if k is None:
            continue
        for what, a, b in (("hrNo", e["hrNo"], str(k["hrNo"])), ("jkNo", e["jkNo"], str(k["jkNo"])),
                           ("trNo", e["trNo"], str(k["trNo"])), ("age", e["age"], int(str(k["age"]).rstrip("세"))),
                           ("weight", e["weight"], _f(k["wgBudam"])),
                           ("origin", ORIGIN_KR.get(e["origin_code"]), k["name_origin"])):
            if a != b:
                out.append(f"gate {g} {what}: English {a!r} != Korean {b!r}")
    for no, old, new in changes:
        if no in by_no and by_no[no]["jkName"] != new:
            out.append(f"gate {no}: jockey change {old} -> {new} not applied ({by_no[no]['jkName']})")
    return out


def load_card(race_key, en_dir=RAW_EN, kr_dir=RAW_KR):
    """(card, built_from, info). card holds pre-race fields only; built_from = sha256 per source page."""
    with open(os.path.join(en_dir, f"{race_key}.html"), "rb") as f:
        en_raw = f.read()
    with open(os.path.join(kr_dir, f"{race_key}.html"), "rb") as f:
        kr_raw = f.read()
    en = parse_en_page(en_raw)
    kr_race, kr_runners = parse_kr_page(race_key, kr_raw)
    changes = jockey_changes(kr_raw)
    bad = cross_check(race_key, en, kr_race, kr_runners, changes)
    if bad:
        raise ValueError(f"{race_key}: pages disagree: {bad[:5]}")
    kr_by_no = {int(r["chulNo"]): r for r in kr_runners}
    runners = []
    for g in sorted(en["runners"]):
        e = en["runners"][g]
        rating = _f(kr_by_no[g]["rating"])
        if e["origin_code"] not in ORIGIN_EN:
            raise ValueError(f"{race_key}: gate {g} unknown origin code {e['origin_code']}")
        runners.append({"no": g, "hrNo": e["hrNo"], "horse": e["horse"], "jockey": e["jockey"], "jkNo": e["jkNo"],
                        "trainer": e["trainer"], "trNo": e["trNo"], "age": e["age"],
                        "sex": sex_word(kr_by_no[g]["sex"], e["age"]),
                        "weight": int(e["weight"]) if e["weight"].is_integer() else e["weight"],
                        "rating": int(rating) if rating else None, "origin": ORIGIN_EN[e["origin_code"]]})
    card = {"race_key": race_key, "rcDate": en["rcDate"], "course": en["course"], "race_no": en["race_no"],
            "distance_m": en["distance_m"], "class": en["class"], "race_name": en["race_name"],
            "grade": en["grade"], "weather": en["weather"], "going": en["going"],
            "moisture_pct": en["moisture_pct"], "runners": runners}
    info = {"jockey_changes": len(changes), "race_name_kr": kr_race["race_kind"],
            "sex_differences": sex_differences(en, kr_runners)}
    return card, {"kra_en_html": sha256(en_raw), "kra_html": sha256(kr_raw)}, info
