"""Sheet format, English line templates (DRAFT), fact records, serialisation and validation.

A sheet is one JSON object per race: race_key, as_of, built_from {source: sha256}, language, facts. Each fact is one
line about the race or one runner (horse, its jockey, its trainer): value + one English sentence + spoken length at
the measured human rate. Fact ids and fields follow notes/confirmed_info_spec.md section 3.
Dedupe key (scorer-facing): every fact carries "key" = race:<field> or <horse|jockey|trainer>:<KRA id>:<field>; keys
and texts are unique within a sheet, so "a fact counts once per race" counts keys. Trainer lines appear once per
trainer, under the lowest saddle number the trainer has in the race.
"""

import json
import re

WORDS_PER_S = 3.548  # measured English rate, results/20261121-1835-filler-analysis-dev summary.md section 2
CAP_S = 3.0  # a line whose spoken length exceeds this is unusable (draft cap, the user's decision)
AS_OF = "final pre-race entry sheet"
LANGUAGE = "en"
TEMPLATE_VERSION = "draft-2"
TEMPLATE_STATUS = "DRAFT 2026-11-28: English line templates pending the user's review"

SOURCES = ("kra_en_html", "kra_html", "API26_2", "API214_1", "API4_3")
STATUSES = ("card", "api", "calc", "post")
FIELDS = {  # spec section 3, in the order lines are listed per subject
    "race": ("meeting", "runners", "distance", "class", "name", "weather", "track"),
    "horse": ("jockey", "trainer", "career", "wins_1y", "age_sex", "weight", "rating", "origin", "debut", "layoff",
              "last_finish", "distance_record"),
    "jockey": ("career_wins", "wins_1y", "with_horse"),
    "trainer": ("career_wins", "wins_1y", "runners_here"),
}
ID_OF = {"horse": "hrNo", "jockey": "jkNo", "trainer": "trNo"}  # ctx key of the KRA id in the dedupe key
NAME_OF = {"horse": "horse", "jockey": "jockey", "trainer": "trainer"}  # fallback when the id is missing
POST_FIELDS = {("race", "weather"), ("race", "track")}  # only in post-race sources: kept, status "post"
MIN_RUNNERS_HERE = 2  # "trainer has 1 runner" is not said
TOP_KEYS = ("race_key", "as_of", "built_from", "language", "facts")
FACT_KEYS = ("id", "key", "subject", "field", "value", "text", "words", "seconds", "usable", "source", "status")
SEXES = ("colt", "filly", "horse", "mare", "gelding")
NO_RIDES = "no previous rides"  # jockey.N.with_horse value for a first pairing ("first ride" reads as an order claim)


def num(v):
    """53.0 -> '53', 52.5 -> '52.5'."""
    return str(int(v)) if float(v).is_integer() else str(v)


def plural(n, word):
    return f"{num(n)} {word}" + ("" if n == 1 else "s")


def ordinal(n):
    n = int(n)
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def _korea(c):
    return " in Korea" if c.get("imported") else ""  # KRA records hold no foreign starts


def _with_horse(v, c):
    if v == NO_RIDES:
        return f"Jockey {c['jockey']} has {v} on {c['horse']}."
    return f"Jockey {c['jockey']} has {plural(v['wins'], 'win')} from {plural(v['starts'], 'ride')} on {c['horse']}."


# (subject type, field) -> text(value, context). Context: horse, no (saddle number), jockey, trainer, distance,
# listed, imported. A saddle number appears only as identity ("Number 3, <horse>, ..."), never as a position.
# Every template is checked against the claim extractor (no order or finish claim; tests_confirmed).
TEMPLATES = {
    ("race", "meeting"): lambda v, c: f"This is race {v['race_no']} at {v['course']}.",
    ("race", "runners"): lambda v, c: f"There are {v} runners in the field.",
    ("race", "distance"): lambda v, c: f"The race is over {v} metres.",
    ("race", "class"): lambda v, c: "This is an Open race." if v == "Open" else f"This is a {v} race.",
    ("race", "name"): lambda v, c: f"This is the {v}" + (", a Listed race." if c.get("listed") else "."),
    ("race", "weather"): lambda v, c: f"The weather is {v}.",
    ("race", "track"): lambda v, c: f"The going is {v['going']}, with {v['moisture_pct']} percent moisture.",
    ("horse", "jockey"): lambda v, c: f"Number {c['no']}, {c['horse']}, is ridden by {v}.",
    ("horse", "trainer"): lambda v, c: f"{c['horse']} is trained by {v}.",
    ("horse", "career"): lambda v, c: (f"{c['horse']} has {plural(v['wins'], 'win')} from "
                                       f"{plural(v['starts'], 'start')}{_korea(c)}."),
    ("horse", "wins_1y"): lambda v, c: f"{c['horse']} has {plural(v, 'win')} in the last year.",
    ("horse", "age_sex"): lambda v, c: f"{c['horse']} is a {v['age']}-year-old {v['sex']}.",
    ("horse", "weight"): lambda v, c: f"{c['horse']} carries {num(v)} kilograms.",
    ("horse", "rating"): lambda v, c: f"{c['horse']} is rated {v}.",
    ("horse", "origin"): lambda v, c: f"{c['horse']} was bred in {'the ' if v == 'USA' else ''}{v}.",
    ("horse", "debut"): lambda v, c: f"This is the {v} for {c['horse']}.",
    ("horse", "layoff"): lambda v, c: f"{c['horse']} had its previous start {plural(v, 'day')} ago.",
    ("horse", "last_finish"): lambda v, c: f"{c['horse']} finished {ordinal(v)} last time out.",
    ("horse", "distance_record"): lambda v, c: (f"{c['horse']} has {plural(v['wins'], 'win')} from "
                                                f"{plural(v['starts'], 'start')} at {c['distance']} metres"
                                                f"{_korea(c)}."),
    ("jockey", "wins_1y"): lambda v, c: f"Jockey {c['jockey']} has {plural(v, 'win')} in Korea in the last year.",
    ("jockey", "with_horse"): _with_horse,
    ("trainer", "wins_1y"): lambda v, c: f"Trainer {c['trainer']} has {plural(v, 'win')} in Korea in the last year.",
    ("trainer", "runners_here"): lambda v, c: f"Trainer {c['trainer']} has {plural(v, 'runner')} in this race.",
}


def _int(x, lo=0):
    return isinstance(x, int) and not isinstance(x, bool) and x >= lo


def _text(x):
    return isinstance(x, str) and bool(x.strip())


def _record(x, lo=0):
    return isinstance(x, dict) and set(x) == {"starts", "wins"} and _int(x["starts"], lo) and _int(x["wins"]) \
        and x["wins"] <= x["starts"]


VALUE_OK = {  # field -> value check (the same field under horse / jockey / trainer has one type)
    "meeting": lambda v: isinstance(v, dict) and set(v) == {"course", "race_no"} and _text(v["course"])
    and _int(v["race_no"], 1),
    "runners": lambda v: _int(v, 1), "distance": lambda v: _int(v, 1),
    "class": lambda v: v == "Open" or (isinstance(v, str) and bool(re.fullmatch(r"Class \d", v))),
    "name": _text, "weather": _text,
    "track": lambda v: isinstance(v, dict) and set(v) == {"going", "moisture_pct"} and _text(v["going"])
    and _int(v["moisture_pct"]),
    "jockey": _text, "trainer": _text, "origin": _text,
    "career": lambda v: _record(v, 1), "wins_1y": _int, "career_wins": _int,
    "age_sex": lambda v: isinstance(v, dict) and set(v) == {"age", "sex"} and _int(v["age"], 2) and v["sex"] in SEXES,
    "weight": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0,
    "rating": lambda v: _int(v, 1), "debut": lambda v: v == "first start", "layoff": lambda v: _int(v, 1),
    "last_finish": lambda v: _int(v, 1), "distance_record": _record,
    "with_horse": lambda v: v == NO_RIDES or _record(v, 1),
    "runners_here": lambda v: _int(v, MIN_RUNNERS_HERE),
}


def make_fact(stype, number, field, value, ctx, source, status):
    """One fact record; the text comes from TEMPLATES, the spoken length from WORDS_PER_S and CAP_S."""
    text = TEMPLATES[(stype, field)](value, ctx)
    words = len(text.split())
    sec = words / WORDS_PER_S
    fid = f"race.{field}" if stype == "race" else f"{stype}.{number}.{field}"
    key = f"race:{field}" if stype == "race" else \
        f"{stype}:{ctx.get(ID_OF[stype]) or ctx[NAME_OF[stype]]}:{field}"
    return {"id": fid, "key": key, "subject": {"type": stype, "number": number}, "field": field, "value": value,
            "text": text, "words": words, "seconds": round(sec, 3), "usable": sec <= CAP_S, "source": source,
            "status": status}


def fact_order(f):
    """Race lines first (spec order), then per saddle number: horse, jockey, trainer lines (spec order)."""
    t = f["subject"]["type"]
    types = list(FIELDS)
    return (0 if t == "race" else 1, f["subject"]["number"] or 0, types.index(t), FIELDS[t].index(f["field"]))


def assemble(race_key, built_from, facts):
    return {"race_key": race_key, "as_of": AS_OF, "built_from": dict(sorted(built_from.items())),
            "language": LANGUAGE, "facts": sorted(facts, key=fact_order)}


def dumps(sheet):
    """Deterministic bytes: fixed key order, sorted facts, UTF-8, trailing newline."""
    return (json.dumps(sheet, ensure_ascii=False, indent=1) + "\n").encode("utf-8")


def leaves(v):
    return [x for k in sorted(v) for x in leaves(v[k])] if isinstance(v, dict) else [v]


def value_in_text(value, text):
    """Every leaf of the value appears in the text as a whole token (3 matches '3rd', not '13' or '3.5'; 'USA' not
    'USAF')."""
    for x in leaves(value):
        if isinstance(x, bool) or x is None:
            return False
        if isinstance(x, (int, float)):
            if not re.search(rf"(?<![\d.]){re.escape(num(x))}(?!\d|\.\d)", text):
                return False
        elif not re.search(rf"(?<!\w){re.escape(str(x))}(?!\w)", text):
            return False
    return True


def validate(sheet, runners=None):
    """Problems with a sheet (empty list = valid). runners: saddle numbers of the actual field, if known."""
    out = []
    if not isinstance(sheet, dict) or tuple(sheet) != TOP_KEYS:
        return [f"top-level keys {list(sheet) if isinstance(sheet, dict) else type(sheet)} != {list(TOP_KEYS)}"]
    if sheet["as_of"] != AS_OF or sheet["language"] != LANGUAGE:
        out.append("as_of or language differs")
    bf = sheet["built_from"]
    if not bf or not all(k in SOURCES and re.fullmatch(r"[0-9a-f]{64}", str(v)) for k, v in bf.items()):
        out.append(f"built_from must map known sources to sha256: {bf}")
    ids, keys, texts = set(), set(), set()
    for f in sheet["facts"]:
        fid = f.get("id")
        if tuple(f) != FACT_KEYS:
            out.append(f"{fid}: keys {list(f)}")
            continue
        for seen, what in ((ids, "id"), (keys, "key"), (texts, "text")):
            if f[what] in seen:
                out.append(f"{fid}: duplicate {what} {f[what]!r}")
            seen.add(f[what])
        t, n, field = f["subject"].get("type"), f["subject"].get("number"), f["field"]
        if t not in FIELDS or field not in FIELDS[t]:
            out.append(f"{fid}: unknown subject/field {t}/{field}")
            continue
        want = f"race.{field}" if t == "race" else f"{t}.{n}.{field}"
        n_ok = n is None if t == "race" else (isinstance(n, int) and not isinstance(n, bool) and n > 0)
        if fid != want or not n_ok:
            out.append(f"{fid}: id/subject mismatch (want {want})")
        if not (f["key"] == f"race:{field}" if t == "race" else
                re.fullmatch(rf"{t}:[^:]+:{field}", str(f["key"]))):
            out.append(f"{fid}: dedupe key {f['key']!r}")
        if runners is not None and n is not None and n not in runners:
            out.append(f"{fid}: saddle number {n} is not in the field")
        if f["source"] not in SOURCES or f["status"] not in STATUSES:
            out.append(f"{fid}: source/status {f['source']}/{f['status']}")
        if (f["status"] == "post") != ((t, field) in POST_FIELDS):
            out.append(f"{fid}: status post is only for {sorted(POST_FIELDS)}")
        if field in VALUE_OK and not VALUE_OK[field](f["value"]):
            out.append(f"{fid}: value {f['value']!r} has the wrong type or range for {field}")
        text = f["text"]
        if not isinstance(text, str) or not text.strip() or "\n" in text:
            out.append(f"{fid}: text must be one line")
            continue
        if not value_in_text(f["value"], text):
            out.append(f"{fid}: text does not contain the value {f['value']!r}")
        if re.search(r"(?i)\bnumber \d+", text) and not (field == "jockey" and text.startswith(f"Number {n}, ")):
            out.append(f"{fid}: 'number N' outside the jockey identity line")
        words = len(text.split())
        if f["words"] != words or f["seconds"] != round(words / WORDS_PER_S, 3) or \
                f["usable"] != (words / WORDS_PER_S <= CAP_S):
            out.append(f"{fid}: words/seconds/usable inconsistent with the text")
    if not out and sheet["facts"] != sorted(sheet["facts"], key=fact_order):
        out.append("facts are not in the canonical order")
    return out
