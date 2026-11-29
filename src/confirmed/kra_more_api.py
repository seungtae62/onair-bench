"""More KRA data.go.kr APIs for the sheets: API26_2 entry sheet, API4_3 race records, API214_1 monthly history.

Request builders, raw-file fetch and field-tolerant parsers. Key handling, scrubbing, the XML envelope parser and
the error rules come from src/kra_api.py (the key is read from DATA_GO_KR_SERVICE_KEY, never printed or logged;
saved URLs and error text have it removed). Raw bodies are kept as-is with a .json sidecar (params without the
key, HTTP status, sha256, fetch time):
  data/raw/records/api26_2/<meet>-<YYYYMMDD>.p<page>.xml      entrySheet_2, one day per call (no race number)
  data/raw/records/api4_3/<race_key>.p<page>.xml              raceResult_3, one race per call
  data/raw/records/api214_1_month/<meet>-<YYYYMM>.p<page>.xml RaceDetailResult_1 by month (history; kept apart
                                                              from data/raw/records/api214, which the freeze hashes)
Field names of API26_2 and API4_3 are not in the docs: FIELD_MAP lists candidate names per canonical field
(UNCONFIRMED guesses), matched case- and underscore-insensitively; field_report() shows what a real response
matched, so the map can be confirmed against the first response. API214_1 names are confirmed (docx sample).
"""

import hashlib
import json
import os
import re
import sys
import time
from datetime import date, datetime, timezone

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC not in sys.path:
    sys.path.insert(0, SRC)  # -I drops the script dir; kra_api lives in src/

import kra_api  # noqa: E402
from kra_api import ApiError  # noqa: E402

ROOT = kra_api.ROOT
RAW = os.path.join(ROOT, "data/raw/records")
BASE = "https://apis.data.go.kr/B551015"
NUM_ROWS = 1000  # one day of Seoul entries (~180 rows) per page; a month of results in 1-3 pages
# history meets, fixed: Seoul and Busan-Gyeongnam (Seoul horses also start at Busan); Yeongcheon (4) is probed and
# its rows count only if the API returns any (logged). Jeju (2) runs a separate pony / Halla-horse programme.
HISTORY_MEETS = ("1", "3", "4")
APIS = {
    "API26_2": {"url": f"{BASE}/API26_2/entrySheet_2", "key_param": "ServiceKey", "dir": "api26_2"},
    "API4_3": {"url": f"{BASE}/API4_3/raceResult_3", "key_param": "ServiceKey", "dir": "api4_3"},
    "API214_1": {"url": kra_api.URL, "key_param": "serviceKey", "dir": "api214_1_month"},
}

# canonical field -> candidate response names. API26_2 / API4_3: UNCONFIRMED (confirm with field_report on the first
# real response, then keep only the matching name). API214_1: confirmed by the documented sample.
FIELD_MAP = {
    "API26_2": {
        "rcDate": ["rcDate"], "rcNo": ["rcNo"], "meet": ["meet"], "chulNo": ["chulNo"], "hrNo": ["hrNo"],
        "hrName": ["hrName"], "jkNo": ["jkNo"], "jkName": ["jkName"], "trNo": ["trNo"], "trName": ["trName"],
        "wgBudam": ["wgBudam"], "rating": ["rating", "hrRating"], "age": ["age"], "sex": ["sex"],
        "origin": ["name", "prdctyNm", "hrOrigin"], "rcDist": ["rcDist"], "rank": ["rank"], "rcName": ["rcName"],
        "career_starts": ["rcCntT", "hrRcCntT", "totRcCnt", "rcCnt"],
        "career_wins": ["ord1CntT", "hrOrd1CntT", "totOrd1Cnt", "ord1Cnt"],
        "year_starts": ["rcCntY", "hrRcCntY", "yearRcCnt"], "year_wins": ["ord1CntY", "hrOrd1CntY", "yearOrd1Cnt"],
    },
    "API4_3": {
        "rcDate": ["rcDate"], "rcNo": ["rcNo"], "meet": ["meet"], "chulNo": ["chulNo"], "hrNo": ["hrNo"],
        "hrNameEn": ["hrNameEn", "hrEngName", "hrNmEn", "hrNameE"],
        "jkNameEn": ["jkNameEn", "jkEngName", "jkNmEn", "jkNameE"],
        "trNameEn": ["trNameEn", "trEngName", "trNmEn", "trNameE"],
    },
    "API214_1": {
        "rcDate": ["rcDate"], "rcNo": ["rcNo"], "meet": ["meet"], "chulNo": ["chulNo"], "hrNo": ["hrNo"],
        "jkNo": ["jkNo"], "trNo": ["trNo"], "ord": ["ord"], "rcDist": ["rcDist"],
    },
}
CONFIRMED = {"API214_1"}


# ---------------------------------------------------------------- requests

def entry_params(meet, rc_date, page=1):
    return {"pageNo": str(page), "numOfRows": str(NUM_ROWS), "meet": str(meet), "rc_date": rc_date, "_type": "xml"}


def result3_params(race_key, page=1):
    meet, rc_date, rc_no = race_key.split("-")
    return {"pageNo": str(page), "numOfRows": str(NUM_ROWS), "meet": meet, "rc_date": rc_date,
            "rc_no": str(int(rc_no)), "_type": "xml"}


def month_params(meet, month, page=1):
    return {"pageNo": str(page), "numOfRows": str(NUM_ROWS), "meet": str(meet), "rc_month": month, "_type": "xml"}


def months_before(first_day, n):
    """The n months before first_day's month, oldest first: months_before('20261101', 2) -> ['202609', '202610']."""
    y, m = int(first_day[:4]), int(first_day[4:6])
    out = []
    for _ in range(n):
        y, m = (y - 1, 12) if m == 1 else (y, m - 1)
        out.append(f"{y}{m:02d}")
    return out[::-1]


def plan(race_keys, months, meets=HISTORY_MEETS):
    """[(api, name, params builder)] for the races: API26_2 per Seoul race day, API4_3 per race, API214_1 per month
    and meet (months given + the race months themselves; the leakage guard drops rows on or after a race date)."""
    days = sorted({k.split("-")[1] for k in race_keys})
    race_months = sorted({d[:6] for d in days})
    out = [("API26_2", f"1-{d}", lambda p, d=d: entry_params(1, d, p)) for d in days]
    out += [("API4_3", k, lambda p, k=k: result3_params(k, p)) for k in sorted(race_keys)]
    out += [("API214_1", f"{mt}-{mo}", lambda p, mt=mt, mo=mo: month_params(mt, mo, p))
            for mt in meets for mo in sorted(set(months) | set(race_months))]
    return out


def page_path(api, name, page, raw=RAW):
    return os.path.join(raw, APIS[api]["dir"], f"{name}.p{page}.xml")


def page_files(api, name, raw=RAW):
    """Saved pages of one request, page 1 first (stops at the first missing page)."""
    out = []
    while os.path.exists(page_path(api, name, len(out) + 1, raw)):
        out.append(page_path(api, name, len(out) + 1, raw))
    return out


def parse(body):
    """kra_api.parse_response, with the gateway's no-data answer (resultCode 03) read as an empty page: a month
    without races (e.g. Yeongcheon before it opens) is not an error."""
    try:
        return kra_api.parse_response(body)
    except ApiError as e:
        if "resultCode='03'" in str(e):
            return [], 0, None, None
        raise


# ---------------------------------------------------------------- fetch

def fetch(planned, raw=RAW, force=False, session=None, sleep_s=kra_api.SLEEP_S, key=None):
    """Fetch every planned request (all pages by totalCount) unless saved. Returns (n_new, n_skip, failed)."""
    key = key or kra_api.load_key()
    if not key:
        raise SystemExit(f"{kra_api.KEY_ENV} is not set (environment or ~/.env); nothing fetched")
    import requests  # creates the urllib3 loggers that get the scrub filter
    flt = kra_api.ScrubKeyFilter(key)
    loggers = kra_api._http_loggers()
    for lg in loggers:
        lg.addFilter(flt)
    try:
        return _fetch(planned, raw, force, session or requests.Session(), sleep_s, key)
    finally:
        for lg in loggers:
            lg.removeFilter(flt)


def _fetch(planned, raw, force, sess, sleep_s, key):
    n_new = n_skip = 0
    failed = []
    for api, name, params_of in planned:
        page, got = 1, 0
        while True:
            path = page_path(api, name, page, raw)
            if os.path.exists(path) and not force:
                try:
                    with open(path, "rb") as f:
                        items, total, _, _ = parse(f.read())
                except Exception as e:
                    failed.append((api, name, page, kra_api.scrub(f"saved page unreadable ({e}); use --force", key)))
                    break
                n_skip += 1
            else:
                params = params_of(page)
                try:
                    resp = sess.get(APIS[api]["url"], params={APIS[api]["key_param"]: key, **params}, timeout=30)
                    body = resp.content
                    if resp.status_code != 200:
                        raise ApiError(f"HTTP {resp.status_code}: {body[:200].decode('utf-8', 'replace')!r}",
                                       fatal=resp.status_code in kra_api.STOP_HTTP)
                    items, total, _, _ = parse(body)
                except Exception as e:  # never let the key reach a log line
                    failed.append((api, name, page, kra_api.scrub(f"{type(e).__name__}: {e}", key)))
                    if getattr(e, "fatal", False):
                        return n_new, n_skip, failed
                    break
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path + ".tmp", "wb") as f:
                    f.write(body)
                os.replace(path + ".tmp", path)
                side = {"api": api, "name": name, "page": page, "url": kra_api.strip_key(resp.url), "params": params,
                        "http_status": resp.status_code, "bytes": len(body),
                        "sha256": hashlib.sha256(body).hexdigest(),
                        "fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
                with open(path[:-4] + ".json", "w", encoding="utf-8") as f:
                    json.dump(side, f, indent=1, ensure_ascii=False)
                n_new += 1
                time.sleep(sleep_s)
            got += len(items)
            if total is None or got >= total or not items:
                break
            page += 1
    return n_new, n_skip, failed


# ---------------------------------------------------------------- parse

def _norm(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def resolve(api, names):
    """canonical -> actual response name (first candidate present), over the field names seen."""
    seen = {_norm(n): n for n in names}
    out = {}
    for canon, cands in FIELD_MAP[api].items():
        hit = next((seen[_norm(c)] for c in cands if _norm(c) in seen), None)
        if hit:
            out[canon] = hit
    return out


def field_report(api, items):
    """What a response matched: {"matched": canon -> name, "missing": [canon], "unmapped": [names]}."""
    names = sorted({k for it in items for k in it})
    hit = resolve(api, names)
    return {"api": api, "confirmed": api in CONFIRMED, "matched": hit,
            "missing": sorted(set(FIELD_MAP[api]) - set(hit)), "unmapped": sorted(set(names) - set(hit.values()))}


def canon_items(api, items):
    """Items with canonical keys (only mapped fields; values stripped strings)."""
    names = sorted({k for it in items for k in it})
    hit = resolve(api, names)
    return [{c: (it.get(n) or "").strip() for c, n in hit.items()} for it in items]


def load_pages(api, name, raw=RAW):
    """(items of every saved page of one request, fetched_utc of page 1 or None). Raises ApiError on gaps."""
    pages = page_files(api, name, raw)
    if not pages:
        raise FileNotFoundError(page_path(api, name, 1, raw))
    items, total = [], None
    for path in pages:
        with open(path, "rb") as f:
            its, total, _, _ = parse(f.read())
        items += its
    if total is not None and len(items) != total:
        raise ApiError(f"{api} {name}: {len(items)} items saved, totalCount={total} (missing pages)")
    side = page_path(api, name, 1, raw)[:-4] + ".json"
    fetched = None
    if os.path.exists(side):
        with open(side, encoding="utf-8") as f:
            fetched = json.load(f).get("fetched_utc")
    return items, fetched


def _int(v):
    v = str(v or "").strip()
    return int(float(v)) if re.fullmatch(r"\d+(\.0+)?", v) else None


def _meet(v):
    v = str(v or "").strip()
    return kra_api.MEET_NAMES.get(v) or (int(v) if v.isdigit() else None)


def history_rows(items):
    """API214_1 items -> history rows {rcDate, rcNo, meet, chulNo, hrNo, jkNo, trNo, ord (int > 0 or None), rcDist}.
    Rows without a valid date, race number or horse id are dropped."""
    out = []
    for it in canon_items("API214_1", items):
        if not re.fullmatch(r"\d{8}", it.get("rcDate", "")) or not _int(it.get("rcNo")) or not it.get("hrNo"):
            continue
        o = _int(it.get("ord"))
        out.append({"rcDate": it["rcDate"], "rcNo": _int(it["rcNo"]), "meet": _meet(it.get("meet")),
                    "chulNo": _int(it.get("chulNo")), "hrNo": it["hrNo"], "jkNo": it.get("jkNo", ""),
                    "trNo": it.get("trNo", ""), "ord": o if o else None, "rcDist": _int(it.get("rcDist"))})
    return out


def entry_by_race(items):
    """API26_2 items -> {(rcNo, chulNo): canonical row (+ "career" {"starts", "wins"} when both fields parse)}."""
    out = {}
    for it in canon_items("API26_2", items):
        no, chul = _int(it.get("rcNo")), _int(it.get("chulNo"))
        if not no or not chul:
            continue
        s, w = _int(it.get("career_starts")), _int(it.get("career_wins"))
        if s is not None and w is not None and w <= s:
            it["career"] = {"starts": s, "wins": w}
        out[(no, chul)] = it
    return out


def english_names(items):
    """API4_3 items -> {chulNo: {hrNo, hrNameEn, jkNameEn, trNameEn}} (fields that matched)."""
    out = {}
    for it in canon_items("API4_3", items):
        chul = _int(it.get("chulNo"))
        if chul:
            out[chul] = {k: it[k] for k in ("hrNo", "hrNameEn", "jkNameEn", "trNameEn") if it.get(k)}
    return out


def fetched_before(fetched_utc, race_date):
    """True when the saved response was fetched before the race day (its figures cannot include the race)."""
    if not fetched_utc:
        return False
    d = datetime.fromisoformat(fetched_utc).date()
    return d < date(int(race_date[:4]), int(race_date[4:6]), int(race_date[6:]))


def field_map_markdown():
    lines = ["| API | canonical field | candidate response names | status |", "|---|---|---|---|"]
    for api, m in FIELD_MAP.items():
        for canon, cands in m.items():
            lines.append(f"| {api} | {canon} | {', '.join(cands)} | "
                         f"{'confirmed (docx sample)' if api in CONFIRMED else 'UNCONFIRMED'} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.stdout.write(field_map_markdown())
