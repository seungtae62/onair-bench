"""Official KRA race results from data.go.kr API214_1 (RaceDetailResult_1, dataset 15063979).

Usage:
    uv run python -I src/kra_api.py fetch [--from YYYYMMDD --to YYYYMMDD [--index CSV]] [--race KEY ...] [--meet 1]
                                         [--dry-run] [--force]
    uv run python -I src/kra_api.py parse [--raw-dir DIR] [--out-dir DIR]

fetch: one request per race (meet, rc_date, rc_no), XML (the documented default format), paged
by totalCount. The key comes from env DATA_GO_KR_SERVICE_KEY, else a DATA_GO_KR_SERVICE_KEY=... line in
~/.env (never on the command line); it is never printed, logged or saved (saved URLs, error messages and
urllib3/requests log records have serviceKey removed). Raw bodies are kept as-is in
data/raw/records/api214/<race_key>.p<page>.xml with a .json sidecar (request params without the
key, HTTP status, sha256, fetch time). Existing pages are skipped unless --force; an unreadable saved page is
reported for its race and the run goes on. Key-level errors (gateway codes 20/22/30/31/32, HTTP 401/403/429)
stop the run.
Default races: every Seoul race in data/processed/records/races.csv (the page-derived pilot set).
--dry-run prints the planned requests and output paths and makes no network call.

parse: all saved responses -> data/processed/records_api/{races,runners,checkpoints}.csv with the
columns of data/processed/records/*.csv (page-only columns left empty) plus API-only columns.
Seoul checkpoints: S1F, 1C, 2C, 3C, G3F, 4C, G1F (sj*Ord ranks, se*AccTime cumulative times), FIN
(ord, rcTime); API value 0 = checkpoint not passed -> empty. Fails, writing nothing, on any error.
Spec: data.go.kr swagger + reference docx (API214_1_한국마사회 경주성적정보.docx); notes/dataset_v1.md.
"""

import argparse
import csv
import hashlib
import json
import logging
import os
import re
import sys
import time
import urllib.parse
from datetime import datetime, timezone
from xml.etree import ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data/raw/records/api214")
OUT = os.path.join(ROOT, "data/processed/records_api")
PAGE_RECORDS = os.path.join(ROOT, "data/processed/records")
URL = "https://apis.data.go.kr/B551015/API214_1/RaceDetailResult_1"
KEY_ENV = "DATA_GO_KR_SERVICE_KEY"
NUM_ROWS = 50  # one page per race (Seoul fields are <= 16)
SLEEP_S = 0.5  # documented max 30 tps; dev key 3,000 calls/day
FATAL_CODES = {"20", "22", "30", "31", "32"}  # access denied, daily quota, key unknown/expired, IP
STOP_HTTP = {401, 403, 429}  # unauthorised, forbidden, rate limited: later requests would fail too
ENV_FILE = os.path.join(os.path.expanduser("~"), ".env")
MEET_NAMES = {"서울": 1, "제주": 2, "부경": 3, "부산경남": 3, "영천": 4}

# Seoul checkpoint -> (rank field, cumulative time field); FIN uses ord and rcTime.
SEOUL_CP = {
    "S1F": ("sjS1fOrd", "seS1fAccTime"), "1C": ("sj_1cOrd", "se_1cAccTime"),
    "2C": ("sj_2cOrd", "se_2cAccTime"), "3C": ("sj_3cOrd", "se_3cAccTime"),
    "G3F": ("sjG3fOrd", "seG3fAccTime"), "4C": ("sj_4cOrd", "se_4cAccTime"),
    "G1F": ("sjG1fOrd", "seG1fAccTime"),
}
RACE_COLS = ["race_key", "meet", "rcDate", "rcNo", "ilsu", "weather", "track", "post_time", "rank", "rcDist",
             "budam", "race_kind", "rating_band", "age_sex_cond", "special", "n_runners"]
RACE_API_ONLY = ["rcDay", "ageCond", "prizeCond", "rcName", "chaksun1", "chaksun2", "chaksun3", "chaksun4",
                 "chaksun5", "buga1", "buga2", "buga3"]
RUNNER_COLS = ["race_key", "ord", "ordBigo", "chulNo", "hrName", "hrNo", "name_origin", "sex", "age", "wgBudam",
               "rating", "jkName", "jkAllowance", "jkNo", "trName", "trNo", "owName", "owNo", "diffUnit", "wgHr",
               "winOdds", "plcOdds", "gear", "hrNameEn", "rcTime"]
RUNNER_API_ONLY = ["ord_raw", "wgJk", "birthday", "rankRise", "wgBudamBigo"]
CP_COLS = ["race_key", "chulNo", "checkpoint", "rank", "acc_time_s"]


class ApiError(RuntimeError):
    def __init__(self, msg, fatal=False):
        super().__init__(msg)
        self.fatal = fatal  # key/quota/permission errors: later requests would fail too


# ---------------------------------------------------------------- key handling

def _env_file_value(path, name):
    """Value of a KEY=VALUE line in path (commentary/llm.py load_api_key rules); '' when absent."""
    if not os.path.isfile(path):
        return ""
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = re.match(rf"^\s*(?:export\s+)?{re.escape(name)}\s*=\s*(.*)$", line.rstrip("\r\n"))
            if m:
                v = m.group(1).strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
                    v = v[1:-1]
                return v.strip()
    return ""


def load_key(env_path=None):
    """Environment first, then ~/.env. Returns None when absent. Never printed."""
    key = os.environ.get(KEY_ENV, "").strip() or _env_file_value(env_path or ENV_FILE, KEY_ENV)
    if not key:
        return None
    # data.go.kr issues an "Encoding" (URL-encoded) and a "Decoding" key; requests encodes again.
    return urllib.parse.unquote(key) if "%" in key else key


def scrub(text, key):
    """Remove the key (raw and URL-encoded forms) and any serviceKey query value from text."""
    text = str(text)
    if key:
        for form in {key, urllib.parse.quote(key, safe=""), urllib.parse.quote_plus(key)}:
            text = text.replace(form, "***")
    return re.sub(r"(?i)(servicekey=)[^&\s'\"]+", r"\1***", text)


class ScrubKeyFilter(logging.Filter):
    """Rewrites log records so the key never reaches a handler (urllib3 logs request URLs at DEBUG)."""

    def __init__(self, key):
        super().__init__()
        self.key = key

    def filter(self, record):
        record.msg, record.args = scrub(record.getMessage(), self.key), None
        if record.exc_info:
            record.exc_text = scrub(logging.Formatter().formatException(record.exc_info), self.key)
            record.exc_info = None
        if record.stack_info:
            record.stack_info = scrub(record.stack_info, self.key)
        return True


def _http_loggers():
    # logger filters do not apply to records propagated from child loggers, so each one gets the filter
    names = [n for n in list(logging.root.manager.loggerDict) if n.split(".")[0] in ("urllib3", "requests")]
    return [logging.getLogger(n) for n in sorted(set(names) | {"urllib3", "requests"})]


def strip_key(url):
    parts = urllib.parse.urlsplit(url)
    q = [(k, v) for k, v in urllib.parse.parse_qsl(parts.query, keep_blank_values=True) if k.lower() != "servicekey"]
    return urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(q)))


# ---------------------------------------------------------------- response parsing

def parse_response(body):
    """XML body -> (items as list of {field: text}, totalCount, pageNo, numOfRows). Raises ApiError."""
    try:
        root = ET.fromstring(body)
    except ET.ParseError as e:
        snippet = body[:200].decode("utf-8", "replace") if isinstance(body, bytes) else str(body)[:200]
        raise ApiError(f"not XML ({e}): {snippet!r}")
    if root.tag == "OpenAPI_ServiceResponse":  # gateway error envelope
        h = root.find("cmmMsgHeader")
        get = (lambda t: (h.findtext(t) or "").strip()) if h is not None else (lambda t: "")
        raise ApiError(f"gateway error {get('returnReasonCode')} {get('returnAuthMsg')} {get('errMsg')}".strip(),
                       fatal=True)
    code = (root.findtext("header/resultCode") or "").strip()
    if code not in ("00", "0"):
        raise ApiError(f"resultCode={code!r} resultMsg={(root.findtext('header/resultMsg') or '').strip()!r}",
                       fatal=code.lstrip("0") in FATAL_CODES)
    body_el = root.find("body")
    if body_el is None:
        raise ApiError("response has no body")
    items = [{c.tag: (c.text or "").strip() for c in it} for it in body_el.findall("items/item")]

    def num(tag):
        v = (body_el.findtext(tag) or "").strip()
        return int(v) if v.isdigit() else None

    return items, num("totalCount"), num("pageNo"), num("numOfRows")


def _z(v):
    """API 0 / '-' / '' -> '' (not passed / none)."""
    v = "" if v is None else str(v).strip()
    return "" if v in ("", "-") or re.fullmatch(r"0+(\.0+)?", v) else v


def _num(v):
    v = _z(v)
    if not v:
        return ""
    try:
        f = float(v)
    except ValueError:
        return v  # keep unexpected formats as-is; diff_records lists them
    return int(f) if f.is_integer() and "." not in v else round(f, 2)


def items_to_rows(race_key, items):
    """API items of one race -> (race row, runner rows, checkpoint rows) in the page-table columns."""
    meet, rc_date, rc_no = race_key.split("-")
    if not items:
        raise ApiError(f"{race_key}: no items")
    for it in items:
        if (it.get("rcDate"), int(it.get("rcNo") or 0)) != (rc_date, int(rc_no)):
            raise ApiError(f"{race_key}: item for {it.get('rcDate')} R{it.get('rcNo')}")
        m = (it.get("meet") or "").strip()
        code = MEET_NAMES.get(m) or (int(m) if m.isdigit() else None)
        if code is None:
            raise ApiError(f"{race_key}: unknown meet {m!r}")
        if code != int(meet):
            raise ApiError(f"{race_key}: item for meet {m!r}")
    chul = [(it.get("chulNo") or "").strip() for it in items]
    if not all(c.isdigit() and int(c) > 0 for c in chul):
        raise ApiError(f"{race_key}: bad chulNo {chul}")
    nums = [int(c) for c in chul]
    dup = sorted({n for n in nums if nums.count(n) > 1})
    if dup:
        raise ApiError(f"{race_key}: duplicate chulNo {dup}")
    if int(meet) != 1:
        raise ApiError(f"{race_key}: only Seoul (meet 1) checkpoint fields are mapped")
    a = items[0]
    race = {c: "" for c in RACE_COLS + RACE_API_ONLY}
    race.update({
        "race_key": race_key, "meet": int(meet), "rcDate": rc_date, "rcNo": int(rc_no), "ilsu": a.get("ilsu", ""),
        "weather": a.get("weather", ""), "track": a.get("track", ""), "rank": a.get("rank", ""),
        "rcDist": int(a["rcDist"]) if a.get("rcDist", "").isdigit() else a.get("rcDist", ""),
        "budam": a.get("budam", ""), "race_kind": a.get("rcName", ""), "rating_band": a.get("prizeCond", ""),
        "age_sex_cond": a.get("ageCond", ""), "n_runners": len(items),
    })
    for c in RACE_API_ONLY:
        race[c] = a.get(c, "")
    for c in ("ilsu", "weather", "track", "rank", "rcDist", "budam", "ageCond", "prizeCond", "rcName"):
        vals = {it.get(c, "") for it in items}
        if len(vals) > 1:
            raise ApiError(f"{race_key}: race field {c} differs between items: {sorted(vals)}")

    runners, cps = [], []
    for it in sorted(items, key=lambda x: int(x.get("chulNo") or 0)):
        ord_raw = it.get("ord", "")
        ord_ok = ord_raw.isdigit() and int(ord_raw) > 0
        r = {c: "" for c in RUNNER_COLS + RUNNER_API_ONLY}
        r.update({
            "race_key": race_key, "ord": int(ord_raw) if ord_ok else "", "ord_raw": ord_raw,
            "ordBigo": _z(it.get("ordBigo")), "chulNo": int(it["chulNo"]), "hrName": it.get("hrName", ""),
            "hrNo": it.get("hrNo", ""), "name_origin": it.get("name", ""), "sex": it.get("sex", ""),
            "age": it.get("age", ""), "wgBudam": _num(it.get("wgBudam")), "rating": _z(it.get("rating")),
            "jkName": it.get("jkName", ""), "jkAllowance": _z(it.get("wgJk")), "jkNo": it.get("jkNo", ""),
            "trName": it.get("trName", ""), "trNo": it.get("trNo", ""), "owName": it.get("owName", ""),
            "owNo": it.get("owNo", ""), "diffUnit": _z(it.get("diffUnit")), "wgHr": it.get("wgHr", ""),
            "winOdds": _num(it.get("winOdds")), "plcOdds": _num(it.get("plcOdds")), "gear": _z(it.get("hrTool")),
            "rcTime": _num(it.get("rcTime")),
        })
        for c in ("wgJk", "birthday", "rankRise", "wgBudamBigo"):
            r[c] = it.get(c, "")
        runners.append(r)
        for cp, (rk, tm) in SEOUL_CP.items():
            rank = _z(it.get(rk))
            cps.append({"race_key": race_key, "chulNo": r["chulNo"], "checkpoint": cp,
                        "rank": int(float(rank)) if rank else "", "acc_time_s": _num(it.get(tm))})
        cps.append({"race_key": race_key, "chulNo": r["chulNo"], "checkpoint": "FIN",
                    "rank": r["ord"], "acc_time_s": r["rcTime"]})
    return race, runners, cps


# ---------------------------------------------------------------- fetch

def default_races(lo=None, hi=None, meet="1", index=None):
    import pandas as pd
    if lo:
        idx = pd.read_csv(index or os.path.join(ROOT, "data/processed/video_index.csv"), dtype=str)
        sel = idx[(idx.rc_date >= lo) & (idx.rc_date <= (hi or lo)) & (idx.meet == meet)]
        return sorted(set(sel.race_key))
    races = pd.read_csv(os.path.join(PAGE_RECORDS, "races.csv"), dtype=str)
    return sorted(k for k in races.race_key if k.startswith(f"{meet}-"))


def request_params(race_key, page):
    meet, rc_date, rc_no = race_key.split("-")
    return {"pageNo": str(page), "numOfRows": str(NUM_ROWS), "meet": meet, "rc_date": rc_date,
            "rc_no": str(int(rc_no)), "_type": "xml"}


def _read(path):
    with open(path, "rb") as f:
        return f.read()


def page_path(raw_dir, race_key, page):
    return os.path.join(raw_dir, f"{race_key}.p{page}.xml")


def fetch(keys, raw_dir=RAW, dry_run=False, force=False, session=None, sleep_s=SLEEP_S):
    key = load_key()
    print(f"{KEY_ENV}: {'set' if key else 'missing'}; races: {len(keys)}; raw dir: {os.path.relpath(raw_dir, ROOT)}")
    if dry_run:
        for k in keys:
            p = page_path(raw_dir, k, 1)
            state = "exists, skip" if os.path.exists(p) and not force else "fetch"
            print(f"  {k}: GET {URL}?{urllib.parse.urlencode(request_params(k, 1))}&serviceKey=*** "
                  f"-> {os.path.relpath(p, ROOT)} [{state}]")
        print("dry run: no request sent")
        return 0
    if not key:
        sys.exit(f"{KEY_ENV} is not set (environment or ~/.env); nothing fetched")
    import requests  # also creates the urllib3 loggers that get the scrub filter
    flt = ScrubKeyFilter(key)
    loggers = _http_loggers()
    for lg in loggers:
        lg.addFilter(flt)
    try:
        return _fetch(keys, raw_dir, force, session or requests.Session(), sleep_s, key)
    finally:
        for lg in loggers:
            lg.removeFilter(flt)


def _fetch(keys, raw_dir, force, sess, sleep_s, key):
    os.makedirs(raw_dir, exist_ok=True)
    n_new = n_skip = 0
    failed = []
    stop = False
    for k in keys:
        if stop:
            print(f"  stopped before {k}: key-level or rate-limit error (see FAILED below)")
            break
        page, got, total = 1, 0, None
        while True:
            path = page_path(raw_dir, k, page)
            if os.path.exists(path) and not force:
                try:
                    items, total, _, _ = parse_response(_read(path))
                except Exception as e:  # reported for this race; the run goes on
                    failed.append((k, page, scrub(f"saved page {os.path.basename(path)} unreadable "
                                                  f"({type(e).__name__}: {e}); re-fetch with --force", key)))
                    break
                n_skip += 1
            else:
                params = request_params(k, page)
                try:
                    resp = sess.get(URL, params={"serviceKey": key, **params}, timeout=30)
                    body = resp.content
                    items, total, _, _ = parse_response(body) if resp.status_code == 200 else ([], None, None, None)
                    if resp.status_code != 200:
                        raise ApiError(f"HTTP {resp.status_code}: {body[:200].decode('utf-8', 'replace')!r}",
                                       fatal=resp.status_code in STOP_HTTP)
                except Exception as e:  # never let the key reach a log line
                    failed.append((k, page, scrub(f"{type(e).__name__}: {e}", key)))
                    if getattr(e, "fatal", False):
                        stop = True
                    break
                with open(path + ".tmp", "wb") as f:
                    f.write(body)
                os.replace(path + ".tmp", path)
                side = {"race_key": k, "page": page, "url": strip_key(resp.url), "params": params,
                        "http_status": resp.status_code, "bytes": len(body),
                        "sha256": hashlib.sha256(body).hexdigest(),
                        "fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
                with open(path[:-4] + ".json", "w") as f:
                    json.dump(side, f, indent=1, ensure_ascii=False)
                n_new += 1
                time.sleep(sleep_s)
            got += len(items)
            if total is None or got >= total or not items:
                break
            page += 1
        print(f"  {k}: {got} items" + (f" of {total}" if total is not None else ""), flush=True)
    print(f"pages fetched={n_new} skipped(existing)={n_skip} failed={len(failed)}")
    for k, p, e in failed:
        print(f"  FAILED {k} p{p}: {e}", file=sys.stderr)
    return 1 if failed else 0


# ---------------------------------------------------------------- parse

def write_csv(path, rows, cols):
    with open(path + ".tmp", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    os.replace(path + ".tmp", path)


def parse_all(raw_dir=RAW, out_dir=OUT):
    pages = {}
    for fn in sorted(os.listdir(raw_dir)) if os.path.isdir(raw_dir) else []:
        m = re.fullmatch(r"(\d-\d{8}-\d{2})\.p(\d+)\.xml", fn)
        if m:
            pages.setdefault(m[1], []).append((int(m[2]), os.path.join(raw_dir, fn)))
    races, runners, cps, failed = [], [], [], []
    for k, plist in sorted(pages.items()):
        try:
            items, total = [], None
            for _, p in sorted(plist):
                its, total, _, _ = parse_response(_read(p))
                items += its
            if total is not None and len(items) != total:
                raise ApiError(f"{len(items)} items saved, totalCount={total} (missing pages)")
            a, b, c = items_to_rows(k, items)
        except Exception as e:
            failed.append((k, f"{type(e).__name__}: {e}"))
            continue
        races.append(a); runners += b; cps += c
    print(f"races={len(races)} runners={len(runners)} checkpoints={len(cps)} failed={len(failed)}")
    if failed or not races:
        for k, e in failed:
            print(f"  FAILED {k}: {e}", file=sys.stderr)
        sys.exit(f"{len(failed)} race(s) failed or nothing to parse; {out_dir} not updated")
    os.makedirs(out_dir, exist_ok=True)
    write_csv(os.path.join(out_dir, "races.csv"), races, RACE_COLS + RACE_API_ONLY)
    write_csv(os.path.join(out_dir, "runners.csv"), runners, RUNNER_COLS + RUNNER_API_ONLY)
    write_csv(os.path.join(out_dir, "checkpoints.csv"), cps, CP_COLS)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--from", dest="lo")
    f.add_argument("--to", dest="hi")
    f.add_argument("--race", nargs="*", default=[])
    f.add_argument("--meet", default="1")
    f.add_argument("--index", help="video index CSV for --from/--to (default data/processed/video_index.csv)")
    f.add_argument("--raw-dir", default=RAW)
    f.add_argument("--dry-run", action="store_true")
    f.add_argument("--force", action="store_true")
    p = sub.add_parser("parse")
    p.add_argument("--raw-dir", default=RAW)
    p.add_argument("--out-dir", default=OUT)
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        keys = a.race or default_races(a.lo, a.hi, a.meet, a.index)
        bad = [k for k in keys if not re.fullmatch(r"\d-\d{8}-\d{2}", k)]
        if bad:
            sys.exit(f"bad race keys: {bad}")
        return fetch(keys, a.raw_dir, a.dry_run, a.force)
    return parse_all(a.raw_dir, a.out_dir)


if __name__ == "__main__":
    sys.exit(main())
