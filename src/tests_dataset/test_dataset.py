"""Tests for src/kra_api.py, src/diff_records.py, src/freeze_dataset.py and src/dataset.py.

Run: uv run python -I -W error::ResourceWarning src/tests_dataset/test_dataset.py
No network: fetch is tested with fake sessions. The freeze tests use the real processed tables and hash
the two real mp4s of their races (about 1 s per build).
"""

import contextlib
import dataclasses
import hashlib
import importlib.util
import io
import json
import logging
import os
import sys
import tempfile
import unittest
import urllib.parse
from xml.etree import ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)

import pandas as pd

import dataset
import diff_records
import freeze_dataset
import kra_api

PAGE = os.path.join(ROOT, "data/processed/records")
NO_ENV_FILE = os.path.join(HERE, "fixtures", "no-such-dir", ".env")


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def write_bytes(path, data):
    with open(path, "wb") as f:
        f.write(data)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)


def sha256(path):
    return hashlib.sha256(read_bytes(path)).hexdigest()


SAMPLE = read_bytes(os.path.join(HERE, "fixtures/api214_1_doc_sample.xml"))
FAKE_KEY = "AbC+dEf/gh==TESTKEY"


def sample_with(**repl):
    """Documented sample with some <tag>value</tag> replaced (str.replace on the exact element)."""
    s = SAMPLE.decode("utf-8")
    for tag, (old, new) in repl.items():
        a, b = f"<{tag}>{old}</{tag}>", f"<{tag}>{new}</{tag}>"
        assert a in s, a
        s = s.replace(a, b)
    return s.encode("utf-8")


ONE_ITEM = sample_with(totalCount=("14", "1"))


class FakeResp:
    def __init__(self, body, url, status=200):
        self.content, self.url, self.status_code = body, url, status


class FakeSession:
    def __init__(self, pages, status=200):
        self.pages, self.calls, self.status = pages, [], status

    def get(self, url, params=None, timeout=None):
        self.calls.append(dict(params))
        q = "&".join(f"{k}={v}" for k, v in params.items())
        return FakeResp(self.pages.get(int(params["pageNo"]), b"error"), f"{url}?{q}", self.status)


class NoNetwork:
    def get(self, *a, **k):
        raise AssertionError("network call in dry run")


@contextlib.contextmanager
def mock_env(value, env_file=None):
    """Key in the environment (None = unset) and the ~/.env stand-in (default: a missing file)."""
    old = os.environ.pop(kra_api.KEY_ENV, None)
    old_file = kra_api.ENV_FILE
    kra_api.ENV_FILE = env_file or NO_ENV_FILE
    if value is not None:
        os.environ[kra_api.KEY_ENV] = value
    try:
        yield
    finally:
        kra_api.ENV_FILE = old_file
        os.environ.pop(kra_api.KEY_ENV, None)
        if old is not None:
            os.environ[kra_api.KEY_ENV] = old


def run_fetch(keys, raw, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        rc = kra_api.fetch(keys, raw, sleep_s=0, **kw)
    return rc, buf.getvalue()


# ---------------------------------------------------------------- API214_1 parser


class TestApiParser(unittest.TestCase):
    def test_doc_sample(self):
        items, total, page, nrows = kra_api.parse_response(SAMPLE)
        self.assertEqual((len(items), total, page, nrows), (1, 14, 1, 10))
        race, runners, cps = kra_api.items_to_rows("1-20220220-01", items)
        self.assertEqual({k: race[k] for k in ("rcDist", "rank", "budam", "race_kind", "rating_band", "age_sex_cond",
                                                "weather", "track", "ilsu", "n_runners", "rcDay", "chaksun1")},
                         {"rcDist": 1200, "rank": "국6등급", "budam": "별정A", "race_kind": "일반", "rating_band": "R0~0",
                          "age_sex_cond": "3세", "weather": "맑음", "track": "건조 (2%)", "ilsu": "12", "n_runners": 1,
                          "rcDay": "일요일", "chaksun1": "22000000"})
        r = runners[0]
        self.assertEqual((r["chulNo"], r["ord"], r["hrNo"], r["hrName"], r["rcTime"], r["winOdds"], r["plcOdds"],
                          r["gear"], r["ordBigo"], r["diffUnit"], r["rating"], r["jkAllowance"], r["wgHr"]),
                         (11, 1, "0044233", "은혜", 75.9, 4.6, 1.7, "망사눈,혀끈", "", "", "", "", "502(-2)"))
        got = {c["checkpoint"]: (c["rank"], c["acc_time_s"]) for c in cps}
        self.assertEqual(got, {"S1F": (1, 13.6), "1C": ("", ""), "2C": ("", ""), "3C": (1, 24.3), "G3F": (1, 36.6),
                               "4C": (1, 43), "G1F": (1, 62.1), "FIN": (1, 75.9)})
        self.assertEqual(list(runners[0])[:len(kra_api.RUNNER_COLS)], kra_api.RUNNER_COLS)

    def test_columns_match_page_tables(self):
        for name, cols in (("races", kra_api.RACE_COLS), ("runners", kra_api.RUNNER_COLS),
                           ("checkpoints", kra_api.CP_COLS)):
            page_cols = list(pd.read_csv(os.path.join(PAGE, f"{name}.csv"), nrows=0).columns)
            self.assertEqual([c for c in cols if c not in page_cols], [], name)

    def test_errors(self):
        gw = (b"<OpenAPI_ServiceResponse><cmmMsgHeader><errMsg>SERVICE ERROR</errMsg><returnAuthMsg>"
              b"SERVICE_KEY_IS_NOT_REGISTERED_ERROR</returnAuthMsg><returnReasonCode>30</returnReasonCode>"
              b"</cmmMsgHeader></OpenAPI_ServiceResponse>")
        with self.assertRaisesRegex(kra_api.ApiError, "30 SERVICE_KEY_IS_NOT_REGISTERED_ERROR"):
            kra_api.parse_response(gw)
        with self.assertRaisesRegex(kra_api.ApiError, "resultCode='22'"):
            kra_api.parse_response(sample_with(resultCode=("00", "22")))
        with self.assertRaisesRegex(kra_api.ApiError, "not XML"):
            kra_api.parse_response(b"Unauthorized")
        items = kra_api.parse_response(SAMPLE)[0]
        with self.assertRaisesRegex(kra_api.ApiError, "item for"):
            kra_api.items_to_rows("1-20220220-02", items)
        with self.assertRaisesRegex(kra_api.ApiError, "item for meet '제주'"):
            kra_api.items_to_rows("1-20220220-01", kra_api.parse_response(sample_with(meet=("서울", "제주")))[0])

    def test_unknown_meet_and_duplicate_saddle_numbers(self):
        for meet in ("광주", ""):
            with self.assertRaisesRegex(kra_api.ApiError, "unknown meet"):
                kra_api.items_to_rows("1-20220220-01", kra_api.parse_response(sample_with(meet=("서울", meet)))[0])
        items = kra_api.parse_response(SAMPLE)[0]
        self.assertEqual(kra_api.items_to_rows("1-20220220-01", [{**items[0], "meet": "1"}])[0]["meet"], 1)
        with self.assertRaisesRegex(kra_api.ApiError, r"duplicate chulNo \[11\]"):
            kra_api.items_to_rows("1-20220220-01", items + [dict(items[0], hrNo="0099999")])
        with self.assertRaisesRegex(kra_api.ApiError, "bad chulNo"):
            kra_api.items_to_rows("1-20220220-01", [{**items[0], "chulNo": ""}])

    def test_unplaced_runner(self):
        body = sample_with(ord=("1", "0"), ordBigo=("-", "주행중지"), rcTime=("75.9", "0"), sjG1fOrd=("1", "0"))
        _, runners, cps = kra_api.items_to_rows("1-20220220-01", kra_api.parse_response(body)[0])
        self.assertEqual((runners[0]["ord"], runners[0]["ordBigo"], runners[0]["rcTime"]), ("", "주행중지", ""))
        fin = [c for c in cps if c["checkpoint"] in ("G1F", "FIN")]
        self.assertEqual([(c["rank"], c["acc_time_s"]) for c in fin], [("", 62.1), ("", "")])


# ---------------------------------------------------------------- key handling and fetch


class TestKeyHygiene(unittest.TestCase):
    def test_scrub_and_strip(self):
        enc = urllib.parse.quote(FAKE_KEY, safe="")
        msg = f"GET https://x/y?serviceKey={enc}&pageNo=1 failed for {FAKE_KEY}"
        out = kra_api.scrub(msg, FAKE_KEY)
        self.assertNotIn(FAKE_KEY, out)
        self.assertNotIn(enc, out)
        self.assertEqual(kra_api.strip_key(f"https://x/y?pageNo=1&serviceKey={enc}&rc_no=3"), "https://x/y?pageNo=1&rc_no=3")
        self.assertEqual(kra_api.scrub("ServiceKey=abc&x=1", None), "ServiceKey=***&x=1")

    def test_encoded_key_is_decoded(self):
        with mock_env(urllib.parse.quote(FAKE_KEY, safe="")):  # the portal's "Encoding" key
            self.assertEqual(kra_api.load_key(), FAKE_KEY)
        with mock_env(FAKE_KEY):  # the "Decoding" key
            self.assertEqual(kra_api.load_key(), FAKE_KEY)

    def test_key_from_env_file(self):
        with tempfile.TemporaryDirectory() as td:
            env = os.path.join(td, ".env")
            with open(env, "w") as f:
                f.write(f"OTHER=1\nexport {kra_api.KEY_ENV}='{FAKE_KEY}'\n")
            with mock_env(None, env):
                self.assertEqual(kra_api.load_key(), FAKE_KEY)
                rc, out = run_fetch(["1-20261101-01"], os.path.join(td, "raw"), dry_run=True, session=NoNetwork())
                self.assertEqual(rc, 0)
                self.assertIn(f"{kra_api.KEY_ENV}: set", out)
                self.assertNotIn("TESTKEY", out)
            with mock_env("from-environment", env):  # environment first
                self.assertEqual(kra_api.load_key(), "from-environment")
            with mock_env(None):
                self.assertIsNone(kra_api.load_key())
                with self.assertRaisesRegex(SystemExit, "environment or ~/.env"):
                    run_fetch(["1-20261101-01"], os.path.join(td, "raw"), session=NoNetwork())

    def test_fetch_paging_no_key_leak(self):
        page2 = sample_with(chulNo=("11", "3"), ord=("1", "2"), pageNo=("1", "2"), hrNo=("0044233", "0044234"))
        p1 = sample_with(totalCount=("14", "2"))
        p2 = page2.replace(b"<totalCount>14</totalCount>", b"<totalCount>2</totalCount>")
        sess = FakeSession({1: p1, 2: p2})
        with tempfile.TemporaryDirectory() as td, mock_env(FAKE_KEY):
            raw, out = os.path.join(td, "raw"), os.path.join(td, "out")
            rc, log = run_fetch(["1-20220220-01"], raw, session=sess)
            self.assertEqual(rc, 0)
            self.assertEqual([c["pageNo"] for c in sess.calls], ["1", "2"])
            self.assertEqual(sess.calls[0]["serviceKey"], FAKE_KEY)
            saved = sorted(os.listdir(raw))
            self.assertEqual(saved, ["1-20220220-01.p1.json", "1-20220220-01.p1.xml",
                                     "1-20220220-01.p2.json", "1-20220220-01.p2.xml"])
            for fn in saved:
                self.assertNotIn(b"TESTKEY", read_bytes(os.path.join(raw, fn)), fn)
            self.assertNotIn("TESTKEY", log)
            side = read_json(os.path.join(raw, "1-20220220-01.p1.json"))
            self.assertNotIn("serviceKey", side["url"])
            with contextlib.redirect_stdout(io.StringIO()):
                kra_api.parse_all(raw, out)
            runners = pd.read_csv(os.path.join(out, "runners.csv"), dtype=str)
            self.assertEqual(sorted(runners.chulNo.astype(int)), [3, 11])
            self.assertEqual(len(pd.read_csv(os.path.join(out, "checkpoints.csv"))), 16)
            # re-run: existing pages are skipped, no new request
            sess.calls.clear()
            run_fetch(["1-20220220-01"], raw, session=sess)
            self.assertEqual(sess.calls, [])

    def test_fetch_error_is_scrubbed(self):
        class Boom:
            def get(self, url, params=None, timeout=None):
                raise ConnectionError(f"cannot reach {url}?serviceKey={params['serviceKey']}")
        with tempfile.TemporaryDirectory() as td, mock_env(FAKE_KEY):
            rc, log = run_fetch(["1-20220220-01"], td, session=Boom())
            self.assertEqual(rc, 1)
            self.assertIn("ConnectionError", log)
            self.assertNotIn("TESTKEY", log)
            self.assertEqual(os.listdir(td), [])

    def test_fetch_stops_on_key_error(self):
        gw = (b"<OpenAPI_ServiceResponse><cmmMsgHeader><errMsg>SERVICE ERROR</errMsg><returnAuthMsg>"
              b"SERVICE_KEY_IS_NOT_REGISTERED_ERROR</returnAuthMsg><returnReasonCode>30</returnReasonCode>"
              b"</cmmMsgHeader></OpenAPI_ServiceResponse>")
        sess = FakeSession({1: gw})
        with tempfile.TemporaryDirectory() as td, mock_env(FAKE_KEY):
            rc, log = run_fetch(["1-20261101-01", "1-20261101-02"], td, session=sess)
            self.assertEqual((rc, len(sess.calls)), (1, 1))
            self.assertIn("SERVICE_KEY_IS_NOT_REGISTERED_ERROR", log)
            self.assertEqual(os.listdir(td), [])

    def test_fetch_stops_on_http_401_403_429_only(self):
        for status in (401, 403, 429):
            sess = FakeSession({}, status=status)
            with tempfile.TemporaryDirectory() as td, mock_env(FAKE_KEY):
                rc, log = run_fetch(["1-20261101-01", "1-20261101-02"], td, session=sess)
            self.assertEqual((rc, len(sess.calls)), (1, 1), status)
            self.assertIn(f"HTTP {status}", log)
            self.assertIn("stopped before 1-20261101-02", log)
        sess = FakeSession({}, status=500)  # server error: the next race is still tried
        with tempfile.TemporaryDirectory() as td, mock_env(FAKE_KEY):
            rc, log = run_fetch(["1-20261101-01", "1-20261101-02"], td, session=sess)
        self.assertEqual((rc, len(sess.calls)), (1, 2))

    def test_corrupt_saved_page_reported_per_race(self):
        sess = FakeSession({1: ONE_ITEM})
        with tempfile.TemporaryDirectory() as td, mock_env(FAKE_KEY):
            write_bytes(os.path.join(td, "1-20261101-01.p1.xml"), b"<response><header>trunc")
            rc, log = run_fetch(["1-20261101-01", "1-20261101-02"], td, session=sess)
            self.assertEqual(rc, 1)
            self.assertEqual([c["rc_no"] for c in sess.calls], ["2"])  # race 02 still fetched
            self.assertIn("FAILED 1-20261101-01 p1: saved page 1-20261101-01.p1.xml unreadable", log)
            self.assertTrue(os.path.exists(os.path.join(td, "1-20261101-02.p1.xml")))
            self.assertNotIn("TESTKEY", log)

    def test_urllib3_log_records_scrubbed(self):
        enc = urllib.parse.quote(FAKE_KEY, safe="")

        class LoggingSession(FakeSession):  # logs like urllib3 does at DEBUG / on retries
            def get(self, url, params=None, timeout=None):
                logging.getLogger("urllib3.connectionpool").debug(
                    '%s://%s:%s "%s %s %s" %s %s', "https", "apis.data.go.kr", 443, "GET",
                    f"/B551015/API214_1/RaceDetailResult_1?serviceKey={enc}&pageNo=1", "HTTP/1.1", 200, 10)
                logging.getLogger("urllib3").warning("retrying with %s", params["serviceKey"])
                return super().get(url, params, timeout)

        buf = io.StringIO()
        handler = logging.StreamHandler(buf)
        root, ul = logging.getLogger(), logging.getLogger("urllib3")
        levels = (root.level, ul.level)
        root.addHandler(handler)
        root.setLevel(logging.DEBUG)
        ul.setLevel(logging.DEBUG)
        try:
            with tempfile.TemporaryDirectory() as td, mock_env(FAKE_KEY):
                rc, _ = run_fetch(["1-20220220-01"], td, session=LoggingSession({1: ONE_ITEM}))
        finally:
            root.removeHandler(handler)
            root.setLevel(levels[0])
            ul.setLevel(levels[1])
        log = buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn("serviceKey=***", log)
        self.assertIn("retrying with ***", log)
        self.assertNotIn("TESTKEY", log)
        self.assertNotIn(enc, log)
        self.assertFalse([f for lg in kra_api._http_loggers() for f in lg.filters
                          if isinstance(f, kra_api.ScrubKeyFilter)])  # removed after the run

    def test_dry_run(self):
        for key in (FAKE_KEY, None):
            with tempfile.TemporaryDirectory() as td, mock_env(key):
                rc, out = run_fetch(["1-20261101-01", "1-20261108-03"], td, dry_run=True, session=NoNetwork())
                self.assertEqual(rc, 0)
                self.assertIn("rc_date=20261108&rc_no=3", out)
                self.assertIn("serviceKey=***", out)
                self.assertIn("set" if key else "missing", out)
                self.assertNotIn("TESTKEY", out)
                self.assertEqual(os.listdir(td), [])

    def test_parse_refuses_missing_pages(self):
        with tempfile.TemporaryDirectory() as td:
            write_bytes(os.path.join(td, "1-20220220-01.p1.xml"), SAMPLE)  # totalCount 14, 1 item
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    kra_api.parse_all(td, os.path.join(td, "out"))
            self.assertFalse(os.path.exists(os.path.join(td, "out")))


# ---------------------------------------------------------------- diff


def make_api(td, keys, name="api"):
    """API-shaped copy of the page tables for some races (API value formats, otherwise identical)."""
    api = os.path.join(td, name)
    os.makedirs(api)
    for t in ("races", "runners", "checkpoints"):
        df = pd.read_csv(os.path.join(PAGE, f"{t}.csv"), dtype=str, keep_default_na=False)
        df = df[df.race_key.isin(keys)].copy()
        if t == "runners":
            df["age"] = df.age.str.rstrip("세")
            df["wgBudam"] = df.wgBudam.str.lstrip("*")
            df["name_origin"] = df.name_origin.map({"한": "한국", "미": "미국"}).fillna(df.name_origin)
            df["ordBigo"] = df.ordBigo.str.removeprefix("unplaced:")
            df["jkAllowance"] = df.jkAllowance.str.lstrip("-")
        if t == "races":
            df["age_sex_cond"] = df.age_sex_cond.str.split().str[0]
        df.to_csv(os.path.join(api, f"{t}.csv"), index=False)
    return PAGE, api


def edit_csv(path, fn):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df = fn(df)
    df.to_csv(path, index=False)


ORIGIN = {"한": "한국", "미": "미국", "호": "호주", "뉴": "뉴질랜드", "일": "일본"}


def api_xml(race_key, dup):
    """API214_1 response body built from the page tables of one race, in the API's formats: '43.0' times,
    '0' = not passed / none, '-' = empty text, age '3', origin '한국', weight without '*', allowance unsigned.
    Checkpoints the timeline marks duplicate_of=S1F are 0 in the API (the page repeats S1F there)."""
    rd = lambda t: pd.read_csv(os.path.join(PAGE, f"{t}.csv"), dtype=str, keep_default_na=False)
    rc = rd("races").set_index("race_key").loc[race_key]
    ru = rd("runners").query("race_key == @race_key")
    cp = {(r.chulNo, r.checkpoint): (r.rank, r.acc_time_s) for r in rd("checkpoints").query("race_key == @race_key")
          .itertuples()}
    t1 = lambda v: f"{float(v):.1f}" if v else "0"
    root = ET.Element("response")
    h = ET.SubElement(root, "header")
    ET.SubElement(h, "resultCode").text, ET.SubElement(h, "resultMsg").text = "00", "NORMAL SERVICE."
    body = ET.SubElement(root, "body")
    items = ET.SubElement(body, "items")
    for r in ru.itertuples():
        it = {"meet": "서울", "rcDate": rc.rcDate, "rcNo": rc.rcNo, "ilsu": rc.ilsu, "weather": rc.weather,
              "track": rc.track, "rank": rc["rank"], "rcDist": rc.rcDist, "budam": rc.budam, "rcName": rc.race_kind,
              "prizeCond": rc.rating_band, "ageCond": rc.age_sex_cond.split()[0], "chulNo": r.chulNo,
              "ord": r.ord or "0", "ordBigo": r.ordBigo.removeprefix("unplaced:") or "-", "hrName": r.hrName,
              "hrNo": r.hrNo, "name": ORIGIN[r.name_origin], "sex": r.sex, "age": r.age.rstrip("세"),
              "wgBudam": t1(r.wgBudam.lstrip("*")), "wgBudamBigo": "*" if r.wgBudam.startswith("*") else "-",
              "rating": r.rating or "0", "jkName": r.jkName,
              "wgJk": f"{abs(float(r.jkAllowance)):.1f}" if r.jkAllowance else "0", "jkNo": r.jkNo,
              "trName": r.trName, "trNo": r.trNo, "owName": r.owName, "owNo": r.owNo, "diffUnit": r.diffUnit or "-",
              "wgHr": r.wgHr, "winOdds": t1(r.winOdds), "plcOdds": t1(r.plcOdds), "hrTool": r.gear or "-",
              "rcTime": t1(r.rcTime)}
        for name, (rk, tm) in kra_api.SEOUL_CP.items():
            rank, acc = ("", "") if (race_key, name) in dup else cp[(r.chulNo, name)]
            it[rk], it[tm] = rank or "0", t1(acc)
        e = ET.SubElement(items, "item")
        for k, v in it.items():
            ET.SubElement(e, k).text = str(v)
    for k, v in (("numOfRows", "50"), ("pageNo", "1"), ("totalCount", str(len(ru)))):
        ET.SubElement(body, k).text = v
    return ET.tostring(root, encoding="utf-8")


class TestDiff(unittest.TestCase):
    KEYS = ["1-20261101-01", "1-20261108-03"]

    def test_identical_after_normalisation(self):
        with tempfile.TemporaryDirectory() as td:
            page, api = make_api(td, self.KEYS)
            d = diff_records.compare(page, api)
            self.assertEqual(len(d), 0, d.head().to_string())

    def test_lists_every_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            page, api = make_api(td, self.KEYS)
            ru = pd.read_csv(os.path.join(api, "runners.csv"), dtype=str, keep_default_na=False)
            ru.loc[(ru.race_key == "1-20261101-01") & (ru.ord == "1"), "rcTime"] = "61.8"
            ru.to_csv(os.path.join(api, "runners.csv"), index=False)
            cp = pd.read_csv(os.path.join(api, "checkpoints.csv"), dtype=str, keep_default_na=False)
            sel = (cp.race_key == "1-20261108-03") & (cp.checkpoint == "G1F")
            cp.loc[sel, "acc_time_s"] = (cp.loc[sel, "acc_time_s"].astype(float) + 0.6).round(1).astype(str)
            cp = cp[~((cp.race_key == "1-20261108-03") & (cp.chulNo == "1") & (cp.checkpoint == "FIN"))]
            cp.to_csv(os.path.join(api, "checkpoints.csv"), index=False)
            d = diff_records.compare(page, api)
            n_g1f = int(sel.sum())
            self.assertEqual(len(d), 1 + n_g1f + 1)
            self.assertEqual(d[d.table == "runners"][["race_key", "field", "page", "api"]].values.tolist(),
                             [["1-20261101-01", "rcTime", "61.6", "61.8"]])
            self.assertEqual(sorted(d[(d.table == "checkpoints") & (d.field == "(row)")].chulNo), ["1"])
            out = os.path.join(td, "diff.csv")
            with contextlib.redirect_stdout(io.StringIO()):
                rc = diff_records.main(["--page-dir", page, "--api-dir", api, "--out", out, "--strict"])
            self.assertEqual(rc, 1)
            s = read_json(out + ".summary.json")
            w = s["watch"]["1-20261101-01"]
            self.assertEqual((w["page_furlong_total"], w["api_winner"][0]["rcTime"]), ("1:01.8", "61.8"))
            self.assertEqual(s["watch"]["1-20261108-03"]["time_diff_api_minus_page_s"]["max_abs"], 0.6)
            # summary: compared races, input hashes, counts per race
            self.assertEqual(s["races_compared"], self.KEYS)
            self.assertEqual(sorted(s["inputs"]), ["api_checkpoints", "api_races", "api_runners", "page_checkpoints",
                                                   "page_races", "page_runners", "timeline"])
            self.assertEqual(s["inputs"]["page_races"], {"path": "data/processed/records/races.csv",
                                                         "sha256": sha256(os.path.join(PAGE, "races.csv"))})
            self.assertEqual(s["inputs"]["api_runners"]["sha256"], sha256(os.path.join(api, "runners.csv")))
            self.assertEqual(s["mismatches_by_race"], {"1-20261101-01": {"runners.rcTime": 1},
                                                       "1-20261108-03": {"checkpoints.acc_time_s": n_g1f,
                                                                         "checkpoints.(row)": 1}})

    def test_api_rows_missing_for_a_compared_race(self):
        with tempfile.TemporaryDirectory() as td:
            page, api = make_api(td, self.KEYS)
            edit_csv(os.path.join(api, "checkpoints.csv"), lambda df: df[df.race_key != "1-20261108-03"])
            d = diff_records.compare(page, api)  # page rows of that race are still compared
            self.assertEqual(set(d.field), {"(row)"})
            self.assertEqual(set(d.race_key), {"1-20261108-03"})

    def test_missing_compared_field_raises(self):
        with tempfile.TemporaryDirectory() as td:
            page, api = make_api(td, self.KEYS)
            edit_csv(os.path.join(api, "runners.csv"), lambda df: df.drop(columns=["winOdds"]))
            with self.assertRaisesRegex(ValueError, r"api runners.csv lacks compared columns \['winOdds'\]"):
                diff_records.compare(page, api)

    def test_duplicate_rows_tagged(self):
        with tempfile.TemporaryDirectory() as td:
            page, api = make_api(td, ["1-20261101-01"])  # timeline: 3C duplicate_of S1F

            def f(df):
                df.loc[(df.checkpoint == "3C"), ["rank", "acc_time_s"]] = ""
                df.loc[(df.checkpoint == "S1F") & (df.chulNo == "5"), "acc_time_s"] = "13.8"
                return df
            edit_csv(os.path.join(api, "checkpoints.csv"), f)
            d = diff_records.compare(page, api)
            self.assertEqual(len(d[d.checkpoint == "3C"]), 2 * 11)
            self.assertEqual(set(d[d.checkpoint == "3C"].duplicate_of), {"S1F"})
            self.assertEqual(d[d.checkpoint == "S1F"][["chulNo", "duplicate_of"]].values.tolist(), [["5", ""]])
            out = os.path.join(td, "diff.csv")
            with contextlib.redirect_stdout(io.StringIO()):
                diff_records.main(["--page-dir", page, "--api-dir", api, "--out", out])
            s = read_json(out + ".summary.json")
            self.assertEqual(s["mismatches_by_race"], {"1-20261101-01": {"checkpoints.acc_time_s": 1}})
            self.assertEqual(s["unscored_duplicate_by_race"],
                             {"1-20261101-01": {"checkpoints.acc_time_s": 11, "checkpoints.rank": 11}})

    def test_end_to_end_api_formats(self):
        """API-formatted bodies -> parse_response -> items_to_rows -> CSV -> compare -> api_check."""
        keys = ["1-20261101-01", "1-20261101-02", "1-20261101-04", "1-20261107-03"]  # dup 3C, unplaced, '*52.5'
        dup = diff_records.duplicates(diff_records.TIMELINE)
        with tempfile.TemporaryDirectory() as td:
            raw, api = os.path.join(td, "raw"), os.path.join(td, "api")
            os.makedirs(raw)
            for k in keys:
                write_bytes(os.path.join(raw, f"{k}.p1.xml"), api_xml(k, dup))
            body = read_bytes(os.path.join(raw, "1-20261101-01.p1.xml")).decode("utf-8")
            self.assertIn("<seG3fAccTime>24.2</seG3fAccTime>", body)
            self.assertIn("<se_1cAccTime>0</se_1cAccTime>", body)
            self.assertIn("<ordBigo>-</ordBigo>", body)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(kra_api.parse_all(raw, api), 0)
            d = diff_records.compare(PAGE, api)
            scored = d[d.duplicate_of == ""]
            self.assertEqual(len(scored), 0, scored.head(10).to_string())
            n_dup = {k: sum(r["race_key"] == k for r in csv_rows(os.path.join(PAGE, "runners.csv")))
                     for k in ("1-20261101-01", "1-20261107-03")}
            unscored = d[d.duplicate_of != ""]
            self.assertEqual(sorted(set(zip(unscored.race_key, unscored.checkpoint))),
                             [("1-20261101-01", "3C"), ("1-20261107-03", "1C")])
            # unplaced runner of 1-20261107-03 has no page checkpoint values -> no 1C mismatch for it
            self.assertEqual(len(unscored), 2 * (n_dup["1-20261101-01"] + n_dup["1-20261107-03"] - 1))
            out = os.path.join(api, "diff_vs_page.csv")
            with contextlib.redirect_stdout(io.StringIO()):
                diff_records.main(["--api-dir", api, "--out", out])
            chk = freeze_dataset.api_check(keys, freeze_dataset.source_hashes(), out + ".summary.json")
            self.assertEqual((chk["status"], chk["label_field_mismatches"], chk["n_compared"]),
                             ("non_label_mismatch", {}, 4))
            self.assertEqual(chk["unscored_duplicate_mismatches"], {"checkpoints.rank": len(unscored) // 2,
                                                                    "checkpoints.acc_time_s": len(unscored) // 2})

    def test_rules(self):
        eq = diff_records.equal
        self.assertTrue(eq("runners", "age", "3세", "3")[0])
        self.assertTrue(eq("runners", "name_origin", "뉴", "뉴질랜드")[0])
        self.assertFalse(eq("runners", "name_origin", "미", "한국")[0])
        self.assertTrue(eq("runners", "rating", "", "0")[0])
        self.assertTrue(eq("checkpoints", "acc_time_s", "43", "43.0")[0])
        self.assertFalse(eq("checkpoints", "acc_time_s", "61.6", "61.8")[0])
        self.assertFalse(eq("checkpoints", "rank", "", "3")[0])
        self.assertTrue(eq("runners", "jkAllowance", "-2", "2")[0])
        self.assertTrue(eq("runners", "wgBudam", "*52.5", "52.5")[0])
        self.assertFalse(eq("runners", "wgBudam", "*52.5", "53")[0])


def csv_rows(path):
    import csv
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- API refusal gate


# Freeze builds hash the race videos of these two races; videos are not in the repository (scripts/restore_videos.sh).
FREEZE_MP4S = [os.path.join(ROOT, "data/raw/video/mp4", f"{v}.mp4") for v in ("8gj1svKdNMI", "I9CBZzHY8Uc")]
needs_freeze_videos = unittest.skipUnless(all(map(os.path.exists, FREEZE_MP4S)),
                                          "needs the race videos of 1-20261101-01 and 1-20261108-03 in data/raw/video/mp4")


class TestApiGate(unittest.TestCase):
    RELEASE = ["1-20261101-01", "1-20261108-03"]

    def summary(self, td, keys, edit=None, name="api"):
        page, api = make_api(td, keys, name)
        if edit:
            edit(api)
        out = os.path.join(api, "diff_vs_page.csv")
        with contextlib.redirect_stdout(io.StringIO()):
            diff_records.main(["--page-dir", page, "--api-dir", api, "--out", out])
        return out + ".summary.json", api

    def check(self, path, sources=None):
        return freeze_dataset.api_check(self.RELEASE, sources or freeze_dataset.source_hashes(), path)

    def test_pending_and_match(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(self.check(os.path.join(td, "none.json"))["status"], "pending")
            path, _ = self.summary(td, self.RELEASE)
            c = self.check(path)
            self.assertEqual((c["status"], c["n_compared"], c["not_compared"]), ("match", 2, []))

    def test_partial(self):
        with tempfile.TemporaryDirectory() as td:
            path, _ = self.summary(td, ["1-20261101-01"])
            c = self.check(path)
            self.assertEqual((c["status"], c["not_compared"]), ("partial", ["1-20261108-03"]))

    def test_label_mismatch_refuses_build(self):
        with tempfile.TemporaryDirectory() as td:
            def edit(api):
                edit_csv(os.path.join(api, "runners.csv"), lambda df: df.assign(
                    rcTime=df.rcTime.where(~((df.race_key == "1-20261101-01") & (df.ord == "1")), "61.8")))
            path, _ = self.summary(td, self.RELEASE, edit)
            c = self.check(path)
            self.assertEqual((c["status"], c["label_field_mismatches"]), ("label_mismatch", {"runners.rcTime": 1}))
            with self.assertRaisesRegex(SystemExit, "disagrees with the page labels"):
                build_release(td, api_summary=path)
            self.assertFalse(os.path.exists(os.path.join(td, "t-v1")))

    def test_mismatch_outside_release_is_ignored(self):
        with tempfile.TemporaryDirectory() as td:
            def edit(api):
                edit_csv(os.path.join(api, "runners.csv"), lambda df: df.assign(
                    rcTime=df.rcTime.where(df.race_key != "1-20261101-02", "99.9")))
            path, _ = self.summary(td, self.RELEASE + ["1-20261101-02"], edit)
            self.assertEqual(read_json(path)["races_with_mismatch"], ["1-20261101-02"])
            self.assertEqual(self.check(path)["status"], "match")

    @needs_freeze_videos
    def test_unscored_duplicate_rows_do_not_stop_the_build(self):
        with tempfile.TemporaryDirectory() as td:
            def edit(api):
                edit_csv(os.path.join(api, "checkpoints.csv"), lambda df: df.assign(
                    rank=df["rank"].where(~((df.race_key == "1-20261101-01") & (df.checkpoint == "3C")), "")))
            path, _ = self.summary(td, self.RELEASE, edit)
            c = self.check(path)
            self.assertEqual((c["status"], c["label_field_mismatches"], c["unscored_duplicate_mismatches"]),
                             ("non_label_mismatch", {}, {"checkpoints.rank": 11}))
            rel = build_release(td, api_summary=path)
            man = read_json(os.path.join(rel, "manifest.json"))
            self.assertEqual(man["api214_check"]["status"], "non_label_mismatch")
            self.assertEqual(man["api214_check"]["release_races_with_mismatch"], ["1-20261101-01"])

    def test_stale(self):
        with tempfile.TemporaryDirectory() as td:
            path, api = self.summary(td, self.RELEASE)
            # page tables changed since the diff
            src = dict(freeze_dataset.source_hashes())
            src["data/processed/records/runners.csv"] = "0" * 64
            c = self.check(path, src)
            self.assertEqual(c["status"], "stale")
            self.assertEqual(c["stale_inputs"], ["page_runners differs from data/processed/records/runners.csv"])
            # summary from an older diff_records (no races_compared / input hashes)
            old = os.path.join(td, "old.json")
            write_json(old, {k: v for k, v in read_json(path).items() if k not in ("races_compared", "inputs")})
            self.assertEqual(self.check(old)["status"], "stale")
            # API tables re-parsed after the diff
            edit_csv(os.path.join(api, "races.csv"), lambda df: df.assign(weather="맑음"))
            c = self.check(path)
            self.assertEqual(c["status"], "stale")
            self.assertTrue(c["stale_inputs"][0].startswith("api_races "))


# ---------------------------------------------------------------- freeze and load


def build_release(td, force=False, api_summary=None, **over):
    cfg = {"version": "t-v1", "splits": {"dev": ["1-20261101-01"], "test": []},
           "excluded": {"1-20261108-03": "timing gap"}, "touched": ["1-20261101-01"]}
    cfg.update(over)
    path = os.path.join(td, "cfg.json")
    with open(path, "w") as f:
        json.dump(cfg, f)
    with contextlib.redirect_stdout(io.StringIO()):
        freeze_dataset.build(path, force=force, release_root=td,
                             api_summary=api_summary or os.path.join(td, "no-summary.json"))
    return os.path.join(td, "t-v1")


def run_verify(rel, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = freeze_dataset.verify(rel, **kw)
    return rc, buf.getvalue()


@contextlib.contextmanager
def edited_manifest(rel, fn):
    """Temporarily edit manifest.json (restored byte for byte afterwards)."""
    p = os.path.join(rel, "manifest.json")
    orig = read_bytes(p)
    man = read_json(p)
    fn(man)
    write_json(p, man)
    try:
        yield
    finally:
        write_bytes(p, orig)


@needs_freeze_videos
class TestFreezeAndLoad(unittest.TestCase):
    RACES = ["1-20261101-01", "1-20261108-03"]

    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as td:
            rel = build_release(td)
            man = read_json(os.path.join(rel, "manifest.json"))
            self.assertEqual([r["race_key"] for r in man["races"]], self.RACES)
            r0, r1 = man["races"]
            self.assertEqual((r0["split"], r0["touched"], r0["excluded"]), ("dev", True, False))
            self.assertEqual((r1["split"], r1["excluded"], r1["excluded_reason"]), (None, True, "timing gap"))
            self.assertEqual((r0["width"], r0["height"], r0["fps"]), (1920, 1080, 60.0))
            self.assertEqual(r0["mp4_sha256"], "c81e80214189" + r0["mp4_sha256"][12:])  # recorded in earlier runs
            labels = pd.read_csv(os.path.join(rel, "labels/checkpoint_timeline.csv"), dtype=str)
            self.assertEqual(sorted(labels.race_key.unique()), self.RACES)
            self.assertIn("labels/runners.csv", man["files"])
            self.assertEqual(r0["human_reference"]["words_path"], "data/interim/captions/8gj1svKdNMI.words.json")
            self.assertEqual(r0["human_reference"]["vtt_path"], "data/raw/video/mp4/8gj1svKdNMI.en-orig.vtt")
            self.assertNotIn("labels/8gj1svKdNMI.words.json", man["files"])  # captions are not copied
            self.assertEqual(man["api214_check"]["status"], "pending")
            rc, out = run_verify(rel)
            self.assertEqual(rc, 0, out)
            self.assertIn("verify: PASS", out)
            self.assertIn("raw record pages=4", out)  # kra_html + kra_en_html of both races
            # rebuild is refused without --force
            with self.assertRaises(SystemExit):
                build_release(td)
            # tampering is caught
            with open(os.path.join(rel, "labels/checkpoints.csv"), "a") as f:
                f.write("1-20261101-01,5,S1F,2,13.7\n")
            rc, out = run_verify(rel, videos=False)
            self.assertEqual(rc, 1)
            self.assertIn("labels/checkpoints.csv sha256 differs", out)

    def test_force_moves_previous_build_aside(self):
        with tempfile.TemporaryDirectory() as td:
            rel = build_release(td)
            first = sha256(os.path.join(rel, "manifest.json"))
            files = read_json(os.path.join(rel, "manifest.json"))["files"]
            for _ in range(2):  # two rebuilds may fall in the same second: the names must not collide
                build_release(td, force=True)
            aside = sorted(d for d in os.listdir(td) if d.startswith("t-v1.replaced-"))
            self.assertEqual(len(aside), 2)
            self.assertIn(first, {sha256(os.path.join(td, d, "manifest.json")) for d in aside})
            self.assertEqual(read_json(os.path.join(rel, "manifest.json"))["files"], files)  # same labels
            self.assertEqual(run_verify(rel, videos=False)[0], 0)

    def test_deterministic_labels(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            ma = read_json(os.path.join(build_release(a), "manifest.json"))
            mb = read_json(os.path.join(build_release(b), "manifest.json"))
            self.assertEqual(ma["files"], mb["files"])
            self.assertEqual(ma["races"], mb["races"])

    def test_config_errors(self):
        with tempfile.TemporaryDirectory() as td:
            for over in ({"splits": {"dev": ["1-20261101-01"], "test": ["1-20261101-01"]}},
                         {"touched": ["1-20261101-02"]},
                         {"splits": {"dev": ["1-20261108-03"]}},
                         {"splits": {"dev": ["1-20991231-01"]}}):
                with self.assertRaises(SystemExit):
                    build_release(td, **over)
            self.assertFalse(os.path.exists(os.path.join(td, "t-v1")))

    def test_alignment_offset_must_match_timeline(self):
        orig = freeze_dataset.rows

        def rows(path):
            cols, data = orig(path)
            if path.endswith("video_alignment.csv"):
                data = [dict(r, start_offset_s="23.95") if r["video_id"] == "8gj1svKdNMI" else r for r in data]
            return cols, data
        freeze_dataset.rows = rows
        try:
            with tempfile.TemporaryDirectory() as td:
                with self.assertRaisesRegex(SystemExit, r"1-20261101-01: alignment start_offset_s 23.95 != timeline"):
                    build_release(td)
        finally:
            freeze_dataset.rows = orig

    def test_readme_licence_states_api_unverified(self):
        with tempfile.TemporaryDirectory() as td:
            text = read_bytes(os.path.join(build_release(td), "README.md")).decode("utf-8")
            self.assertIn("unverified until api214_check = match\n  (this build: pending)", text)
            self.assertIn("Race.card()", text)

    def test_verify_integrity_vs_drift(self):
        with tempfile.TemporaryDirectory() as td:
            rel = build_release(td)
            sha = sha256(os.path.join(rel, "manifest.json"))
            self.assertEqual(run_verify(rel, videos=False, expect_sha=sha)[0], 0)
            rc, out = run_verify(rel, videos=False, expect_sha="0" * 64)
            self.assertEqual(rc, 1)
            self.assertIn(f"MISMATCH manifest manifest.json sha256 {sha} != expected", out)

            def code_drift(m):
                m["code"]["src/kra_api.py"] = "0" * 64
                m["sources"]["data/processed/records/runners.csv"] = "0" * 64
            with edited_manifest(rel, code_drift):
                rc, out = run_verify(rel, videos=False)
                self.assertEqual(rc, 0, out)
                self.assertIn("DRIFT code src/kra_api.py sha256 differs", out)
                self.assertIn("verify: PASS (2 drift warning(s))", out)
                self.assertEqual(run_verify(rel, videos=False, strict=True)[0], 1)

            def raw_changed(m):
                m["races"][0]["kra_html_sha256"] = "0" * 64
                m["races"][0]["api214_raw_sha256"] = {"1-20261101-01.p1.xml": "0" * 64}
            with edited_manifest(rel, raw_changed):
                rc, out = run_verify(rel, videos=False)
                self.assertEqual(rc, 1)
                self.assertIn("MISMATCH raw 1-20261101-01 data/raw/records/kra_html/1-20261101-01.html sha256 differs",
                              out)
                self.assertIn("MISMATCH raw 1-20261101-01 data/raw/records/api214/1-20261101-01.p1.xml missing", out)

            def page_unrecorded(m):
                m["races"][0]["kra_en_html_sha256"] = None
            with edited_manifest(rel, page_unrecorded):
                rc, out = run_verify(rel, videos=False)
                self.assertEqual(rc, 0, out)
                self.assertIn("DRIFT raw 1-20261101-01 data/raw/records/kra_en_html/1-20261101-01.html added after", out)
            self.assertEqual(run_verify(rel, videos=False, expect_sha=sha)[0], 0)  # restored

    def test_manifest_split_fields_checked_against_splits_json(self):
        with tempfile.TemporaryDirectory() as td:
            rel = build_release(td)
            for fn in (lambda m: m["races"][0].update(split="test"),
                       lambda m: m["races"][1].update(excluded=False),
                       lambda m: m["races"][0].update(touched=False),
                       lambda m: m["races"].pop()):
                with edited_manifest(rel, fn):
                    rc, out = run_verify(rel, videos=False)
                    self.assertEqual(rc, 1)
                    self.assertIn("MISMATCH splits manifest.json", out)
                    with self.assertRaisesRegex(ValueError, "disagrees with splits.json"):
                        dataset.load_races("dev", rel)
            p = os.path.join(rel, "splits.json")
            orig = read_bytes(p)
            cfg = read_json(p)
            cfg["touched"] = []
            write_json(p, cfg)
            with self.assertRaisesRegex(ValueError, "differs from its manifest.json hash"):
                dataset.load_races("dev", rel)
            self.assertIn("splits.json sha256 differs", run_verify(rel, videos=False)[1])
            write_bytes(p, orig)
            self.assertEqual(run_verify(rel, videos=False)[0], 0)

    def test_load_races(self):
        with tempfile.TemporaryDirectory() as td:
            rel = build_release(td, splits={"dev": ["1-20261101-01"], "test": ["1-20261101-04"]})
            dev = dataset.load_races("dev", rel)
            self.assertEqual([r.race_key for r in dev], ["1-20261101-01"])
            r = dev[0]
            self.assertIsInstance(r, dataset.Race)
            self.assertEqual((r.distance_m, r.n_runners, len(r.runners), r.touched, r.split), (1000, 11, 11, True, "dev"))
            self.assertEqual(r.video_path.name, "8gj1svKdNMI.mp4")
            self.assertEqual(r.finish_order[:3], (5, 6, 4))  # runners.csv ord 1-3
            self.assertEqual([c.name for c in r.scored_checkpoints], ["S1F", "G3F", "4C", "G1F", "FIN"])
            self.assertEqual(next(c for c in r.checkpoints if c.name == "3C").duplicate_of, "S1F")
            fin = r.checkpoints[-1]
            self.assertEqual((fin.ranks[5], fin.t_race_first), ((1, 61.6), 61.6))
            self.assertAlmostEqual(r.video_time(61.6), 22.95 + 61.6)
            self.assertEqual(r.win_time_s, 61.6)
            self.assertEqual(r.order_string("S1F"), "(^5,6,10,11),4-(3,7,8),(1,2),9")
            self.assertIsNone(r.order_string("G3F"))
            self.assertFalse(r.human_reference["redistribute"])
            words = r.caption_words(check_hash=True)
            self.assertEqual((words[0].t, words[0].w), (1.24, "The"))
            self.assertTrue(all(a.t <= b.t for a, b in zip(words, words[1:])))
            w = next(x for x in r.runners if x.chulNo == 5)
            self.assertEqual((w.hrNameEn, w.ord, w.rcTime, w.wgBudam), ("WINNER RISING", 1, 61.6, 53.0))
            marked = [x for x in dataset.load_races("test", rel)[0].runners if x.wgBudam_mark]  # page "*52.5"
            self.assertEqual({(x.wgBudam_mark, x.wgBudam) for x in marked}, {("*", 52.5)})
            self.assertEqual([x.race_key for x in dataset.load_races("test", rel)], ["1-20261101-04"])
            self.assertEqual([x.race_key for x in dataset.load_races("all", rel)], ["1-20261101-01", "1-20261101-04"])
            allx = dataset.load_races("all", rel, include_excluded=True)
            self.assertEqual([(x.race_key, x.split, x.excluded) for x in allx],
                             [("1-20261101-01", "dev", False), ("1-20261101-04", "test", False),
                              ("1-20261108-03", None, True)])
            with self.assertRaises(ValueError):
                dataset.load_races("val", rel)
            # runners in saddle order although labels/runners.csv lists them in finishing order
            first = [u["chulNo"] for u in csv_rows(os.path.join(rel, "labels/runners.csv"))
                     if u["race_key"] == "1-20261101-01"][:3]
            self.assertEqual(first, ["5", "6", "4"])
            for x in allx:
                self.assertEqual([u.chulNo for u in x.runners], sorted(u.chulNo for u in x.runners), x.race_key)

    def test_card_has_only_pre_race_fields(self):
        with tempfile.TemporaryDirectory() as td:
            r = dataset.load_races("dev", build_release(td))[0]
            c = r.card()
            self.assertEqual([x.chulNo for x in c.runners], list(range(1, 12)))
            fields = {f.name for cls in (dataset.RaceCard, dataset.CardRunner) for f in dataclasses.fields(cls)}
            self.assertEqual(fields, {"race_key", "rcDate", "rcNo", "post_time", "distance_m", "grade", "weather",
                                      "track", "runners", "chulNo", "hrNameEn", "sex", "age", "wgBudam", "winOdds"})
            text = repr(c)
            for leak in ("(^5,6,10,11)", "1:01.8", "0:13.7", "½", "unplaced", "481(8)"):
                self.assertNotIn(leak, text)
            self.assertIsNone(r.card(odds=False).runners[0].winOdds)
            # same race facts and runner fields as the harness card (commentary/racecard.py)
            spec = importlib.util.spec_from_file_location("racecard_for_test", os.path.join(ROOT, "commentary/racecard.py"))
            rc = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(rc)
            h = rc.load_race(r.race_key)
            self.assertEqual((h["date"], h["race_no"], h["distance_m"], h["post_time"], len(h["runners"])),
                             (c.rcDate, c.rcNo, c.distance_m, c.post_time, len(c.runners)))
            self.assertEqual([(x["no"], x["name"], float(x["weight_kg"].lstrip("*")), float(x["win_odds"]))
                              for x in h["runners"]],
                             [(x.chulNo, x.hrNameEn, x.wgBudam, x.winOdds) for x in c.runners])


if __name__ == "__main__":
    unittest.main(verbosity=1)
