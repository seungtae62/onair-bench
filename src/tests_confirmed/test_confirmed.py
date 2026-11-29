"""Tests for src/confirmed (confirmed-information sheets).

Run: uv run python -I -W error::ResourceWarning src/tests_confirmed/test_confirmed.py
No network: the API path is tested with hand-made SYNTHETIC fixtures (fixtures/synthetic_*.xml and responses built
here) and fake sessions. Local tests read the real saved KRA pages and the frozen release (about 3 s).
"""

import argparse
import contextlib
import io
import json
import os
import re
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
ROOT = os.path.dirname(SRC)
FIX = os.path.join(HERE, "fixtures")
sys.path.insert(0, SRC)

import dataset  # noqa: E402
import kra_api  # noqa: E402
from confirmed import build_sheets, kra_more_api as K, local_sources as L, sheet  # noqa: E402
from confirmed.facts import card_facts, computed_facts, past_rows  # noqa: E402

RACES = dataset.load_races("eval")
POST_RUNNER = {"ord", "ordBigo", "diffUnit", "winOdds", "plcOdds", "rcTime", "wgHr", "gear", "owName", "owNo"}
POST_RACE = {"furlong_splits", "furlong_dists", "furlong_acc", "passtime_3f", "passtime_4f", "tempo",
             "order_S-1F", "order_1코너", "order_2코너", "order_3코너", "order_4코너", "order_G-1F"}
CARD_RUNNER_KEYS = {"no", "hrNo", "horse", "jockey", "jkNo", "trainer", "trNo", "age", "sex", "weight", "rating",
                    "origin"}
_CACHE = {}


def read(path):
    with open(path, "rb") as f:
        return f.read()


def local(race_key):
    if race_key not in _CACHE:
        _CACHE[race_key] = L.load_card(race_key)
    return _CACHE[race_key]


def local_sheet(race_key):
    card, built_from, _ = local(race_key)
    return sheet.assemble(race_key, built_from, card_facts(card)), card


def xml_response(items, total=None):
    """A data.go.kr XML envelope around items (SYNTHETIC test data)."""
    body = "".join("<item>" + "".join(f"<{k}>{v}</{k}>" for k, v in it.items()) + "</item>" for it in items)
    return (f"<response><header><resultCode>00</resultCode><resultMsg>NORMAL SERVICE.</resultMsg></header><body>"
            f"<items>{body}</items><numOfRows>1000</numOfRows><pageNo>1</pageNo>"
            f"<totalCount>{len(items) if total is None else total}</totalCount></body></response>").encode()


def card_stub(date="20261115", runners=None, distance=1200):
    return {"race_key": f"1-{date}-01", "rcDate": date, "course": "Seoul", "race_no": 1, "distance_m": distance,
            "class": "Class 5", "race_name": "", "grade": "", "weather": "", "going": "", "moisture_pct": None,
            "runners": runners or [{"no": 3, "hrNo": "H1", "horse": "Alpha Star", "jockey": "Kim Min", "jkNo": "J1",
                                    "trainer": "Lee Ho", "trNo": "T1", "age": 3, "sex": "colt", "weight": 55,
                                    "rating": 30, "origin": "Korea"}]}


def runner(**kw):
    base = card_stub()["runners"][0]
    return dict(base, **kw)


def hist(date, hr="H1", ord_=1, jk="J1", tr="T1", dist=1200, no=1):
    return {"rcDate": date, "rcNo": no, "meet": 1, "chulNo": 1, "hrNo": hr, "jkNo": jk, "trNo": tr, "ord": ord_,
            "rcDist": dist}


def by_id(facts):
    return {f["id"]: f for f in facts}


class TestLocalSheets(unittest.TestCase):
    def test_all_eval_sheets_valid(self):
        self.assertEqual(len(RACES), 52)
        for race in RACES:
            sh, card = local_sheet(race.race_key)
            self.assertEqual(sheet.validate(sh, {r["no"] for r in card["runners"]}), [], race.race_key)
            self.assertEqual(set(sh["built_from"]), {"kra_en_html", "kra_html"})

    def test_release_runners_have_card_facts(self):
        for race in RACES:
            sh, _ = local_sheet(race.race_key)
            ids = by_id(sh["facts"])
            self.assertEqual(ids["race.runners"]["value"], race.n_runners)
            self.assertEqual(ids["race.distance"]["value"], race.distance_m)
            nums = {f["subject"]["number"] for f in sh["facts"] if f["subject"]["number"] is not None}
            self.assertEqual(nums, {r.chulNo for r in race.runners}, race.race_key)
            for r in race.runners:
                n = r.chulNo
                for fld in ("jockey", "trainer", "age_sex", "weight", "origin"):
                    self.assertIn(f"horse.{n}.{fld}", ids, f"{race.race_key} {n} {fld}")
                self.assertEqual(ids[f"horse.{n}.weight"]["value"], r.wgBudam)
                self.assertEqual(ids[f"horse.{n}.age_sex"]["value"]["age"], int(r.age.rstrip("세")))
                self.assertEqual(f"horse.{n}.rating" in ids, bool(r.rating), f"{race.race_key} {n} rating")
                if r.rating:
                    self.assertEqual(ids[f"horse.{n}.rating"]["value"], r.rating)
                self.assertIn(L.proper(r.hrNameEn), ids[f"horse.{n}.jockey"]["text"])
            groups = {}
            for r in sorted(race.runners, key=lambda r: r.chulNo):
                groups.setdefault(r.trName, []).append(r.chulNo)
            want = {f"trainer.{nos[0]}.runners_here": len(nos) for nos in groups.values() if len(nos) >= 2}
            got = {i: f["value"] for i, f in ids.items() if i.endswith(".runners_here")}
            self.assertEqual(got, want, race.race_key)

    def test_deterministic_bytes(self):
        a, card = local_sheet("1-20261101-02")
        b = sheet.assemble("1-20261101-02", dict(reversed(list(local("1-20261101-02")[1].items()))),
                           list(reversed(card_facts(dict(card, runners=card["runners"][::-1])))))
        self.assertEqual(sheet.dumps(a), sheet.dumps(b))
        keys = ["1-20261101-01", "1-20261115-05"]
        with tempfile.TemporaryDirectory() as t:
            outs = []
            for d in ("a", "b"):
                with contextlib.redirect_stdout(io.StringIO()):
                    build_sheets.main(["--local", "--race", *keys, "--out", os.path.join(t, d)])
                outs.append({k: read(os.path.join(t, d, f"{k}.json")) for k in keys})
            self.assertEqual(outs[0], outs[1])
            self.assertTrue(all(v.endswith(b"\n") for v in outs[0].values()))

    def test_jockey_changes_applied(self):
        n = 0
        for race in RACES:
            raw = read(os.path.join(L.RAW_KR, f"{race.race_key}.html"))
            changes = L.jockey_changes(raw)
            n += len(changes)
            rel = {r.chulNo: r for r in race.runners}
            for no, _, new in changes:
                self.assertEqual(rel[no].jkName, new, f"{race.race_key} gate {no}")
        self.assertEqual(n, 25)
        import csv
        with open(os.path.join(dataset.RELEASE, "labels/runners.csv"), newline="", encoding="utf-8") as f:
            jk = {(r["race_key"], int(r["chulNo"])): r["jkNo"] for r in csv.DictReader(f)}
        card = local("1-20261101-02")[0]  # gate 5: 이동하 -> 코지; the card carries the new rider's id
        self.assertEqual(next(r for r in card["runners"] if r["no"] == 5)["jkNo"], jk[("1-20261101-02", 5)])

    def test_jockey_change_rows_counted(self):
        def page(rows):
            body = "<p>기수변경 내용을 제공하는 표</p><p>" + " ".join(rows) + "</p><p>경주별 상세성적표</p>"
            return body.encode("cp949")
        ok = page(["⑤시실리 : 이동하(53) =&gt; 코지(53) 사유:통증"])
        self.assertEqual(L.jockey_changes(ok), [(5, "이동하", "코지")])
        with self.assertRaises(ValueError):
            L.jockey_changes(page(["⑤시실리 : 이동하(53) =&gt; 코지(53)", "⑦ 이상한 형식 =&gt; 누구"]))
        self.assertEqual(L.jockey_changes(b"<p>no table</p>"), [])

    def test_sex_from_race_record(self):
        self.assertEqual(L.sex_word("수", 4), "colt")
        self.assertEqual(L.sex_word("수", 5), "horse")
        self.assertEqual(L.sex_word("암", 3), "filly")
        self.assertEqual(L.sex_word("암", 6), "mare")
        self.assertEqual(L.sex_word("거", 2), "gelding")
        card, _, info = local("1-20261101-02")
        self.assertEqual(info["sex_differences"], [(8, "G", "수")])
        g8 = next(r for r in card["runners"] if r["no"] == 8)
        self.assertEqual(g8["sex"], "colt" if g8["age"] <= 4 else "horse")


class TestNoPostRaceFields(unittest.TestCase):
    def test_korean_page_whitelist(self):
        raw = read(os.path.join(L.RAW_KR, "1-20261101-01.html"))
        race, runners = L.parse_kr_page("1-20261101-01", raw)
        self.assertEqual(set(race), set(L.KR_RACE_PRE) | set(L.KR_RACE_POST_LABELLED))
        self.assertFalse(set(race) & POST_RACE)
        for r in runners:
            self.assertEqual(set(r), set(L.KR_RUNNER_PRE))
            self.assertFalse(set(r) & POST_RUNNER)

    def test_card_keys_pre_race_only(self):
        card = local("1-20261101-01")[0]
        self.assertEqual(set(card), {"race_key", "rcDate", "course", "race_no", "distance_m", "class", "race_name",
                                     "grade", "weather", "going", "moisture_pct", "runners"})
        for r in card["runners"]:
            self.assertEqual(set(r), CARD_RUNNER_KEYS)

    def test_post_status_only_weather_going(self):
        for race in RACES[:10]:
            for f in local_sheet(race.race_key)[0]["facts"]:
                self.assertEqual(f["status"] == "post", f["field"] in ("weather", "track"), f["id"])

    def test_result_columns_do_not_reach_the_sheet(self):
        """Rewriting every post-race column on both pages leaves the facts unchanged."""
        key = "1-20261101-01"
        base = local_sheet(key)[0]["facts"]
        en_raw = read(os.path.join(L.RAW_EN, f"{key}.html")).decode("cp949")
        cols = L.EN_COLS

        def scramble(m):
            tds = re.findall(r"<td[^>]*>.*?</td>|<td/>", m.group(0), flags=re.S)
            if len(tds) != len(cols):
                return m.group(0)
            out = m.group(0)
            for i, c in enumerate(cols):
                if c in ("Ord", "Owner", "Finish", "Margin", "HorseWeight", "Winodds", "Plcodds", "Gear"):
                    out = out.replace(tds[i], "<td>9:99.9</td>", 1)
            return out

        en_new = re.sub(r"<tr>.*?</tr>", scramble, en_raw, flags=re.S)
        self.assertNotEqual(en_new, en_raw)
        import fetch_kra_results
        orig = fetch_kra_results.parse_page

        def poisoned(k, raw):
            race, runners, cps, st = orig(k, raw)
            for r in runners:
                r.update({c: "999" for c in POST_RUNNER})
            race.update({c: "999" for c in POST_RACE})
            return race, runners, cps, st

        with tempfile.TemporaryDirectory() as t:
            os.makedirs(os.path.join(t, "en"))
            with open(os.path.join(t, "en", f"{key}.html"), "wb") as f:
                f.write(en_new.encode("cp949"))
            with mock.patch.object(fetch_kra_results, "parse_page", poisoned):
                card, _, _ = L.load_card(key, en_dir=os.path.join(t, "en"))
        self.assertEqual(card_facts(card), base)


class TestSheetRules(unittest.TestCase):
    def test_cap_constant(self):
        self.assertEqual((sheet.CAP_S, sheet.WORDS_PER_S), (3.0, 3.548))
        f10 = sheet.make_fact("horse", 1, "trainer", "A B C D E", {"horse": "X Y"}, "kra_en_html", "card")
        self.assertEqual(f10["words"], 10)
        self.assertTrue(f10["usable"])
        f11 = sheet.make_fact("horse", 1, "trainer", "A B C D E F", {"horse": "X Y"}, "kra_en_html", "card")
        self.assertFalse(f11["usable"])
        self.assertEqual(f11["seconds"], round(11 / 3.548, 3))

    def test_value_in_text(self):
        self.assertTrue(sheet.value_in_text(3, "finished 3rd last time out."))
        self.assertFalse(sheet.value_in_text(3, "has 13 runners."))
        self.assertFalse(sheet.value_in_text(52, "carries 52.5 kilograms."))
        self.assertTrue(sheet.value_in_text(52.5, "carries 52.5 kilograms."))
        self.assertTrue(sheet.value_in_text({"starts": 12, "wins": 3}, "has 3 wins from 12 starts."))
        self.assertFalse(sheet.value_in_text({"starts": 12, "wins": 4}, "has 3 wins from 12 starts."))
        self.assertTrue(sheet.value_in_text("USA", "was bred in the USA."))
        self.assertFalse(sheet.value_in_text("USA", "was bred in the USAF."))
        self.assertFalse(sheet.value_in_text("Kim", "ridden by Kimberly."))

    def test_validate_catches_problems(self):
        sh, card = local_sheet("1-20261101-01")
        runners = {r["no"] for r in card["runners"]}
        dup = json.loads(sheet.dumps(sh))
        dup["facts"].insert(1, dict(dup["facts"][0]))
        self.assertTrue(any("duplicate" in p for p in sheet.validate(dup, runners)))
        bad = json.loads(sheet.dumps(sh))
        bad["facts"][0]["text"] = "This is a race at Seoul."
        self.assertTrue(any("does not contain" in p for p in sheet.validate(bad, runners)))
        bad = json.loads(sheet.dumps(sh))
        f = next(x for x in bad["facts"] if x["field"] == "trainer")
        f["text"] = f"Number {f['subject']['number']} is trained by {f['value']}."
        f["words"] = len(f["text"].split())
        f["seconds"] = round(f["words"] / sheet.WORDS_PER_S, 3)
        self.assertTrue(any("'number N'" in p for p in sheet.validate(bad, runners)))
        bad = json.loads(sheet.dumps(sh))
        next(x for x in bad["facts"] if x["field"] == "weight")["status"] = "post"
        self.assertTrue(any("status post" in p for p in sheet.validate(bad, runners)))
        self.assertTrue(any("not in the field" in p for p in sheet.validate(sh, runners - {5})))
        bad = json.loads(sheet.dumps(sh))
        f = next(x for x in bad["facts"] if x["id"] == "horse.1.weight")
        f["subject"]["number"] = True
        self.assertTrue(any("id/subject" in p for p in sheet.validate(bad, runners)))
        bad = json.loads(sheet.dumps(sh))
        f = next(x for x in bad["facts"] if x["field"] == "weight")
        f["value"] = str(f["value"])
        self.assertTrue(any("wrong type" in p for p in sheet.validate(bad, runners)))
        bad = json.loads(sheet.dumps(sh))
        f = next(x for x in bad["facts"] if x["field"] == "origin")
        f["key"] = "horse:x:jockey"
        self.assertTrue(any("dedupe key" in p for p in sheet.validate(bad, runners)))

    def test_templates_plain(self):
        ctx = {"horse": "Alpha Star", "no": 3, "jockey": "Kim Min", "trainer": "Lee Ho", "distance": 1200,
               "listed": False}
        values = {"meeting": {"course": "Seoul", "race_no": 1}, "runners": 9, "distance": 1200, "class": "Class 5",
                  "name": "Test Cup", "weather": "sunny", "track": {"going": "good", "moisture_pct": 8},
                  "jockey": "Kim Min", "trainer": "Lee Ho", "career": {"starts": 4, "wins": 1}, "wins_1y": 2,
                  "age_sex": {"age": 3, "sex": "colt"}, "weight": 55, "rating": 30, "origin": "USA",
                  "debut": "first start", "layoff": 28, "last_finish": 2, "distance_record": {"starts": 2, "wins": 0},
                  "with_horse": {"starts": 3, "wins": 1}, "runners_here": 2}
        lexicon = re.compile(r"(?i)\b(odds|favou?rite|tipped|expected|likely|should|chance|form|fancied|suits?|"
                             r"leader|leads|ahead|behind|position|last ran)\b")
        for (t, fld), fn in sheet.TEMPLATES.items():
            text = fn(values[fld], ctx)
            self.assertIsNone(lexicon.search(text), text)
            self.assertTrue(sheet.value_in_text(values[fld], text), text)
            self.assertEqual(bool(re.search(r"\bNumber \d", text)), fld == "jockey" and t == "horse", text)
        self.assertEqual(sheet.TEMPLATES[("jockey", "with_horse")](sheet.NO_RIDES, ctx),
                         "Jockey Kim Min has no previous rides on Alpha Star.")
        imp = dict(ctx, imported=True)
        self.assertTrue(sheet.TEMPLATES[("horse", "career")](values["career"], imp).endswith(" in Korea."))
        self.assertTrue(sheet.TEMPLATES[("horse", "distance_record")](values["distance_record"], imp)
                        .endswith(" in Korea."))
        for t in ("jockey", "trainer"):
            self.assertIn(" in Korea ", sheet.TEMPLATES[(t, "wins_1y")](3, ctx))
        self.assertIn("DRAFT", sheet.TEMPLATE_STATUS)


class TestLeakageGuard(unittest.TestCase):
    def test_rows_on_or_after_race_date_ignored(self):
        d = "20261115"
        h = [hist("20261016", ord_=2, dist=1200), hist(d, ord_=1), hist("20261122", ord_=1), hist("20261115", no=9)]
        self.assertEqual([x["rcDate"] for x in past_rows(h, d)], ["20261016"])
        facts = by_id(computed_facts(card_stub(d), h, window_from="20231101"))
        self.assertEqual(facts["horse.3.last_finish"]["value"], 2)
        self.assertEqual(facts["horse.3.layoff"]["value"], 30)
        self.assertEqual(facts["horse.3.wins_1y"]["value"], 0)
        self.assertEqual(facts["horse.3.career"]["value"], {"starts": 1, "wins": 0})
        self.assertEqual(facts["horse.3.distance_record"]["value"], {"starts": 1, "wins": 0})
        self.assertEqual(facts["jockey.3.with_horse"]["value"], {"starts": 1, "wins": 0})
        self.assertEqual(facts["jockey.3.wins_1y"]["value"], 0)
        self.assertEqual(facts["trainer.3.wins_1y"]["value"], 0)

    def test_window_and_completeness_rules(self):
        d = "20261115"
        h = [hist("20251201", ord_=1), hist("20260601", ord_=3)]
        old = card_stub(d, [dict(card_stub(d)["runners"][0], age=6)])  # first possible start 2022: not covered
        facts = by_id(computed_facts(old, h, window_from="20241101"))
        self.assertNotIn("horse.3.career", facts)
        self.assertNotIn("horse.3.distance_record", facts)
        self.assertNotIn("jockey.3.with_horse", facts)
        self.assertEqual(facts["horse.3.wins_1y"]["value"], 1)
        # API26_2 career that matches the history count makes the history complete
        facts = by_id(computed_facts(old, h, "20241101", entry={3: {"career": {"starts": 2, "wins": 1}}}))
        self.assertEqual(facts["horse.3.career"]["value"], {"starts": 2, "wins": 1})
        self.assertEqual(facts["horse.3.career"]["status"], "calc")
        # API26_2 career that differs is used alone only when fetched before the race day
        e = {3: {"career": {"starts": 9, "wins": 2}}}
        self.assertNotIn("horse.3.career", by_id(computed_facts(old, h, "20241101", entry=e)))
        f = by_id(computed_facts(old, h, "20241101", entry=e, entry_trusted=True))["horse.3.career"]
        self.assertEqual((f["value"], f["source"], f["status"]), ({"starts": 9, "wins": 2}, "API26_2", "api"))
        # short window: no wins in the last year
        facts = by_id(computed_facts(old, h, window_from="20260101"))
        self.assertNotIn("horse.3.wins_1y", facts)
        self.assertNotIn("jockey.3.wins_1y", facts)
        # covered Korean-bred debutant
        facts = by_id(computed_facts(card_stub(d), [], window_from="20231101"))
        self.assertEqual(facts["horse.3.debut"]["value"], "first start")
        self.assertEqual(facts["jockey.3.with_horse"]["value"], sheet.NO_RIDES)
        self.assertNotIn("horse.3.last_finish", facts)
        # imported horse: no career from the window alone
        imp = card_stub(d, [dict(card_stub(d)["runners"][0], origin="USA")])
        self.assertNotIn("horse.3.debut", by_id(computed_facts(imp, [], window_from="20231101")))

    def test_imported_horses_korea_only(self):
        d = "20261115"
        imp = card_stub(d, [runner(origin="USA", age=4)])
        # 0 == 0 on the equality path is not a first start for an import
        facts = by_id(computed_facts(imp, [], "20231101", entry={3: {"career": {"starts": 0, "wins": 0}}}))
        self.assertNotIn("horse.3.debut", facts)
        self.assertNotIn("horse.3.career", facts)
        self.assertNotIn("jockey.3.with_horse", facts)
        # trusted API26_2 zero for an import: still no first start
        facts = by_id(computed_facts(imp, [], "20231101", entry={3: {"career": {"starts": 0, "wins": 0}}},
                                     entry_trusted=True))
        self.assertNotIn("horse.3.debut", facts)
        # equality path with KRA starts > 0: career and distance record "in Korea"
        h = [hist("20260301", ord_=1), hist("20260901", ord_=4)]
        facts = by_id(computed_facts(imp, h, "20231101", entry={3: {"career": {"starts": 2, "wins": 1}}}))
        self.assertEqual(facts["horse.3.career"]["text"], "Alpha Star has 1 win from 2 starts in Korea.")
        self.assertTrue(facts["horse.3.distance_record"]["text"].endswith("at 1200 metres in Korea."))
        self.assertIn("jockey.3.with_horse", facts)
        # wins in the last year: first KRA start inside the year -> not stated; before the year -> stated
        self.assertNotIn("horse.3.wins_1y", facts)
        facts = by_id(computed_facts(imp, [hist("20251001", ord_=2)] + h, "20231101"))
        self.assertEqual(facts["horse.3.wins_1y"]["value"], 1)
        self.assertIn("in Korea in the last year", facts["jockey.3.wins_1y"]["text"])
        self.assertIn("in Korea in the last year", facts["trainer.3.wins_1y"]["text"])
        # Korean-bred: 0 == 0 on the equality path is a first start
        old = card_stub(d, [runner(age=7)])
        facts = by_id(computed_facts(old, [], "20241101", entry={3: {"career": {"starts": 0, "wins": 0}}}))
        self.assertEqual((facts["horse.3.debut"]["source"], facts["horse.3.debut"]["status"]), ("API214_1", "calc"))
        # Korean-bred, trusted API26_2 zero (history incomplete): first start, status by source
        facts = by_id(computed_facts(old, [hist("20250101")], "20241101",
                                     entry={3: {"career": {"starts": 0, "wins": 0}}}, entry_trusted=True))
        self.assertNotIn("horse.3.debut", facts)  # API zero contradicts a KRA start in the history

    def test_trainer_lines_once(self):
        d = "20261115"
        rs = [runner(no=2, hrNo="H2", jkNo="J2", jockey="Choi Han", horse="Beta Moon"),
              runner(no=5, hrNo="H5", jkNo="J5", jockey="Jung Woo", horse="Gamma Sun"),
              runner(no=7, hrNo="H7", jkNo="J7", jockey="Seo Jin", trNo="T9", trainer="Park Su", horse="Delta Rain")]
        card = card_stub(d, rs)
        facts = card_facts(card) + computed_facts(card, [hist("20260101", hr="H2")], "20231101")
        ids = by_id(facts)
        self.assertEqual(ids["trainer.2.runners_here"]["value"], 2)
        self.assertNotIn("trainer.5.runners_here", ids)
        self.assertNotIn("trainer.7.runners_here", ids)  # one runner: not said
        self.assertEqual(sorted(i for i in ids if i.startswith("trainer.") and i.endswith("wins_1y")),
                         ["trainer.2.wins_1y", "trainer.7.wins_1y"])
        self.assertEqual(ids["trainer.2.runners_here"]["key"], "trainer:T1:runners_here")
        sh = sheet.assemble(card["race_key"], {"kra_en_html": "0" * 64}, facts)
        self.assertEqual(sheet.validate(sh, {2, 5, 7}), [])
        self.assertEqual(len({f["text"] for f in facts}), len(facts))

    def test_computed_facts_validate(self):
        d = "20261115"
        h = [hist("20261016", ord_=2), hist("20250101", ord_=1, dist=1400)]
        facts = card_facts(card_stub(d)) + computed_facts(card_stub(d), h, "20231101")
        sh = sheet.assemble("1-20261115-01", {"kra_en_html": "0" * 64}, facts)
        self.assertEqual(sheet.validate(sh, {3}), [])


class TestApiPath(unittest.TestCase):
    def test_request_builders(self):
        p = K.entry_params(1, "20261101")
        self.assertNotIn("rc_no", p)
        self.assertEqual((p["meet"], p["rc_date"], p["numOfRows"]), ("1", "20261101", str(K.NUM_ROWS)))
        self.assertGreaterEqual(K.NUM_ROWS, 500)
        p = K.result3_params("1-20261101-03", 2)
        self.assertEqual((p["rc_no"], p["pageNo"]), ("3", "2"))
        self.assertEqual(K.month_params("3", "202610")["rc_month"], "202610")
        self.assertEqual(K.months_before("20261101", 3), ["202608", "202609", "202610"])
        self.assertEqual(K.months_before("20260115", 2), ["202511", "202512"])
        planned = K.plan(["1-20261101-01", "1-20261101-02", "1-20261107-01"], ["202610"])
        self.assertEqual([(a, n) for a, n, _ in planned],
                         [("API26_2", "1-20261101"), ("API26_2", "1-20261107"), ("API4_3", "1-20261101-01"),
                          ("API4_3", "1-20261101-02"), ("API4_3", "1-20261107-01"), ("API214_1", "1-202610"),
                          ("API214_1", "1-202611"), ("API214_1", "3-202610"), ("API214_1", "3-202611"),
                          ("API214_1", "4-202610"), ("API214_1", "4-202611")])
        self.assertEqual(K.HISTORY_MEETS, ("1", "3", "4"))
        nodata = (b"<response><header><resultCode>03</resultCode><resultMsg>NODATA_ERROR</resultMsg></header>"
                  b"</response>")
        self.assertEqual(K.parse(nodata), ([], 0, None, None))
        with self.assertRaises(kra_api.ApiError):
            K.parse(nodata.replace(b"03", b"99"))
        self.assertEqual(K.APIS["API214_1"]["key_param"], "serviceKey")
        self.assertEqual(K.APIS["API26_2"]["key_param"], "ServiceKey")

    def test_entry_parser_and_field_report(self):
        items, total, _, _ = kra_api.parse_response(read(os.path.join(FIX, "synthetic_api26_2.xml")))
        self.assertEqual(total, 3)
        ent = K.entry_by_race(items)
        self.assertEqual(ent[(1, 5)]["career"], {"starts": 2, "wins": 0})
        self.assertEqual(ent[(2, 1)]["career"], {"starts": 12, "wins": 3})
        self.assertEqual(ent[(1, 6)]["jkNo"], "080487")
        rep = K.field_report("API26_2", items)
        self.assertFalse(rep["confirmed"])
        self.assertEqual(rep["missing"], [])
        items, _, _, _ = kra_api.parse_response(read(os.path.join(FIX, "synthetic_api26_2_variant.xml")))
        ent = K.entry_by_race(items)
        self.assertEqual(ent[(1, 5)]["career"], {"starts": 2, "wins": 0})
        self.assertEqual(ent[(1, 5)]["hrNo"], "0055599")
        rep = K.field_report("API26_2", items)
        self.assertIn("hrPrizeT", rep["unmapped"])
        self.assertIn("jkNo", rep["missing"])
        self.assertEqual(rep["matched"]["career_starts"], "rc_cnt_t")

    def test_english_names_and_history_parsers(self):
        items, _, _, _ = kra_api.parse_response(read(os.path.join(FIX, "synthetic_api4_3.xml")))
        names = K.english_names(items[:1])
        self.assertEqual(names[5]["hrNameEn"], "WINNER RISING")
        names = K.english_names(items[1:])  # alternative candidate spellings
        self.assertEqual(names[6]["jkNameEn"], "LIM GI WON")
        items, _, _, _ = kra_api.parse_response(read(os.path.join(FIX, "synthetic_api214_1_month.xml")))
        rows = K.history_rows(items)
        self.assertEqual(len(rows), 4)  # the row with a bad date is dropped
        self.assertEqual({r["meet"] for r in rows}, {1, 3})
        self.assertEqual(next(r for r in rows if r["hrNo"] == "0033333")["ord"], None)
        self.assertEqual(next(r for r in rows if r["rcDate"] == "20261018")["rcDist"], 1200)
        self.assertTrue(K.field_report("API214_1", items)["confirmed"])

    def test_fetched_before(self):
        self.assertTrue(K.fetched_before("2026-10-31T23:00:00+00:00", "20261101"))
        self.assertFalse(K.fetched_before("2026-11-01T00:30:00+00:00", "20261101"))
        self.assertFalse(K.fetched_before(None, "20261101"))

    def test_api_refuses_without_key(self):
        with tempfile.TemporaryDirectory() as t, \
                mock.patch.dict(os.environ, {kra_api.KEY_ENV: ""}), \
                mock.patch.object(kra_api, "ENV_FILE", os.path.join(t, "no.env")), \
                mock.patch("requests.Session", side_effect=AssertionError("network")), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit) as cm:
                build_sheets.main(["--api", "--race", "1-20261101-01", "--out", os.path.join(t, "s")])
            self.assertEqual(cm.exception.code, 2)
            self.assertIn("refuses", err.getvalue())
            self.assertFalse(os.path.exists(os.path.join(t, "s")))

    def test_dry_run_without_key(self):
        out = io.StringIO()
        with mock.patch.dict(os.environ, {kra_api.KEY_ENV: ""}), contextlib.redirect_stdout(out), \
                mock.patch("requests.Session", side_effect=AssertionError("network")):
            self.assertEqual(build_sheets.main(["--api", "--dry-run", "--race", "1-20261101-01",
                                                "--months", "2"]), 0)
        self.assertIn("API26_2/entrySheet_2?pageNo=1&numOfRows=1000&meet=1&rc_date=20261101", out.getvalue())
        self.assertIn("ServiceKey=***", out.getvalue())
        self.assertIn("no request sent", out.getvalue())

    def test_fetch_saves_raw_without_key(self):
        secret = "SECRET+KEY/=="

        class Resp:
            def __init__(self, url, params):
                self.status_code, self.content = 200, xml_response([{"rcDate": "20261101", "rcNo": "1"}])
                self.url = url + "?" + "&".join(f"{k}={v}" for k, v in params.items())

        class Sess:
            calls = []

            def get(self, url, params, timeout):
                self.calls.append((url, dict(params)))
                return Resp(url, params)

        planned = K.plan(["1-20261101-01"], [])
        with tempfile.TemporaryDirectory() as t:
            n_new, n_skip, failed = K.fetch(planned, raw=t, session=Sess(), sleep_s=0, key=secret)
            self.assertEqual((n_new, n_skip, failed), (5, 0, []))
            self.assertEqual({tuple(sorted(p)) for _, p in Sess.calls} >= {
                tuple(sorted({"ServiceKey": secret, **K.entry_params(1, "20261101")}))}, True)
            self.assertIn("serviceKey", Sess.calls[-1][1])
            for root, _, files in os.walk(t):
                for fn in files:
                    self.assertNotIn(secret.encode(), read(os.path.join(root, fn)), fn)
            self.assertTrue(os.path.exists(K.page_path("API26_2", "1-20261101", 1, t)))
            n_new, n_skip, _ = K.fetch(planned, raw=t, session=Sess(), sleep_s=0, key=secret)
            self.assertEqual((n_new, n_skip), (0, 5))

    def offline_build(self, race_key, edit_nov=None, entry_career=None, empty_months=False):
        """SYNTHETIC API responses for one real race (12-month window), built offline into a temp raw dir. Months
        not given below get one unrelated filler row for meets 1 and 3 (empty pages only with empty_months) and an
        empty page for meet 4."""
        race = next(r for r in RACES if r.race_key == race_key)
        card = local(race_key)[0]
        _, d, rc_no = race_key.split("-")
        entry = [{"meet": "서울", "rcDate": d, "rcNo": str(int(rc_no)), "chulNo": r["no"], "hrNo": r["hrNo"],
                  "jkNo": r["jkNo"], "trNo": r["trNo"], "rcCntT": str(entry_career or 1), "ord1CntT": "0"}
                 for r in card["runners"]]
        names = [{"rcDate": d, "rcNo": str(int(rc_no)), "chulNo": r["no"], "hrNo": r["hrNo"],
                  "hrNameEn": r["horse"].upper()} for r in card["runners"]]
        r0 = card["runners"][0]
        month = [{"meet": "서울", "rcDate": "20261011", "rcNo": "2", "chulNo": "4", "hrNo": r0["hrNo"],
                  "jkNo": r0["jkNo"], "trNo": r0["trNo"], "ord": "3", "rcDist": str(card["distance_m"])}]
        nov = [{"meet": "서울", "rcDate": d, "rcNo": str(int(rc_no)), "chulNo": str(r["no"]), "hrNo": r["hrNo"],
                "jkNo": r["jkNo"], "trNo": r["trNo"], "ord": "1" if r is r0 else "2", "rcDist": "1000"}
               for r in card["runners"]]  # the race itself (r0 won it)
        if edit_nov:
            edit_nov(nov)
        a = argparse.Namespace(months=12, dry_run=False, offline=True, force=False)
        bodies = {("API26_2", f"1-{d}"): xml_response(entry), ("API4_3", race_key): xml_response(names),
                  ("API214_1", "1-202610"): xml_response(month), ("API214_1", "1-202611"): xml_response(nov)}
        t = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, t)
        for api, name, _ in K.plan([race_key], K.months_before(build_sheets.HISTORY_END, 12)):
            p = K.page_path(api, name, 1, t)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            meet, _, mo = name.partition("-")
            filler = [] if empty_months or api != "API214_1" or meet == "4" else [
                {"meet": meet, "rcDate": f"{mo}15", "rcNo": "1", "chulNo": "1", "hrNo": "9999999", "jkNo": "999999",
                 "trNo": "999999", "ord": "1", "rcDist": "1200"}]
            with open(p, "wb") as f:
                f.write(bodies.get((api, name), xml_response(filler)))
        side = K.page_path("API26_2", f"1-{d}", 1, t)[:-4] + ".json"
        with open(side, "w", encoding="utf-8") as f:
            json.dump({"fetched_utc": "2026-10-01T00:00:00+00:00"}, f)  # fetched before the race day
        log = build_sheets.Log()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            sheets, extra = build_sheets.build_api([race], a, log, raw=t)
        return sheets[race_key], extra, card, log

    def test_offline_build_end_to_end(self):
        (sh, runners), extra, card, log = self.offline_build("1-20261101-01", entry_career=5)
        self.assertEqual(sheet.validate(sh, runners), [])
        self.assertEqual(set(sh["built_from"]), {"kra_en_html", "kra_html", "API26_2", "API4_3", "API214_1"})
        ids = by_id(sh["facts"])
        n0 = card["runners"][0]["no"]
        self.assertEqual(ids[f"horse.{n0}.last_finish"]["value"], 3)  # not the race itself (won)
        self.assertEqual(ids[f"horse.{n0}.layoff"]["value"], 21)
        self.assertEqual(ids[f"horse.{n0}.career"]["value"], {"starts": 1, "wins": 0})  # 2yo inside the window
        self.assertEqual(ids[f"horse.{n0}.wins_1y"]["value"], 0)
        self.assertEqual(ids[f"jockey.{n0}.wins_1y"]["value"], 0)
        # API26_2 says 5 starts and was fetched before the race day, but its fields are unconfirmed: unused
        self.assertFalse(extra["api26_2_career_used"])
        self.assertEqual(extra["entry_trusted_races"], 1)
        self.assertNotIn("API26_2", {f["source"] for f in sh["facts"]})
        self.assertEqual(extra["yeongcheon_rows"], 0)
        self.assertEqual(extra["conflicts"], [])
        self.assertTrue(any("ignored" in x for x in log.lines))

    def test_offline_build_refuses_id_mismatch(self):
        def swap(nov):
            nov[1]["jkNo"] = "000000"
        with self.assertRaises(SystemExit) as cm:
            self.offline_build("1-20261101-01", edit_nov=swap)
        self.assertIn("id problem", str(cm.exception))

        def drop(nov):
            nov.clear()
        with self.assertRaises(SystemExit):
            self.offline_build("1-20261101-01", edit_nov=drop)

    def test_offline_build_refuses_empty_history_month(self):
        with self.assertRaises(SystemExit) as cm:
            self.offline_build("1-20261101-01", empty_months=True)
        self.assertIn("empty history month", str(cm.exception))

    def test_release_problems(self):
        card = json.loads(json.dumps(local("1-20261101-01")[0]))
        race = next(r for r in RACES if r.race_key == "1-20261101-01")
        self.assertEqual(build_sheets.release_problems(card, race), [])
        card["runners"][0]["hrNo"] = "0000000"
        self.assertTrue(build_sheets.release_problems(card, race))
        card["runners"].pop()
        self.assertTrue(any("runners" in p for p in build_sheets.release_problems(card, race)))

    def test_months_guard(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            build_sheets.main(["--api", "--dry-run", "--months", "0"])
        self.assertEqual(cm.exception.code, 2)


if __name__ == "__main__":
    unittest.main(verbosity=1)
