"""team_model/identifier/render_en.py and to_adapter.py: the Korean line is rebuilt from the event fields, the English
line carries exactly the intended claims under the frozen extractor (v3.3, the scorer's), and the adapter file passes
team_model/convert.py.
Run: uv run python -I -B team_model/tests/test_identifier_render.py"""

import contextlib
import copy
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "team_model/identifier"), str(ROOT / "team_model"), str(ROOT / "src/claims"),
                str(ROOT / "src")]
import convert as C  # noqa: E402
import dataset  # noqa: E402
import extract as EX  # noqa: E402
import names as N  # noqa: E402
import render_en as R  # noqa: E402
import to_adapter as A  # noqa: E402

RACE = "1-20261107-04"  # eval race: Seoul R4, 1400 m, 9 runners; English names as make_cards.py writes them
CARD = {"date": "2026-11-07", "place": "서울", "race": 4, "distance": 1400, "runners": [
    {"number": n, "name": nm} for n, nm in enumerate(
        ["Global Hanam", "Centi Force", "Road To Spear", "Wonderful Tune Up", "Unicorn Prince", "Into The Galaxy",
         "Pns Work", "Taegwang Prince", "Senna K"], 1)]}
T0 = 6.85  # release start_offset_s of RACE


def ev(kind, race_time, line, **kw):
    v = round(T0 + race_time, 3)
    return {"kind": kind, "video_time": v, "race_time": race_time, "ready": round(v + 0.3, 3), "line": line, **kw}


def pt12(race_time, line, said, leader=None):
    return ev("point", race_time, line, statements=[], leader=leader, leader_source="now" if leader else None,
              order=[], group5=[], said_order=said, finish_stretch=False, work_seconds=0.3)


def pt11(race_time, line, statements, leader=None, order=()):
    return ev("point", race_time, line, statements=statements, leader=leader,
              leader_source="now" if leader else None, order=list(order), work_seconds=0.3)


START = ev("start", 1.0, "서울 4경주 1400m, 9두가 출발했습니다.", late_at_start=0.0)
# Korean lines written out by hand from live_run.py's patterns (alternation counter k noted per line)
V12 = [START,
       pt12(9.0, "5번 Unicorn Prince가 선두입니다. 그 뒤로 8번, 3번과 6번 나란히.", [[5], [8], [3, 6]], 5),  # k1, k2
       pt12(12.0, "5번 Unicorn Prince, 계속 선두입니다. 그 뒤로 8번, 3번과 6번 나란히.", [[5], [8], [3, 6]], 5),  # k3
       pt12(15.0, "앞에서부터 2번과 4번 나란히, 7번.", [[2, 4], [7]]),  # k4
       pt12(18.0, "앞에서부터 2번과 4번 나란히, 7번, 그대로입니다.", [[2, 4], [7]]),  # k5
       pt12(21.0, "서울 4경주 1400m, 출발 후 21초가 지났습니다.", []),  # k6
       pt12(24.0, "선두권은 앞에서부터 9번.", [[9]]),  # k7
       pt12(27.02, "서울 4경주 1400m, 출발 후 27초가 지났습니다.", []),  # k8
       pt12(30.0, "1400m 경주, 출발 후 30초입니다.", []),  # k9
       pt12(33.0, "선두는 1번 Global Hanam.", [[1]], 1),  # k10
       pt12(36.0, "1번 Global Hanam가 선두입니다. 그 뒤로 3번과 6번과 8번 나란히.", [[1], [3, 6, 8]], 1),  # k11, k12
       ev("finish", 88.6, "결승선 통과! 3번 Road To Spear가 가장 먼저 들어옵니다!", winner=3, finish_video_time=94.9,
          work_seconds=0.0)]
V12_EN = [
    "They're off in race 4 at Seoul, a field of 9 over 1400 metres.",
    "Number 5, Unicorn Prince, leads. Number 5 is ahead of number 8. Number 8 is ahead of number 3. Number 8 is ahead "
    "of number 6. Number 3 and number 6 are side by side.",
    "Number 5, Unicorn Prince, still leads. Number 5 is ahead of number 8. Number 8 is ahead of number 3. Number 8 is "
    "ahead of number 6. Number 3 and number 6 are side by side.",
    "In the front group, number 2 and number 4 are side by side. Number 2 is ahead of number 7. Number 4 is ahead of "
    "number 7.",
    "In the front group, number 2 and number 4 are still side by side. Number 2 is still ahead of number 7. Number 4 "
    "is still ahead of number 7.",
    "Race 4 at Seoul over 1400 metres, 21 seconds since the start.",
    "Number 9 is in the front group.",
    "Race 4 at Seoul over 1400 metres, 27 seconds since the start.",
    "A 1400 metre race, 30 seconds since the start.",
    "Number 1, Global Hanam, leads.",
    "Number 1, Global Hanam, leads. Number 1 is ahead of number 3. Number 1 is ahead of number 6. Number 1 is ahead of "
    "number 8. Number 3, number 6 and number 8 are side by side.",
    "Number 3, Road To Spear, is first past the post!"]
V12_STATE = [None, [5, 8, 3, 6], [5, 8, 3, 6], [None, 2, 4, 7], [None, 2, 4, 7], None, [None, 9], None, None, [1],
             [1, 3, 6, 8], [3]]  # None: no state on abstain steps (the scorer keeps the last one)
V11 = [START,
       pt11(9.0, "선두권에 2번 Centi Force, 7번 Pns Work. 7번 Pns Work가 2번 Centi Force보다 앞에 있습니다.", [2, 7],
            order=[{"ahead": 7, "behind": 2, "gap": 0.3}]),  # no pick
       pt11(12.0, "2번 Centi Force, 7번 Pns Work, 계속 선두권입니다.", [2, 7],
            order=[{"ahead": 7, "behind": 2, "gap": 0.3}]),  # k1: repeat, the pair is not said again
       pt11(15.0, "4번 Wonderful Tune Up, 선두에 있습니다. 9번 Senna K도 선두권입니다.", [4, 9], 4),  # k2, k3
       pt11(18.0, "여전히 선두는 4번 Wonderful Tune Up. 선두권에 9번 Senna K.", [4, 9], 4),  # k4
       pt11(21.0, "1번 Global Hanam, 3번 Road To Spear, 5번 Unicorn Prince, 선두권에서 달립니다.", [1, 3, 5]),  # k5
       pt11(24.0, "서울 4경주 1400m, 출발 후 24초가 지났습니다.", []),  # k6
       pt11(27.0, "1400m 경주, 출발 후 27초입니다.", []),  # k7
       pt11(30.0, "선두권에 6번 Into The Galaxy가 있습니다.", [6]),  # k8
       ev("finish", 88.6, "결승선을 통과했습니다. 서울 4경주가 끝났습니다.", winner=None, finish_video_time=94.9,
          work_seconds=0.0)]
V11_EN = [
    V12_EN[0],
    "Number 2, Centi Force, and number 7, Pns Work, are in the front group. Number 7 is ahead of number 2.",
    "Number 2, Centi Force, and number 7, Pns Work, are still in the front group.",
    "Number 4, Wonderful Tune Up, leads. Number 9, Senna K, is in the front group.",
    "Number 4, Wonderful Tune Up, still leads. Number 9, Senna K, is in the front group.",
    "Number 1, Global Hanam, number 3, Road To Spear, and number 5, Unicorn Prince, are in the front group.",
    "Race 4 at Seoul over 1400 metres, 24 seconds since the start.",
    "A 1400 metre race, 27 seconds since the start.",
    "Number 6, Into The Galaxy, is in the front group.",
    "They have crossed the line. Race 4 at Seoul is over."]
V11_STATE = [None, [None, 7, 2], [None, 2, 7], [4, 9], [4, 9], [None, 1, 3, 5], None, None, [None, 6], None]
V12B = [START,  # repeats without a leader, one-horse front group
        pt12(9.0, "선두권은 앞에서부터 8번, 3번과 6번 나란히.", [[8], [3, 6]]),  # k1
        pt12(12.0, "순서는 그대로, 앞에서부터 8번, 3번과 6번 나란히.", [[8], [3, 6]]),  # k2
        pt12(15.0, "선두권은 앞에서부터 4번.", [[4]]),  # k3
        pt12(18.0, "순서는 그대로, 앞에서부터 4번.", [[4]]),  # k4
        ev("finish", 88.6, "결승선 통과! 4번 Wonderful Tune Up가 가장 먼저 들어옵니다!", winner=4,
           finish_video_time=94.9, work_seconds=0.0)]
V12B_EN = [
    V12_EN[0],
    "In the front group, number 8 is ahead of number 3. Number 8 is ahead of number 6. Number 3 and number 6 are side "
    "by side.",
    "In the front group, number 8 is still ahead of number 3. Number 8 is still ahead of number 6. Number 3 and number "
    "6 are still side by side.",
    "Number 4 is in the front group.",
    "Number 4 is still in the front group.",
    "Number 4, Wonderful Tune Up, is first past the post!"]
V12B_STATE = [None, [None, 8, 3, 6], [None, 8, 3, 6], [None, 4], [None, 4], [4]]
ALL_SHAPES = {"start", "filler_long", "filler_short", "wins", "finish_line", "finish_over", "leads", "leads_still",
              "ahead", "ahead_still", "abreast", "abreast_still", "front_ahead", "front_ahead_still", "front_abreast",
              "front_abreast_still", "member", "member_still", "members", "members_still"}
FIXTURE = HERE / "fixtures/team_v12_live_20261025_R06.json"  # teammate v12 output, 10/25 (not an eval day), verbatim
FIXTURE_KEY = "1-20261025-06"
FIXTURE_CARD = {"date": "2026-10-25", "place": "서울", "race": 6, "distance": 1200, "runners": [  # synthetic names
    {"number": n, "name": nm} for n, nm in enumerate(
        ["Silver Arrow", "Morning Bell", "Golden Harbor", "Quiet Thunder", "Ocean Breeze", "Maple Crown",
         "Iron Willow", "Crimson Tide", "Desert Rose", "Lucky Comet"], 1)]}


def live(events, config="v12", card=CARD):
    conf = ("v12 (F2+caps2+top5) + finish-stretch leader" if config == "v12" else "v11 (F2+caps2)") + \
        " + winner call, pattern lines"
    vid = next(r.video_id for r in dataset.load_races("eval") if r.race_key == RACE)
    return {"video": f"videos/R04_{vid}.mp4", "racecard": copy.deepcopy(card), "configuration": conf,
            "waited_for_the_wall_clock": True, "clock": {"start": T0, "finish": 94.9}, "frames_read": 3000,
            "events": copy.deepcopy(events)}


_EX = {}


def common():
    if not _EX:
        fields, vids = N.load_fields(), N.load_video_ids()
        _EX.update(fields=fields, common=EX.build_common(fields, vids))
    return _EX["fields"], _EX["common"]


def claims_of(text, field=None):
    """Assertive non-mention claims and every horse named, for one sentence on its own (extract.py --version v3.3);
    field: default the scorer's field of RACE."""
    fields, com = common()
    cs, _ = EX.extract_race(RACE, EX.lines_to_words([{"t_video": 10.0, "text": text}]), field or fields[RACE], com,
                            "t", False, "v3.3")
    got = sorted((c["predicate"], tuple(c["subject"]), tuple(c["object"] or ())) for c in cs
                 if c["predicate"] != "other" and c["hedge"] == "assertive")
    hedged = [c for c in cs if c["predicate"] != "other" and c["hedge"] != "assertive"]
    horses = {h for c in cs for h in c["subject"] + (c["object"] or [])}
    return got, hedged, horses


def intended(sentence):
    return sorted((c["predicate"], tuple(c["subject"]), tuple(c.get("object", ()))) for c in sentence["claims"])


def run(fn, argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = fn(argv)
    return rc, out.getvalue() + err.getvalue()


class TestRender(unittest.TestCase):
    def test_v12_lines(self):
        r = R.render_live(live(V12), CARD)
        self.assertEqual((r["config"], r["names"], r["place_said"]), ("v12", True, True))
        self.assertEqual([s["text"] for s in r["steps"]], V12_EN)
        self.assertEqual([s["state"] for s in r["steps"]], V12_STATE)
        self.assertEqual([s["order_abstain"] for s in r["steps"]],
                         [True, False, False, False, False, True, False, True, True, False, False, False])

    def test_v12_repeats_without_a_leader(self):
        r = R.render_live(live(V12B), CARD)
        self.assertEqual([s["text"] for s in r["steps"]], V12B_EN)
        self.assertEqual([s["state"] for s in r["steps"]], V12B_STATE)

    def test_v11_lines(self):
        r = R.render_live(live(V11, "v11"), CARD)
        self.assertEqual(r["config"], "v11")
        self.assertEqual([s["text"] for s in r["steps"]], V11_EN)
        self.assertEqual([s["state"] for s in r["steps"]], V11_STATE)
        self.assertEqual([s["order_abstain"] for s in r["steps"]],
                         [True, False, False, False, False, False, True, True, False, True])

    def test_numbers_only_run(self):
        evs = copy.deepcopy(V12)
        bare = {"5번 Unicorn Prince가": "5번이", "5번 Unicorn Prince,": "5번,", "1번 Global Hanam.": "1번.",
                "1번 Global Hanam가": "1번이", "3번 Road To Spear가": "3번이"}  # --no-names: josa follows '번'
        for e in evs:
            for a, b in bare.items():
                e["line"] = e["line"].replace(a, b)
        r = R.render_live(live(evs), CARD)
        self.assertFalse(r["names"])
        self.assertEqual(r["steps"][1]["text"].split(". ")[0], "Number 5 leads")
        self.assertEqual(r["steps"][-1]["text"], "Number 3 is first past the post!")

    def test_logged_line_must_be_rebuilt(self):
        for i, bad in ((1, "5번 Unicorn Prince가 선두입니다. 그 뒤로 8번, 6번과 3번 나란히."),
                       (4, "앞에서부터 2번과 4번 나란히, 7번."),  # a repeat logged as new: counter / repeat misread
                       (5, "서울 4경주 1400m, 출발 후 22초가 지났습니다.")):
            evs = copy.deepcopy(V12)
            evs[i]["line"] = bad
            with self.assertRaises(R.RenderError):
                R.render_live(live(evs), CARD)
        evs = copy.deepcopy(V11)
        evs[2]["order"] = []  # the repeat line does not depend on the pair; the first line does
        R.render_live(live(evs, "v11"), CARD)
        evs[1]["order"] = []
        with self.assertRaises(R.RenderError):
            R.render_live(live(evs, "v11"), CARD)

    def test_said_order_must_open_with_the_leader(self):
        evs = copy.deepcopy(V12)
        evs[1]["said_order"] = [[8], [5], [3, 6]]
        with self.assertRaises(R.RenderError):
            R.render_live(live(evs), CARD)

    def test_card_must_be_the_run_card(self):
        for k, v in (("race", 5), ("distance", 1200), ("date", "2026-11-08"), ("place", "제주")):
            with self.assertRaises(R.RenderError):
                R.render_live(live(V12), {**CARD, k: v})
        self.assertEqual(R.render_live(live(V12), {**CARD, "place": "Seoul"})["steps"][0]["text"], V12_EN[0])
        renamed = {**CARD, "runners": [{**r, "name": "Other Name"} if r["number"] == 5 else r for r in CARD["runners"]]}
        with self.assertRaisesRegex(R.RenderError, "not the card the run was given"):
            R.render_live(live(V12), renamed)
        short = {**CARD, "runners": [r for r in CARD["runners"] if r["number"] != 8]}
        with self.assertRaises(R.RenderError):  # number 8 is said but not on the English card
            R.render_live(live(V12, card=short), short)
        with self.assertRaisesRegex(R.RenderError, "events list"):
            R.render_live({**live(V12), "events": None}, CARD)

    def test_high_cap_numbers(self):
        """live_run says a cap of 11+ only when the card has exactly one runner of 11 or above."""
        card12 = {**CARD, "runners": [{"number": n, "name": ""} for n in range(1, 13)]}
        card11 = {**CARD, "runners": [{"number": n, "name": ""} for n in range(1, 12)]}
        self.assertEqual([R.KoLines(card12, False, "v11").number(n) for n in (3, 11, 12)], [3, None, None])
        self.assertEqual(R.KoLines(card11, False, "v11").number(11), 11)
        line, parts = R.KoLines(card12, False, "v11").point(pt11(9.0, "", [3, 11]))
        self.assertEqual((line, parts["group"]), ("3번, 선두권에서 달립니다.", [3]))

    def test_place_dropped_when_the_resolver_reads_it_as_a_runner(self):
        """1-20261115-06: the resolver reads "Seoul" as number 6 Soul Beat (no shared word)."""
        rk = "1-20261115-06"
        race = next(r for r in dataset.load_races("eval") if r.race_key == rk)
        card = {"date": "2026-11-15", "place": "서울", "race": 6, "distance": race.distance_m,
                "runners": [{"number": x.chulNo, "name": x.hrNameEn.title()} for x in race.card(odds=False).runners]}
        d, n = race.distance_m, len(card["runners"])
        evs = [ev("start", 1.0, f"서울 6경주 {d}m, {n}두가 출발했습니다."),
               pt12(9.0, f"{d}m 경주, 출발 후 9초입니다.", []),  # k1
               pt12(12.0, f"서울 6경주 {d}m, 출발 후 12초가 지났습니다.", []),  # k2
               ev("finish", 80.0, "결승선을 통과했습니다. 서울 6경주가 끝났습니다.", winner=None)]
        fields, _ = common()
        for field in (fields[rk], None):  # the scorer's field, and the card's names
            r = R.render_live(live(evs, card=card), card, field=field)
            self.assertFalse(r["place_said"])
            self.assertEqual([s["text"] for s in r["steps"]],
                             [f"They're off in race 6, a field of {n} over {d} metres.",
                              f"A {d} metre race, 9 seconds since the start.",
                              f"Race 6 over {d} metres, 12 seconds since the start.",
                              "They have crossed the line. Race 6 is over."])
        self.assertTrue(R.render_live(live(V11, "v11"), CARD, field=fields[RACE])["place_said"])

    def test_name_punctuation(self):
        self.assertEqual(R.clean_name("Powerful Mr."), "Powerful Mr")
        self.assertEqual(R.clean_name("Star A.I"), "Star A.I")
        self.assertEqual(R.clean_name("  K-Queen  "), "K-Queen")

    def test_avoided_phrasings(self):
        """Wording the extractor misreads never appears: 'No. N', 'the number', 'leading', bare number lists."""
        texts = [s["text"] for evs, cfg in ((V12, "v12"), (V12B, "v12"), (V11, "v11"))
                 for st in R.render_live(live(evs, cfg), CARD)["steps"] for s in st["sentences"]]
        for t in texts:
            self.assertNotRegex(t, r"\bNo\.|\bthe number\b|\blead(?:ing|er)\b|from the front|:\s*\d")
            self.assertRegex(t, r"[.!]$")

    def test_real_teammate_output(self):
        """A verbatim v12 live.json (10/25 R06, Korean names): every line rebuilds; the English card is synthetic, so
        the runner check is off here (the adapter refuses that unless --not-benchmark)."""
        lv = json.loads(FIXTURE.read_text(encoding="utf-8"))
        with self.assertRaisesRegex(R.RenderError, "not the card the run was given"):
            R.render_live(lv, FIXTURE_CARD)
        r = R.render_live(lv, FIXTURE_CARD, same_runners=False)
        self.assertEqual((r["config"], r["names"], len(r["steps"])), ("v12", True, 24))
        self.assertEqual([s["ko"] for s in r["steps"]], [e["line"] for e in lv["events"]])
        self.assertEqual(r["steps"][2]["text"], "Number 10, Lucky Comet, leads. Number 10 is ahead of number 9. Number "
                                                "10 is ahead of number 1. Number 9 and number 1 are side by side.")
        self.assertEqual(r["steps"][-1]["text"], "Number 9, Desert Rose, is first past the post!")
        field = R.card_field(FIXTURE_CARD)
        for st in r["steps"]:
            for s in st["sentences"]:
                got, hedged, horses = claims_of(s["text"], field)
                self.assertEqual((got, hedged), (intended(s), []), s["text"])
                self.assertEqual(horses, {int(x) for x in re.findall(r"[Nn]umber (\d+)", s["text"])}, s["text"])


class TestExtractorClaims(unittest.TestCase):
    """Each rendered sentence gives exactly its intended claims (assertive), names every horse it mentions, and adds
    nothing, under the scorer's extractor and field for RACE."""

    def test_every_sentence_and_shape(self):
        shapes = set()
        for evs, cfg in ((V12, "v12"), (V12B, "v12"), (V11, "v11")):
            for st in R.render_live(live(evs, cfg), CARD)["steps"]:
                for s in st["sentences"]:
                    got, hedged, horses = claims_of(s["text"])
                    self.assertEqual(got, intended(s), s["text"])
                    self.assertEqual(hedged, [], s["text"])
                    self.assertEqual(horses, {int(x) for x in re.findall(r"[Nn]umber (\d+)", s["text"])}, s["text"])
                    shapes.add(s["shape"])
        self.assertEqual(shapes, ALL_SHAPES)

    def test_lead_phrasings(self):
        self.assertEqual(claims_of("Number 5, Unicorn Prince, leads.")[0], [("leads", (5,), ())])
        self.assertEqual(claims_of("Number 6 is ahead of number 4.")[0], [("ahead_of", (6,), (4,))])
        self.assertEqual(claims_of("Number 3, Road To Spear, is first past the post!")[0], [("wins", (3,), ())])
        self.assertEqual(claims_of("Number 3 and number 6 are side by side.")[0], [])
        # why not: "leading group" asserts a leader, a bare list asserts nothing
        self.assertEqual(claims_of("Number 3 and number 6 are in the leading group.")[0], [("leads", (6,), ())])
        self.assertEqual(claims_of("From the front: 8, 4 and 3.")[0], [])

    def test_whole_race_as_the_scorer_runs_it(self):
        """Lines in one race (phase switch at the winner call): the same claims as the sentences on their own."""
        fields, com = common()
        steps = R.render_live(live(V12), CARD)["steps"]
        lines = [{"t_video": float(e["ready"]), "text": s["text"]} for s, e in zip(steps, V12, strict=True)]
        cs, _ = EX.extract_race(RACE, EX.lines_to_words(lines), fields[RACE], com, "t", False, "v3.3")
        got = sorted((c["predicate"], tuple(c["subject"]), tuple(c["object"] or ())) for c in cs
                     if c["predicate"] != "other" and c["hedge"] == "assertive")
        self.assertEqual(got, sorted(c for s in steps for x in s["sentences"] for c in intended(x)))


MASK = {"condition": "masked", "band_xyxy": [0, 960, 1920, 1080], "fill": 0, "frames_decoded": 3000,
        "frames_masked": 3000}
DONE = {"exit_code": 0, "seconds": 120.0, "finished_utc": "2026-11-30T00:00:00Z"}


class TestAdapter(unittest.TestCase):
    def files(self, d, events=V12, config="v12", mask=MASK, done=DONE, card=CARD, **over):
        """A run_races.py race dir (live.json, mask.json, DONE) and the card; None leaves a file out."""
        rd = Path(d) / RACE
        rd.mkdir(parents=True, exist_ok=True)
        lv = {**live(events, config), **over}
        (rd / "live.json").write_text(json.dumps(lv, ensure_ascii=False), encoding="utf-8")
        for name, obj in (("mask.json", mask), ("DONE", done)):
            if obj is not None:
                (rd / name).write_text(json.dumps(obj), encoding="utf-8")
        cp = Path(d) / "card.json"
        cp.write_text(json.dumps(card, ensure_ascii=False), encoding="utf-8")
        return str(rd / "live.json"), str(cp)

    def adapt(self, d, *extra, race=RACE, **files):
        lp, cp = self.files(d, **files)
        out = Path(d) / "team.jsonl"
        rc, log = run(A.main, ["--race", race, lp, cp, "--out", str(out), "--force", *extra])
        return rc, log, out

    def test_live_json_to_adapter_to_converter(self):
        with tempfile.TemporaryDirectory() as d:
            rc, log, out = self.adapt(d)
            self.assertEqual(rc, 0, log)
            self.assertNotIn("WARNING", log)
            rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["step"] for r in rows], list(range(len(V12))))
            self.assertEqual([r["t_content"] for r in rows], [e["video_time"] for e in V12])
            self.assertEqual([r["t_emit"] for r in rows], [e["ready"] for e in V12])
            self.assertEqual([r["text"] for r in rows], V12_EN)
            self.assertEqual([r.get("state") for r in rows], V12_STATE)
            self.assertEqual(["state" in r for r in rows], [s is not None for s in V12_STATE])  # omitted, not null
            self.assertEqual([r["kind"] for r in rows], ["fallback" if r["order_abstain"] else "claim" for r in rows])
            self.assertEqual(rows[1]["meta"]["ko"], V12[1]["line"])
            self.assertEqual(rows[1]["meta"]["said_order"], [[5], [8], [3, 6]])
            self.assertEqual(rows[-1]["meta"]["winner"], 3)
            man = json.loads(out.with_suffix(".manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(man["render_en_sha256"], A.sha256(R.__file__))
            self.assertEqual(man["out_sha256"], A.sha256(out))
            self.assertEqual((man["benchmark_run"], man["condition"], man["warnings"]), (True, "masked", []))
            self.assertIn("--condition masked --gated", man["convert"])
            race = man["races"][0]
            self.assertEqual((race["video_check"], race["clock_start_minus_release_s"]), ("match", 0.0))
            self.assertEqual(race["run_check"]["problems"], [])
            self.assertEqual(race["run_check"]["mask"]["frames_masked"], 3000)
            self.assertEqual(race["run_check"]["done"]["exit_code"], 0)
            self.assertTrue(race["run_check"]["waited_for_the_wall_clock"])
            self.assertTrue(all(r["meta"]["render"] == f"{R.RENDER_VERSION}:{man['render_en_sha256'][:12]}"
                                for r in rows))
            rc, log = run(C.main, ["validate", str(out), "--gated"])
            self.assertEqual(rc, 0, log)
            conv = Path(d) / "lines"
            rc, log = run(C.main, ["convert", str(out), "--out", str(conv), "--name", "team_v12", "--model",
                                   "identifier-v12", "--gated"])
            self.assertEqual(rc, 0, log)
            lines = [json.loads(x) for x in (conv / f"{RACE}.team-team_v12.masked.jsonl").read_text().splitlines()]
            self.assertEqual([x.get("state") for x in lines], V12_STATE)
            with self.assertRaisesRegex(SystemExit, "exists"):  # no silent overwrite
                lp, cp = str(Path(d) / RACE / "live.json"), str(Path(d) / "card.json")
                run(A.main, ["--race", RACE, lp, cp, "--out", str(out)])

    def refused(self, needle, *extra, race=RACE, **files):
        with tempfile.TemporaryDirectory() as d:
            rc, log, out = self.adapt(d, *extra, race=race, **files)
            self.assertEqual(rc, 1, log)
            self.assertIn("REFUSED", log)
            self.assertIn(needle, log)
            self.assertFalse(out.exists())

    def test_not_a_benchmark_run_is_refused(self):
        self.refused("a --no-wait test", waited_for_the_wall_clock=False)
        self.refused("mask.json missing", mask=None)
        self.refused("is not --condition masked", mask={**MASK, "condition": "ticker", "frames_masked": 0})
        self.refused("frames_masked 2999 != frames_decoded 3000", mask={**MASK, "frames_masked": 2999})
        self.refused("saw no frames", mask={**MASK, "frames_decoded": 0, "frames_masked": 0})
        self.refused("bypassed the capture", frames_read=3500)
        self.refused("DONE missing", done=None)
        self.refused("DONE exit_code 3", done={**DONE, "exit_code": 3})
        self.refused("not the card the run was given",
                     card={**CARD, "runners": [{**r, "name": r["name"].upper()} for r in CARD["runners"]]})
        self.refused("is not --condition ticker", "--condition", "ticker")

    def test_clock_offset_on_the_release_video_is_a_warning(self):
        # The model's own start detection can be off on the release video (seen on 3 of 52 eval races): the rows
        # are still on the release video's clock, so the race is scored and the offset is reported.
        with tempfile.TemporaryDirectory() as d:
            rc, log, out = self.adapt(d, clock={"start": T0 - 12.0, "finish": 94.9})
            self.assertEqual(rc, 0, log)
            self.assertIn("WARNING", log)
            self.assertIn("the model's start detection, on the release video", log)
            man = json.loads(out.with_suffix(".manifest.json").read_text(encoding="utf-8"))
            race = man["races"][0]
            self.assertEqual((race["video_check"], race["clock_start_minus_release_s"]), ("match", -12.0))
            self.assertTrue(man["benchmark_run"])
            self.assertEqual(len(man["warnings"]), 1)

    def test_other_refusals(self):
        self.refused("another race's video", video="videos/R01_8gj1svKdNMI.mp4")
        self.refused("not the release video's clock", video="videos/R04_unknown.mp4",
                     clock={"start": T0 + 3.0, "finish": 94.9})
        bad = copy.deepcopy(V12)
        bad[3]["line"] = "앞에서부터 4번과 2번 나란히, 7번."
        self.refused("is not rebuilt from its fields", events=bad)
        self.refused("neither v11 nor v12", configuration="v13 (x)")
        self.refused("is not race 1-20261107-05", race="1-20261107-05")
        self.refused("malformed input", events=[{k: v for k, v in e.items() if k != "video_time"} for e in V12])
        self.refused("events list", events={"kind": "start"})

    def test_ticker_run(self):
        with tempfile.TemporaryDirectory() as d:
            rc, log, out = self.adapt(d, "--condition", "ticker", mask={**MASK, "condition": "ticker",
                                                                         "frames_masked": 0, "fill": None})
            self.assertEqual(rc, 0, log)
            man = json.loads(out.with_suffix(".manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(man["condition"], "ticker")
            self.assertIn("--condition ticker --gated", man["convert"])

    def test_not_benchmark_override_is_stamped(self):
        with tempfile.TemporaryDirectory() as d:
            rc, log, out = self.adapt(d, "--not-benchmark", "unit test", mask=None, done=None,
                                      waited_for_the_wall_clock=False)
            self.assertEqual(rc, 0, log)
            self.assertIn("NOT a benchmark run", log)
            man = json.loads(out.with_suffix(".manifest.json").read_text(encoding="utf-8"))
            self.assertEqual((man["benchmark_run"], man["not_benchmark"]), (False, "unit test"))
            self.assertEqual(len(man["races"][0]["run_check"]["problems"]), 3)
            self.assertTrue(all("not a benchmark run" in w for w in man["warnings"]))

    def test_races_without_events_or_finish_are_kept_with_a_warning(self):
        with tempfile.TemporaryDirectory() as d:
            rc, log, out = self.adapt(d, events=[])
            self.assertEqual(rc, 0, log)
            self.assertIn(f"WARNING {RACE}: no events", log)
            self.assertEqual(out.read_text(encoding="utf-8"), "")
            man = json.loads(out.with_suffix(".manifest.json").read_text(encoding="utf-8"))
            self.assertEqual((man["rows"], man["races"][0]["steps"]), (0, 0))
            self.assertIn("no events", man["warnings"][0])
        with tempfile.TemporaryDirectory() as d:
            rc, log, out = self.adapt(d, events=V12[:-1])
            self.assertEqual(rc, 0, log)
            self.assertIn("no finish event", log)
            self.assertEqual(len(out.read_text(encoding="utf-8").splitlines()), len(V12) - 1)
            man = json.loads(out.with_suffix(".manifest.json").read_text(encoding="utf-8"))
            self.assertIn("no finish event", man["races"][0]["warnings"][0])

    def test_real_teammate_output_needs_the_override(self):
        """The 10/25 fixture has no mask.json / DONE and Korean card names: refused, converted only when stamped."""
        with tempfile.TemporaryDirectory() as d:
            rd = Path(d) / FIXTURE_KEY
            rd.mkdir()
            (rd / "live.json").write_bytes(FIXTURE.read_bytes())
            cp = Path(d) / "card.json"
            cp.write_text(json.dumps(FIXTURE_CARD, ensure_ascii=False), encoding="utf-8")
            out = Path(d) / "team.jsonl"
            argv = ["--race", FIXTURE_KEY, str(rd / "live.json"), str(cp), "--out", str(out), "--force"]
            rc, log = run(A.main, argv)
            self.assertEqual(rc, 1, log)
            for needle in ("mask.json missing", "DONE missing", "not the card the run was given"):
                self.assertIn(needle, log)
            rc, log = run(A.main, argv + ["--not-benchmark", "10/25 teammate test output"])
            self.assertEqual(rc, 0, log)
            man = json.loads(out.with_suffix(".manifest.json").read_text(encoding="utf-8"))
            self.assertEqual((man["rows"], man["races"][0]["video_check"]), (24, "match"))
            self.assertFalse(man["benchmark_run"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
