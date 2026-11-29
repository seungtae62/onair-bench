"""Tests for the confirmed-fact matcher (src/scoring/confirmed_facts.py; synthetic sheet on the real field of race
1-20261101-01: 1 BOSTON HARBOR, 2 RISING STORM, 3 RUSH QUEEN, 4 NOW DAYS, 5 WINNER RISING, 6 MORNING BELL, 7 NARU PARK,
8 COWBOY STAR, 9 NURI CHAMP, 10 AWESOME MORNING, 11 WAWA SOCKS).

Run: uv run python -I -B src/scoring/test_confirmed_facts.py
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import confirmed_facts as CF  # noqa: E402

RK = "1-20261101-01"


def fact(typ, num, fld, value):
    return {"id": CF.fact_key(typ, num, fld), "subject": {"type": typ, "number": num}, "field": fld, "value": value,
            "text": "", "status": "card"}


FACTS = [
    fact("horse", 5, "jockey", "Song Jae-chul"), fact("horse", 5, "trainer", "Song Moon-gil"),
    fact("horse", 5, "career", {"starts": 0, "wins": 0}), fact("horse", 5, "debut", True),
    fact("horse", 5, "weight", 53), fact("horse", 5, "age_sex", "2yo filly"), fact("horse", 5, "origin", "Korea"),
    fact("horse", 3, "jockey", "Moon Se-young"), fact("horse", 3, "trainer", "Kim Young-kwan"),
    fact("horse", 3, "career", {"starts": 12, "wins": 3}), fact("horse", 3, "wins_1y", 2),
    fact("horse", 3, "age_sex", {"age": 4, "sex": "F"}), fact("horse", 3, "weight", 56.5),
    fact("horse", 3, "rating", 65), fact("horse", 3, "origin", "USA"), fact("horse", 3, "debut", False),
    fact("horse", 3, "layoff", 35), fact("horse", 3, "last_finish", 2),
    fact("horse", 3, "distance_record", {"starts": 4, "wins": 1}),
    fact("jockey", 3, "career_wins", 512), fact("jockey", 3, "wins_1y", 40),
    fact("jockey", 3, "with_horse", {"starts": 5, "wins": 2}),
    fact("trainer", 3, "career_wins", 300), fact("trainer", 3, "wins_1y", 25), fact("trainer", 3, "runners_here", 2),
    fact("horse", 8, "jockey", "Lee Hyuk"), fact("horse", 8, "trainer", "Kim Young-kwan"),
    fact("race", None, "runners", 11), fact("race", None, "distance", 1200), fact("race", None, "class", "Class 6"),
    fact("race", None, "name", "Owners Cup"), fact("race", None, "weather", "Fine"),
    fact("race", None, "track", {"going": "good", "moisture_pct": 8}),
    fact("race", None, "meeting", {"course": "Seoul", "race_no": 1}),
]


class TestMatcher(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fields, vids = CF.N.load_fields(), CF.N.load_video_ids()
        cls.sheet = CF.Sheet(RK, FACTS)
        cls.bare = CF.Sheet(RK, [f for f in FACTS if f["subject"]["type"] != "race"])  # no race facts
        cls.m = CF.Matcher(fields, CF.EX.build_common(fields, vids), [cls.sheet])

    def got(self, text, sheet=None):
        return [(x["key"], x["verdict"]) for x in self.m.mentions(RK, text, sheet or self.sheet)]

    def check(self, cases, sheet=None):
        for text, want in cases:
            with self.subTest(text=text):
                self.assertEqual(self.got(text, sheet), want)

    def test_person_fields(self):
        self.check([
            ("Rush Queen, ridden by Moon Se-young, is drawn wide.", [("horse.3.jockey", "correct")]),
            ("Rush Queen with Song Jae-chul aboard.", [("horse.3.jockey", "wrong")]),
            ("Morning Bell is ridden by Lee Hyuk.", [("horse.6.jockey", "unconfirmed")]),
            ("Winner Rising and Song Jae Chul.", [("horse.5.jockey", "correct")]),  # adjacent pair, no cue
            ("Winner Rising and Moon Se-young.", []),  # a pair that does not match is no mention
            ("Winner Rising, Song Jae-chul aboard.", [("horse.5.jockey", "correct")]),
            ("Song Jae-chul aboard Winner Rising.", []),  # names.py skips names after 'aboard' (CONTEXT_SKIP)
            ("Rush Queen is trained by Kim Young-kwan.", [("horse.3.trainer", "correct")]),
            ("Rush Queen is trained by Song Moon-gil.", [("horse.3.trainer", "wrong")]),
            ("Morning Bell, trained by Song Moon Gil.", [("horse.6.trainer", "unconfirmed")]),
            ("Rush Queen, ridden by Kim Chulsoo, leads.", []),  # unknown person: no mention
        ])

    def test_records(self):
        self.check([
            ("Rush Queen has 3 wins from 12 starts.", [("horse.3.career", "correct")]),
            ("Rush Queen has won 4 of 12 starts.", [("horse.3.career", "wrong")]),
            ("Morning Bell has 2 wins from 9 starts.", [("horse.6.career", "unconfirmed")]),
            ("Rush Queen, after 12 starts, is still improving.", [("horse.3.career", "correct")]),
            ("Rush Queen: 12 starts, 3 wins.", [("horse.3.career", "correct")]),
            ("Rush Queen has 2 wins this year.", [("horse.3.wins_1y", "correct")]),
            ("Rush Queen has 5 wins in the last 12 months.", [("horse.3.wins_1y", "wrong")]),
            ("Winner Rising has 2 wins this year.", [("horse.5.wins_1y", "unconfirmed")]),
            ("Rush Queen has 1 win from 4 starts at this distance.", [("horse.3.distance_record", "correct")]),
            ("Rush Queen has won 2 of 4 over this trip.", [("horse.3.distance_record", "wrong")]),
            ("Morning Bell has 1 win from 3 starts at the distance.", [("horse.6.distance_record", "unconfirmed")]),
            ("Rush Queen has 3 wins from 12 starts this year at this distance.", []),  # two qualifiers: unsure
            ("Rush Queen is having her 13th start.", [("horse.3.career", "correct")]),  # 13th start: 12 before
        ])

    def test_person_records(self):
        self.check([
            ("Moon Se-young has 512 career wins.", [("jockey.3.career_wins", "correct")]),
            ("Moon Se-young has 600 wins.", [("jockey.3.career_wins", "wrong")]),
            ("Lee Hyuk has 100 career wins.", [("jockey.8.career_wins", "unconfirmed")]),
            ("Moon Se-young has 40 wins this year.", [("jockey.3.wins_1y", "correct")]),
            ("Moon Se-young has 30 winners this season.", [("jockey.3.wins_1y", "wrong")]),
            ("Song Jae-chul has 20 wins this year.", [("jockey.5.wins_1y", "unconfirmed")]),
            ("Moon Se-young has 2 wins from 5 rides on Rush Queen.", [("jockey.3.with_horse", "correct")]),
            ("Moon Se-young has ridden Rush Queen 4 times.", [("jockey.3.with_horse", "wrong")]),
            ("Lee Hyuk has ridden Cowboy Star 3 times.", [("jockey.8.with_horse", "unconfirmed")]),
            ("Moon Se-young has ridden Winner Rising 4 times.", []),  # not his runner here
            ("Kim Young-kwan has 300 career wins.", [("trainer.3.career_wins", "correct")]),
            ("Kim Young-kwan has 250 winners.", [("trainer.3.career_wins", "wrong")]),
            ("Song Moon-gil has 100 career wins.", [("trainer.5.career_wins", "unconfirmed")]),
            ("Kim Young-kwan has 25 winners this year.", [("trainer.3.wins_1y", "correct")]),
            ("Kim Young-kwan saddles 2 runners.", [("trainer.3.runners_here", "correct")]),
            ("Kim Young-kwan has 3 runners in this race.", [("trainer.3.runners_here", "wrong")]),
            ("Song Moon-gil has 2 runners here.", [("trainer.5.runners_here", "wrong")]),  # derived: 1 runner
            ("Song Moon-gil has 1 runner here.", [("trainer.5.runners_here", "correct")]),
            ("Trainer Kim Young-kwan has 2 runners in this race.", [("trainer.3.runners_here", "correct")]),
        ])

    def test_horse_fields(self):
        self.check([
            ("Rush Queen is a four-year-old filly.", [("horse.3.age_sex", "correct")]),
            ("Rush Queen is a five-year-old mare.", [("horse.3.age_sex", "wrong")]),
            ("Morning Bell is a three-year-old colt.", [("horse.6.age_sex", "unconfirmed")]),
            ("Rush Queen carries 56.5 kg.", [("horse.3.weight", "correct")]),
            ("Rush Queen carries 55 kilos.", [("horse.3.weight", "wrong")]),
            ("Morning Bell carries 54 kg.", [("horse.6.weight", "unconfirmed")]),
            ("Rush Queen weighs 481 kg.", []),  # body weight: outside the carried-weight range
            ("Rush Queen is rated 65.", [("horse.3.rating", "correct")]),
            ("Rush Queen has a rating of 70.", [("horse.3.rating", "wrong")]),
            ("Winner Rising is rated 40.", [("horse.5.rating", "unconfirmed")]),
            ("Rush Queen is an American import.", [("horse.3.origin", "correct")]),
            ("Rush Queen is Korean bred.", [("horse.3.origin", "wrong")]),
            ("Morning Bell is a Korean bred filly.", [("horse.6.origin", "unconfirmed")]),
            ("Winner Rising makes her debut.", [("horse.5.debut", "correct")]),
            ("Rush Queen makes her debut.", [("horse.3.debut", "wrong")]),
            ("Morning Bell is a debutant.", [("horse.6.debut", "unconfirmed")]),
            ("Rush Queen returns after 35 days off.", [("horse.3.layoff", "correct")]),
            ("Rush Queen has had 60 days off.", [("horse.3.layoff", "wrong")]),
            ("Morning Bell is back from a 90 day break.", [("horse.6.layoff", "unconfirmed")]),
            ("Rush Queen finished second last start.", [("horse.3.last_finish", "correct")]),
            ("Rush Queen won her last start.", [("horse.3.last_finish", "wrong")]),
            ("Morning Bell was third last time out.", [("horse.6.last_finish", "unconfirmed")]),
            ("Rush Queen is in the gate. She carries 56.5 kg.", [("horse.3.weight", "correct")]),  # pronoun
        ])

    def test_unsure_runner_supports_correct_only(self):
        """'Rash Quean' resolves to Rush Queen with a name score below SURE_NAME: a correct value is a mention, a wrong
        or unconfirmed one is dropped (the runner reference may be a mis-resolution)."""
        self.check([("Rash Quean carries 56.5 kg.", [("horse.3.weight", "correct")]),
                    ("Rash Quean carries 55 kg.", []),
                    ("Rash Quean has 2 wins from 9 starts at this distance.", []),
                    ("Rash Quean, ridden by Song Jae-chul.", []),
                    ("Rush Queen carries 55 kg.", [("horse.3.weight", "wrong")])])

    def test_review_fixes(self):
        """review-ciu M2: unsure subjects, race cues, form cues, rating bands, record clauses, sex words."""
        self.check([
            ("Rush Queen is in the gate. She carries 55 kg.", []),  # pronoun: correct only
            ("Rush Queen leads the field early on, ridden by Song Jae-chul.", []),  # far runner: correct only
            ("Rush Queen leads the field early on, ridden by Moon Se-young.", [("horse.3.jockey", "correct")]),
            ("Rush Queen is a four-year-old horse.", [("horse.3.age_sex", "correct")]),  # age only
            ("Rush Queen is a five-year-old horse.", [("horse.3.age_sex", "wrong")]),
            ("Eleven runners.", []),  # no race cue
            ("There are 11 runners in the field.", [("race.runners", "correct")]),
            ("Twelve horses go to post.", [("race.runners", "wrong")]),
            ("Rush Queen is clear at the 1200 metres.", []),
            ("They have 1200 metres to run.", []),
            ("It is a 1200-metre race.", [("race.distance", "correct")]),
            ("Rush Queen won a class 5 race last time.", []),  # another race
            ("Rush Queen drops from class 4.", []),
            ("Rush Queen is rated 65 to 70.", []),  # a band
            ("Rush Queen, rated 60-80, is drawn wide.", []),
            ("Moon Se-young has 3 wins today.", []),  # today's figure
            ("Moon Se-young has 512 career wins at Seoul.", []),  # course figure
            ("Rush Queen has 3 wins from 12 starts, the last at this distance.", [("horse.3.career", "correct")]),
            ("This is race 1 at Seoul.", [("race.meeting", "correct")]),
            ("Race three is next.", []),  # race number: correct only (may name another race)
            ("Next up is race 2.", []), ("Coming up next, race 2 at Seoul.", []),
            ("She ran well in race 2 earlier today.", []), ("They are off in race 1.", [("race.meeting", "correct")]),
            ("Moon Se-young rode the winner of race 6 yesterday.", []), ("Moon Se-young won race 4 last week.", []),
            ("Rush Queen won race 3 last week.", []),
            ("Rush Queen had its previous start 35 days ago.", [("horse.3.layoff", "correct")]),
            ("Jockey Moon Se-young has no previous rides on Rush Queen.",
             [("jockey.3.with_horse", "wrong"), ("horse.3.jockey", "correct")]),  # the template also pairs them
            ("Jockey Moon Se-young has no previous rides on Winner Rising.", []),  # not his runner here
        ])

    def test_review_ciu_probes(self):
        """review-ciu M2 probe sentences verbatim (A/B: real sheets, C: this file's synthetic sheet) with the
        verdicts the review accepts (no wrong verdict in any of them), plus its controls (D) that must stay."""
        self.check([  # C: synthetic sheet
            ("Moon Se-young already has 2 winners today.", []),
            ("Moon Se-young, with 3 winners on the card, rides Rush Queen.", []),
            ("Kim Young-kwan has 2 winners today.", []),
            ("Rush Queen has 3 wins from 12 starts, 2 of them this year.", [("horse.3.career", "correct")]),
            ("Rush Queen has won 3 of 12, and this year she has 2 wins.", [("horse.3.career", "correct")]),
            ("Rush Queen has 3 wins from 12 starts and Moon Se-young has 40 wins this year.",
             [("horse.3.career", "correct"), ("jockey.3.wins_1y", "correct")]),
            ("Rush Queen is rated 3 to 1.", []),
            ("Rush Queen has 2 wins at Seoul.", []),
            ("Rush Queen 2nd, last start winner Winner Rising 3rd.", [("horse.5.last_finish", "unconfirmed")]),
            ("Rush Queen, ridden by Moon Se-young. He has 512 career wins.", [("horse.3.jockey", "correct")]),
            ("Rush Queen goes clear. He has 40 wins this year.", []),
            ("Rush Queen goes clear. His jockey has 40 wins this year.", []),
            # D: controls (legitimate verdicts)
            ("Rush Queen won her last start by 3 lengths.", [("horse.3.last_finish", "wrong")]),
            ("Rush Queen won on debut.", []), ("Rush Queen did the same on debut.", []),  # a past debut (review v2)
            ("Rush Queen was second on debut last year.", []),
            ("Winner Rising makes her debut.", [("horse.5.debut", "correct")]),
            ("Rush Queen was second last time out and has 3 wins from 12 starts.",
             [("horse.3.last_finish", "correct"), ("horse.3.career", "correct")]),
            ("Rush Queen, trained by Kim Young-kwan, has 3 wins from 12 starts.",
             [("horse.3.trainer", "correct"), ("horse.3.career", "correct")]),
        ])
        sdir = Path(HERE).parents[1] / "data/interim/sheets"
        if not (sdir / f"{RK}.json").is_file():
            self.skipTest("real sheets not present")
        real = CF.load_sheets(sdir, CF.sheet_races(sdir))
        m = CF.Matcher(CF.N.load_fields(), self.m.common, real.values())
        cases = {RK: [  # A + D on 1-20261101-01 (Rush Queen #3: 2yo filly, jockey Jo Sang Beom; Song Jae Chul on #5)
            ("Rush Queen is a two-year-old horse.", [("horse.3.age_sex", "correct")]),
            ("Rush Queen, a 2 year old horse, carries 53 kilos.", [("horse.3.weight", "correct"),
                                                                    ("horse.3.age_sex", "correct")]),
            ("Two runners fight it out at the line.", []), ("The two runners fight it out.", []),
            ("The leaders pass the 1000 metres.", []), ("They pass the 1400 metres point.", []),
            ("She won a class 4 race last time.", []), ("Rush Queen drops from class 4.", []),
            ("Winner Rising goes past Rush Queen, ridden by Song Jae Chul.", [("horse.5.jockey", "correct")]),
            ("Rush Queen leads, with Song Jae Chul pushing along in second.", []),
            ("Rush Queen leads, Song Jae Chul aboard Winner Rising in second.", []),
            ("Rush Queen in front, Song Jae Chul up on the outside.", []),
            ("Song Jae Chul already has 2 winners today.", []),
            ("Song Jae Chul, with 3 winners today, rides Winner Rising.", []),
            ("The going is fast.", [("race.track", "wrong")]),
            ("The weather is clear and the track is good.", [("race.weather", "wrong"), ("race.track", "wrong")]),
            ("Now 10 runners in the field.", []),  # 'in the field' is correct-only (review v2)
            ("Four horses line up across the track.", []), ("Three line up for the finish.", []),
            ("Only 2 in the field can win from here.", []),
            ("The 3 runners in the field at the back are struggling.", []),
            ("11 runners go to post.", [("race.runners", "correct")]),
            ("There are 11 runners in the field.", [("race.runners", "correct")]),
            ("Rush Queen leads Winner Rising, ridden by Song Jae Chul.", [("horse.5.jockey", "correct")]),
            ("Number 3 leads number 5, ridden by Song Jae Chul.", [("horse.5.jockey", "correct")]),
            ("Rush Queen carrying 53 into the straight.", [("horse.3.weight", "correct")]),
            ("A dull afternoon.", []),  # cloudy words on a rainy day: not comparable
        ], "1-20261101-03": [("Number 2 is a three year old horse.", [("horse.2.age_sex", "correct")])]}
        for rk, cs in cases.items():
            for text, want in cs:
                with self.subTest(race=rk, text=text):
                    self.assertEqual([(x["key"], x["verdict"]) for x in m.mentions(rk, text, real[rk])], want)

    def test_sheet_key_identity(self):
        s = CF.Sheet(RK, [dict(fact("horse", 3, "weight", 56.5), key="horse:0050001:weight")])
        (x,) = self.m.mentions(RK, "Rush Queen carries 56.5 kg.", s)
        self.assertEqual((x["key"], x["sheet_key"]), ("horse.3.weight", "horse:0050001:weight"))
        (y,) = self.m.mentions(RK, "Morning Bell carries 56.5 kg.", s)
        self.assertEqual((y["verdict"], y["sheet_key"]), ("unconfirmed", None))

    def test_debut_from_career(self):
        """No debut fact: a first-start mention is checked against career starts."""
        s = CF.Sheet(RK, [fact("horse", 6, "career", {"starts": 7, "wins": 1}),
                          fact("horse", 2, "career", {"starts": 0, "wins": 0})])
        self.check([("Morning Bell makes her debut.", [("horse.6.career", "wrong")]),
                    ("Rising Storm is having her first start.", [("horse.2.career", "correct")])], s)

    def test_race_fields(self):
        self.check([
            ("Eleven runners go to post.", [("race.runners", "correct")]),
            ("A field of 12.", [("race.runners", "wrong")]),
            ("They race over 1,200 metres.", [("race.distance", "correct")]),
            ("Over 1400 metres today.", [("race.distance", "wrong")]),
            ("A Class 6 handicap.", [("race.class", "correct")]),
            ("This is a class 5 race.", [("race.class", "wrong")]),
            ("Welcome to the Owners Cup.", [("race.name", "correct")]),
            ("A sunny afternoon here.", [("race.weather", "correct")]),
            ("Racing under cloudy skies.", [("race.weather", "wrong")]),
            ("The track is rated good.", [("race.track", "correct")]),
            ("They race on a sloppy track.", [("race.track", "wrong")]),
            ("8% moisture on the dirt.", [("race.track", "correct")]),
        ])
        self.check([("Eleven runners go to post.", [("race.runners", "unconfirmed")]),
                    ("They race over 1,200 metres.", [("race.distance", "unconfirmed")]),
                    ("A Class 6 handicap.", [("race.class", "unconfirmed")]),
                    ("A sunny afternoon here.", [("race.weather", "unconfirmed")]),
                    ("The track is rated good.", [("race.track", "unconfirmed")]),
                    ("Welcome to the Owners Cup.", [])], self.bare)

    def test_no_false_positive_on_order_lines(self):
        for text in ["Number 3 leads by two lengths.", "Rush Queen goes to the front, Winner Rising second.",
                     "With 400 metres to go number 3 leads.", "1000 metres to go and they are going fast.",
                     "The first 3 runners are clear.", "Number 5 wins it!", "5 wins it.", "Two of them clear.",
                     "Number 3 is third, last time I looked she was fifth.", "They have run 1200 metres.",
                     "Number 3 makes a second run.", "Rush Queen and Winner Rising fight it out.",
                     "Ten lengths clear at the 1000 metres mark.", "The leading 2 runners have gone clear.",
                     "Number 3, Rush Queen, the red cap, leads number 5.", "Rush Queen is going good now.",
                     "Into the final 200 metres, number 3 by a length."]:
            with self.subTest(text=text):
                self.assertEqual(self.got(text), [])

    def test_span_and_audit_fields(self):
        text = "Number 5 Winner Rising carries 53 kilos."
        (x,) = self.m.mentions(RK, text, self.sheet)
        self.assertEqual(text[x["span"][0]:x["span"][1]], "carries 53 kilos.")
        self.assertEqual((x["key"], x["fact_id"], x["said"], x["sheet"], x["rule"]),
                         ("horse.5.weight", "horse.5.weight", 53, 53, "weight_cue"))

    def test_deterministic(self):
        text = "Rush Queen, ridden by Moon Se-young, carries 56.5 kg and has 3 wins from 12 starts."
        a = self.m.mentions(RK, text, self.sheet)
        self.assertEqual(a, self.m.mentions(RK, text, self.sheet))
        self.assertEqual([x["key"] for x in a], ["horse.3.jockey", "horse.3.weight", "horse.3.career"])


class TestSheet(unittest.TestCase):
    def test_validation_and_load(self):
        with self.assertRaises(ValueError):
            CF.Sheet(RK, [fact("horse", 3, "odds", 2.5)])  # not a confirmed fact
        with self.assertRaises(ValueError):
            CF.Sheet(RK, [fact("race", 3, "distance", 1200)])  # race facts have no number
        with self.assertRaises(ValueError):
            CF.Sheet(RK, [fact("horse", 3, "weight", 55), fact("horse", 3, "weight", 56)])
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / f"{RK}.json").write_text(json.dumps({"race_key": RK, "facts": FACTS}))
            (Path(d) / "FIELD_MAP.json").write_text("{}")  # not a race-key file name: ignored
            self.assertEqual(CF.sheet_races(d), [RK])
            got = CF.load_sheets(d, [RK, "1-20261101-02"])
            self.assertEqual(list(got), [RK])
            self.assertEqual(got[RK].horses_of(next(iter(CF.norm_name("Kim Young-kwan"))), "trainer"), [3, 8])

    def test_compare_values(self):
        self.assertTrue(CF.compare("career", {"wins": 3.0}, {"starts": 12, "wins": 3}))
        self.assertIsNone(CF.compare("career", {"places": 1.0}, {"starts": 12, "wins": 3}))
        self.assertIsNone(CF.compare("age_sex", {"age": 4.0, "sex": "female"}, "4세 암"))  # dict form only
        self.assertTrue(CF.compare("age_sex", {"age": 4.0, "sex": "female"}, {"age": 4, "sex": "암"}))
        self.assertTrue(CF.compare("origin", "KOR", "한"))
        self.assertTrue(CF.compare("track", {"going": {"dry"}}, "건조"))
        self.assertTrue(CF.compare("track", {"going": {"moist"}}, {"going": "", "moisture_pct": 12}))  # % fallback
        self.assertIsNone(CF.compare("track", {"moisture": 12.0}, "12%"))  # numbers only from a named key
        self.assertIsNone(CF.compare("weight", 53.0, "53 kg"))  # numbers only from int / float
        self.assertIsNone(CF.compare("career", {"wins": 3.0}, "12 starts, 3 wins"))
        self.assertTrue(CF.compare("class", 6.0, "Class 6"))
        self.assertIsNone(CF.compare("class", 6.0, "Open"))
        self.assertFalse(CF.compare("meeting", {"race_no": 1.0, "course": "busan"}, {"course": "Seoul", "race_no": 1}))
        real = {"going": "wet", "moisture_pct": 10}  # data/interim/sheets form (KRA English result page)
        self.assertTrue(CF.compare("track", {"going": CF.GOING_TEXT["wet"]}, real))
        self.assertFalse(CF.compare("track", {"going": CF.GOING_TEXT["good"]}, real))
        self.assertTrue(CF.compare("track", {"moisture": 10.0}, real))
        self.assertTrue(CF.compare("age_sex", {"age": 2.0, "sex": "male"}, {"age": 2, "sex": "colt"}))
        self.assertIsNone(CF.compare("weather", "clear", "unknown"))
        self.assertTrue(CF.compare("jockey", CF.norm_name("Jae-chul Song"), "SONG JAECHUL"))

    def test_interpretation(self):
        self.assertTrue(CF.interpretation("She is in good form and should win this."))
        self.assertEqual(CF.interpretation("Number 3 leads by two lengths."), [])


if __name__ == "__main__":
    unittest.main(verbosity=1)
