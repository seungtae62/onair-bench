"""Sheet lines vs the scorer's claim extractor: no line may read as an order or finish claim.

Run: uv run python -I -W error::ResourceWarning src/tests_confirmed/test_no_order_claims.py   (slow: about 3 min;
the extractor takes about 8 ms per line). Rule sets: src/claims v2 (frozen) and v3.3 (score_run.PRIMARY); the
checkable predicates are read from src/claims/report.py. Every TEMPLATES entry is rendered with every sample value
and real runner names; every line of every built (local) sheet is checked, in context and alone.
"""

import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
sys.path.insert(0, SRC)
sys.path.insert(0, HERE)

from confirmed import sheet  # noqa: E402
from confirmed.facts import ctx_of  # noqa: E402
from test_confirmed import RACES, local, local_sheet, read  # noqa: E402


class TestNoOrderClaims(unittest.TestCase):
    """No sheet line may read as an order or finish claim to the scorer's extractor (src/claims v2 frozen and v3.3
    primary): every TEMPLATES entry with sample values and real names, and every line of every built sheet."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, os.path.join(SRC, "claims"))
        import extract
        import names
        cls.E, cls.fields = extract, names.load_fields()
        cls.common = extract.build_common(cls.fields, names.load_video_ids())
        m = re.search(r"checkable = \{([^}]*)\}", read(os.path.join(SRC, "claims", "report.py")).decode())
        cls.checkable = set(re.findall(r'"(\w+)"', m.group(1)))
        assert {"last", "leads", "wins", "finish_rank"} <= cls.checkable

    def bad_claims(self, race_key, texts, gap=1.0):
        """Checkable claims the extractor reads from the lines (one line per gap seconds), both rule sets."""
        out = []
        for ver in ("v2", "v3.3"):
            lines = [{"t_video": 10.0 + gap * i, "text": t} for i, t in enumerate(texts)]
            claims, _ = self.E.extract_race(race_key, self.E.lines_to_words(lines), self.fields[race_key],
                                            self.common, "sheet", False, ver)
            out += [(ver, c["predicate"], c.get("text") or c.get("_kwtext")) for c in claims
                    if c["predicate"] in self.checkable]
        return out

    def check_lines(self, race_key, texts, singles):
        """Dense (1 s apart: context, antecedents, phase switch), sparse (20 s apart: each line on its own, beyond
        the extractor's 8 s antecedent window) and, when singles, one call per line (about 27 ms per call)."""
        self.assertEqual(self.bad_claims(race_key, texts), [], race_key)
        self.assertEqual(self.bad_claims(race_key, texts, gap=20.0), [], race_key)
        for t in texts if singles else []:
            self.assertEqual(self.bad_claims(race_key, [t]), [], t)

    def test_templates(self):
        samples = {"meeting": [{"course": "Seoul", "race_no": 1}], "runners": [11], "distance": [1000],
                   "class": ["Class 6", "Open"], "name": ["Munhwa Ilbo Trophy"], "weather": ["rainy"],
                   "track": [{"going": "wet", "moisture_pct": 10}], "career": [{"starts": 12, "wins": 3},
                                                                              {"starts": 1, "wins": 1}],
                   "wins_1y": [0, 1, 45], "age_sex": [{"age": 2, "sex": "filly"}], "weight": [53, 52.5],
                   "rating": [29], "origin": ["Korea", "USA"], "debut": ["first start"], "layoff": [1, 30],
                   "last_finish": [1, 2, 3, 11], "distance_record": [{"starts": 2, "wins": 1}],
                   "with_horse": [sheet.NO_RIDES, {"starts": 3, "wins": 1}], "runners_here": [2, 3]}
        for i, race in enumerate(r for r in RACES if r.race_key in self.name_races()):
            card = local(race.race_key)[0]
            texts = []
            for r in card["runners"]:
                for imported in (False, True):
                    c = dict(ctx_of(card, r), listed=True, imported=imported)
                    texts += [fn(v, c) for (t, fld), fn in sheet.TEMPLATES.items()
                              if not imported or fld in ("career", "distance_record")
                              for v in samples.get(fld, [r.get(fld)])]
            self.check_lines(race.race_key, texts, singles=i == 0)

    @staticmethod
    def name_races():
        """First race of each race day: about 50 runners' names for the computed-line templates (the built-sheet
        test below covers every runner's card lines)."""
        firsts = {}
        for r in RACES:
            firsts.setdefault(r.race_key.split("-")[1], r.race_key)
        return set(firsts.values())

    def test_built_sheet_lines(self):
        for i, race in enumerate(RACES):
            texts = [f["text"] for f in local_sheet(race.race_key)[0]["facts"]]
            self.check_lines(race.race_key, texts, singles=i == 0)

    def test_old_layoff_wording_is_caught(self):
        r = local("1-20261101-01")[0]["runners"][0]
        self.assertTrue(self.bad_claims("1-20261101-01", [f"{r['horse']} last ran 30 days ago."]))


if __name__ == "__main__":
    unittest.main(verbosity=1)
