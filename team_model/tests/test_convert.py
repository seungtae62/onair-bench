"""team_model/convert.py: accepted input converts to the scorer's files; malformed or non-causal input is refused.
Run: uv run python -I -B team_model/tests/test_convert.py"""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import convert as C  # noqa: E402

RACE = "1-20261107-04"
GOOD = [
    {"race_key": RACE, "step": 0, "t_content": 10.0, "t_emit": 10.8, "text": "Number 1 leads.", "order_abstain": False},
    {"race_key": RACE, "step": 0, "t_content": 10.0, "t_emit": 10.8, "text": "Number 2 is second.",
     "order_abstain": False},
    {"race_key": RACE, "step": 1, "t_content": 12.5, "t_emit": 13.1, "text": "", "order_abstain": True},
    {"race_key": RACE, "step": 2, "t_content": 15.0, "t_emit": 15.9, "text": "Nine runners go to post.",
     "kind": "fallback", "order_abstain": True, "meta": {"route": "fact"}, "confidence": 0.2},
]


def write(d, rows, name="in.jsonl"):
    p = Path(d) / name
    p.write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows))
    return str(p)


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = C.main(argv)
    return rc, out.getvalue() + err.getvalue()


class TestConvert(unittest.TestCase):
    def test_good_input_converts(self):
        with tempfile.TemporaryDirectory() as d:
            src, out = write(d, GOOD), Path(d) / "out"
            rc, log = run(["convert", src, "--out", str(out), "--name", "demo", "--model", "m1", "--gated"])
            self.assertEqual(rc, 0, log)
            lines = [json.loads(x) for x in (out / f"{RACE}.team-demo.masked.jsonl").read_text().splitlines()]
            steps = [json.loads(x) for x in (out / "calls" / f"{RACE}.team-demo.masked.jsonl").read_text().splitlines()]
            self.assertEqual([x["t_video"] for x in lines], [10.8, 10.801, 15.9])  # tie moved by 1 ms
            self.assertEqual({x["source"] for x in lines}, {"team:demo:m1:masked"})
            self.assertEqual([x["chunk"] for x in lines], [0, 0, 2])
            self.assertEqual([(x["t_chunk_start"], x["t_chunk_end"]) for x in lines], [(10.0, 10.0)] * 2 + [(12.5, 15.0)])
            self.assertEqual(lines[2]["kind"], "fallback")
            self.assertEqual(lines[2]["confidence"], 0.2)
            self.assertEqual([s["silent"] for s in steps], [False, True, False])
            self.assertEqual([s["meta"]["order_abstain"] for s in steps], [False, True, True])
            self.assertEqual(steps[2]["meta"]["route"], "fact")
            self.assertEqual({s["system"] for s in steps}, {"demo"})
            man = json.loads((out / "manifest.json").read_text())
            self.assertEqual(man["counts"], {"races": 1, "steps": 3, "silent_steps": 1, "lines": 3, "tie_shifts": 1})
            self.assertEqual(set(man["outputs_sha256"]), {f"{RACE}.team-demo.masked.jsonl",
                                                          f"calls/{RACE}.team-demo.masked.jsonl"})

    def test_prompt_driven_source_has_no_gate_meta(self):
        rows = [{k: v for k, v in r.items() if k != "order_abstain"} for r in GOOD]
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out"
            rc, log = run(["convert", write(d, rows), "--out", str(out), "--name", "demo", "--model", "m1"])
            self.assertEqual(rc, 0, log)
            steps = [json.loads(x) for x in (out / "calls" / f"{RACE}.team-demo.masked.jsonl").read_text().splitlines()]
            self.assertFalse(any("order_abstain" in s["meta"] for s in steps))

    def refused(self, rows, needle, gated=True):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out"
            argv = ["convert", write(d, rows), "--out", str(out), "--name", "demo", "--model", "m1"]
            rc, log = run(argv + (["--gated"] if gated else []))
            self.assertEqual(rc, 1, log)
            self.assertIn(needle, log)
            self.assertFalse(out.exists())

    def test_non_causal_row_is_refused(self):
        self.refused([{**GOOD[0], "t_content": 11.0, "t_emit": 10.5}], "non-causal")

    def test_malformed_rows_are_refused(self):
        self.refused(["{not json"], "not JSON")
        self.refused([["a list"]], "not a JSON object")
        self.refused([{**GOOD[0], "t_emit": "10.8"}], "t_emit must be a finite number")
        self.refused([{k: v for k, v in GOOD[0].items() if k != "text"}], "text must be a string")
        self.refused([{**GOOD[0], "kind": "wait"}], "kind must be one of")
        self.refused([{**GOOD[0], "extra": 1}], "unknown field")
        self.refused([{**GOOD[0], "confidence": 1.5}], "confidence must be a number in [0, 1]")
        self.refused([{**GOOD[0], "race_key": "1-20991231-01"}], "is not a race of the release")
        self.refused([{**GOOD[0], "race_key": "1-20261108-03"}], "excluded from scoring")
        self.refused([{**GOOD[0], "t_content": 5000.0, "t_emit": 5001.0}], "after the end of the race video")
        self.refused([{**GOOD[0], "t_content_start": -1.0}], "t_content_start -1.0 must be >= 0")

    def test_gate_declaration_is_checked(self):
        self.refused([{k: v for k, v in GOOD[0].items() if k != "order_abstain"}], "needs order_abstain")
        self.refused([GOOD[0]], "not declared gated", gated=False)
        self.refused([{**GOOD[0], "meta": {"order_abstain": True}}], "top level of the row")
        self.refused([{**GOOD[0], "meta": {"verifier": {"outcome": "pass"}}}], "reserved")

    def test_step_consistency_and_order(self):
        self.refused([GOOD[0], {**GOOD[1], "t_content": 10.5}], "differs from the step's first row")
        self.refused([GOOD[0], {**GOOD[1], "order_abstain": True}], "differs from the step's first row")
        self.refused([GOOD[0], GOOD[2], {**GOOD[1], "t_emit": 13.2}], "not contiguous")
        self.refused([GOOD[2], {**GOOD[0], "step": 3}], "goes back from the previous step")
        self.refused([GOOD[3], {**GOOD[0], "step": 4}], "speaking order")
        self.refused([GOOD[0], {**GOOD[2], "step": 0, "order_abstain": False, "t_content": 10.0}], "mixes spoken")
        self.refused([GOOD[0], {**GOOD[3], "step": None}], "step must be an integer")
        self.refused([GOOD[0], {**GOOD[3], "step": 5}], "step numbers skip [1, 2, 3, 4]")

    def test_bad_names_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("Demo", "verifier_gated", "a:b"):
                with self.assertRaises(SystemExit):
                    run(["convert", write(d, GOOD), "--out", str(Path(d) / "o"), "--name", name, "--model", "m"])
            with self.assertRaises(SystemExit):
                run(["convert", write(d, GOOD), "--out", str(Path(d) / "o"), "--name", "ok", "--model", "a:b"])

    def test_state_passes_through(self):
        rows = [{**GOOD[0], "state": [1, None, 2]}, {**GOOD[1], "state": [1, None, 2]}, GOOD[2],
                {**GOOD[3], "state": []}]
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out"
            rc, log = run(["convert", write(d, rows), "--out", str(out), "--name", "demo", "--model", "m1", "--gated"])
            self.assertEqual(rc, 0, log)
            lines = [json.loads(x) for x in (out / f"{RACE}.team-demo.masked.jsonl").read_text().splitlines()]
            self.assertEqual([x.get("state", "absent") for x in lines], [[1, None, 2], [1, None, 2], []])
            sys.path.insert(0, str(HERE.parents[1] / "src/scoring"))
            import metrics_v1 as M  # the scorer's reader (group 3a): each line's state is available at its t_video
            states, how, _ = M.load_states("team:demo:m1:masked", RACE, lines, None)
            self.assertEqual([(s["order"], s["_avail"]) for s in states], [([1, None, 2], 10.8), ([1, None, 2], 10.801),
                                                                            ([], 15.9)])
            self.assertIn("lines.state", how)
        with tempfile.TemporaryDirectory() as d:  # without state the line rows stay as before
            out = Path(d) / "out"
            rc, log = run(["convert", write(d, GOOD), "--out", str(out), "--name", "demo", "--model", "m1", "--gated"])
            self.assertEqual(rc, 0, log)
            self.assertNotIn("state", (out / f"{RACE}.team-demo.masked.jsonl").read_text())

    def test_bad_state_is_refused(self):
        for st in ("1 2", {"order": [1]}, [1.5], [True], [0], [-3], ["4"], None):
            self.refused([{**GOOD[0], "state": st}], "state must be a list of saddle numbers")
        self.refused([GOOD[0], {**GOOD[2], "state": [1]}], "state on a silent row")

    def test_validate_writes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            src = write(d, GOOD)
            rc, log = run(["validate", src, "--gated"])
            self.assertEqual(rc, 0, log)
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), ["in.jsonl"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
