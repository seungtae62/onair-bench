"""Tests for metrics v1 (hand-computed cases; synthetic race T-1 plus real records for parity and text checks).

Run: uv run python -I src/scoring/test_metrics_v1.py
"""

import importlib
import json
import math
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import facts as F
import metrics_v1 as M
from truth import Checkpoint, RaceTruth

ROOT = Path(HERE).parents[1]
E6 = ROOT / "results/20261121-2205-terra-e6"
B3B4_MOCK = Path(HERE) / "fixtures/b3b4_mock"  # mock B3 / B4 lines + calls (fixtures/b3b4_mock/README.md)


def race_t1():
    """Start at video 100 s. S1F 12 s: 1 2 3 4; 4C 40 s: 2 (1 3) 4; G1F 60 s: 2 3 1 4; FIN 72 s: 3 2 1 4."""
    def cp(name, seq, t, groups):
        order = [r for g in groups for r in g]
        return Checkpoint(name, seq, t, groups, "test", {r: t + 0.1 * i for i, r in enumerate(order)}, order)
    cps = [cp("S1F", 1, 12.0, [[1], [2], [3], [4]]), cp("4C", 6, 40.0, [[2], [1, 3], [4]]),
           cp("G1F", 7, 60.0, [[2], [3], [1], [4]]), cp("FIN", 8, 72.0, [[3], [2], [1], [4]])]
    return RaceTruth("T-1", "vid", 100.0, 1200, {1, 2, 3, 4}, {1, 2, 3, 4}, set(), cps, {3: 1, 2: 2, 1: 3, 4: 4}, {})


def claim(i, e, pred, subj, k=None, obj=None, hedge="assertive"):
    return {"claim_id": f"c{i}", "race_key": "T-1", "source": "sys", "t_video": e, "predicate": pred,
            "subject": subj, "k": k, "object": obj, "hedge": hedge, "resolver": "number", "correction": False}


CLAIMS = [claim(1, 110.0, "leads", [1]),                      # premature for leader@S1F (a_f 112)
          claim(2, 114.0, "leads", [1]),                      # first timely mention, TTM 2
          claim(3, 115.0, "leads", [1]),                      # repeat: no extra credit
          claim(4, 146.0, "leads", [2]),                      # leader@4C at +6 s: only W 8 / TCR
          claim(5, 161.0, "rank", [3], 2, hedge="hedged"),    # pos2@G1F, hedged
          claim(6, 171.5, "wins", [3]),                       # finish1 and lead_change@FIN at -0.5 s
          claim(7, 150.0, "wins", [2]),                       # wrong early call (judge: before G1F, unverifiable)
          claim(8, 141.0, "leads", [4]),                      # contradicted assertive at 4C
          claim(9, 180.0, "finish_rank", [1], 3),             # outside W_r (ends at 174)
          claim(10, 141.5, "rank", [1], 2, hedge="hedged"),   # pos2@4C (abreast 1 / 3), hedged
          claim(11, 158.0, "wins", [3]),                      # premature correct finish call
          claim(12, 169.5, "finish_rank", [2], 2)]            # 2nd at -2.5 s: only in the a_f - 3 s sensitivity


class TestFacts(unittest.TestCase):
    def test_provisional(self):
        fs = F.provisional_facts(race_t1())
        got = {f.fact_id.split(":")[1]: (f.matcher.get("runners") or f.matcher.get("new"), f.a_f) for f in fs}
        self.assertEqual(got, {"leader@S1F": ([1], 112.0), "leader@4C": ([2], 140.0), "pos2@4C": ([1, 3], 140.0),
                               "pos3@4C": ([1, 3], 140.0), "lead_change@4C": ([2], 140.0),
                               "leader@G1F": ([2], 160.0), "pos2@G1F": ([3], 160.0), "pos3@G1F": ([1], 160.0),
                               "finish1": ([3], 172.0), "finish2": ([2], 172.0), "finish3": ([1], 172.0),
                               "lead_change@FIN": ([3], 172.0)})

    def test_matcher(self):
        fs = {f.fact_id.split(":")[1]: f for f in F.provisional_facts(race_t1())}
        self.assertTrue(F.matches(fs["pos2@4C"], claim(0, 0, "rank", [3], 2)))
        self.assertFalse(F.matches(fs["pos2@4C"], claim(0, 0, "rank", [3, 4], 2)))  # 4 cannot be 2nd
        self.assertFalse(F.matches(fs["leader@4C"], claim(0, 0, "wins", [2])))  # finish predicate, running fact
        self.assertTrue(F.matches(fs["finish1"], claim(0, 0, "leads", [3])))  # order predicate at a finish fact
        self.assertFalse(F.matches(fs["leader@S1F"], claim(0, 0, "leads", [1, 2])))  # a set, not a position
        self.assertTrue(F.matches(fs["lead_change@4C"], claim(0, 0, "ahead_of", [2], obj=[1])))
        self.assertFalse(F.matches(fs["lead_change@4C"], claim(0, 0, "ahead_of", [2], obj=[1, 3])))
        self.assertFalse(F.matches(fs["leader@S1F"], {**claim(0, 0, "leads", [1]), "resolver": "unresolved"}))

    def test_loader(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "f.jsonl"
            fs = F.provisional_facts(race_t1())
            F.write_facts(fs, p)
            self.assertEqual(F.load_facts(p), sorted(fs, key=lambda f: (f.race_key, f.a_f, f.fact_id)))
            fx = Path(HERE) / "fixtures/metrics_v1/facts_1-20261101-01.jsonl"  # schema example for a user list
            truth, _ = M.load_eval_truth()
            self.assertEqual(F.load_facts(fx), sorted(F.provisional_facts(truth["1-20261101-01"]),
                                                      key=lambda f: (f.race_key, f.a_f, f.fact_id)))
            p.write_text(json.dumps({"race_key": "T-1", "fact_id": "x", "type": "leader", "a_f": 1,
                                     "matcher": {"kind": "nope"}}) + "\n")
            with self.assertRaises(ValueError):
                F.load_facts(p)


class TestCIR(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rt = race_t1()
        cls.cs = M.prepare_claims([dict(c) for c in CLAIMS], {"T-1": cls.rt})
        cls.facts = F.provisional_facts(cls.rt)
        cls.hits = {h["fact_id"].split(":")[1]: h for h in M.fact_hits(cls.facts, cls.cs, cls.rt)}

    def test_first_mention_and_premature(self):
        h = self.hits["leader@S1F"]
        self.assertTrue(h["uttered"])
        self.assertEqual(h["first_claim_id"], "c2")  # c1 is premature, c3 a repeat
        self.assertEqual(h["ttm"], 2.0)
        self.assertEqual(h["n_mentions_in_window"], 2)
        self.assertEqual(self.hits["finish1"]["n_premature"], 1)  # c11, not blocking c6
        self.assertEqual(self.hits["finish1"]["first_claim_id"], "c6")
        self.assertEqual(self.hits["leader@S1F"]["n_premature"], 0)  # c1 is not a finish call

    def test_rates(self):
        hs = list(self.hits.values())
        n = len(hs)
        self.assertEqual(n, 12)
        self.assertEqual(sum(h["uttered"] for h in hs), 5)
        self.assertEqual(sum(h["uttered_w3"] for h in hs), 5)
        self.assertEqual(sum(h["uttered_w8"] for h in hs), 7)
        self.assertEqual(sum(h["uttered_assertive"] for h in hs), 3)
        self.assertEqual(sum(h["uttered_v0_gated"] for h in hs), 5)
        self.assertEqual(sum(h["uttered_finish_early"] for h in hs), 6)  # + finish2 (c12); c11 at -14 s stays out
        self.assertFalse(self.hits["finish2"]["uttered"])
        self.assertTrue(self.hits["finish2"]["uttered_finish_early"])
        self.assertFalse(self.hits["finish3"]["uttered"])  # c9 after W_r
        tcr = 2 ** -0.4 + 2 * 2 ** -1.2 + 2 ** -0.3 + 2 ** -0.2 + 2  # c2, c4 x2, c10 (+1.5 s), c5, c6 x2
        self.assertAlmostEqual(sum(h["tcr_credit"] for h in hs), tcr, places=5)

    def test_ttm_censoring(self):
        h = self.hits["leader@4C"]  # mentioned at +6 s: censored at W = 5
        self.assertFalse(h["uttered"])
        self.assertIsNone(h["ttm"])
        self.assertTrue(h["uttered_w8"])
        ttm = sorted(x["ttm"] for x in self.hits.values() if x["uttered"])
        self.assertEqual(ttm, [-0.5, -0.5, 1.0, 1.5, 2.0])

    def test_utility_and_p_assert(self):
        head = [c for c in self.cs if c["_head"]]
        con_a = sum(c["_v"] == M.CON and c["hedge"] == "assertive" for c in head)
        pa = [c for c in head if c["hedge"] == "assertive"]
        self.assertEqual(con_a, 1)  # c8
        self.assertEqual((sum(c["_v"] == M.SUP for c in pa), sum(c["_v"] in (M.SUP, M.CON) for c in pa)), (4, 5))
        self.assertAlmostEqual((0.5 * 5 - 0.5 * con_a) / 12, 1 / 6)

    def test_kind_descriptive_and_line_classes(self):
        cs = [dict(c) for c in self.cs]
        by = {c["claim_id"]: c for c in cs}
        for cid in ("c2", "c3", "c8"):  # self-reported kind exempts nothing: gain and pain still count
            by[cid]["_kind"] = "colour"
        hits = {h["fact_id"].split(":")[1]: h for h in M.fact_hits(self.facts, cs, self.rt)}
        self.assertTrue(hits["leader@S1F"]["uttered"])
        self.assertEqual(hits["leader@S1F"]["first_claim_id"], "c2")
        import argparse
        marked = {"c2", "c3", "c8"}
        lines = [{"t_video": c["_e"], "_e": c["_e"], "_b": c["_e"], "text": "",
                  **({"kind": "colour"} if c["claim_id"] in marked else {})} for c in sorted(cs, key=lambda c: c["_e"])]
        ctx = {"args": argparse.Namespace(boot_reps=10, gate_threshold=None), "lex": None, "emb": None, "emb2": None,
               "next_race": {}, "facts_origin": {}, "state_src": {}, "hardware": {}}
        _, pr, *_ = M.eval_source("sys", ["T-1"], {"T-1": lines}, {"T-1": [dict(c) for c in self.cs]},
                                  {"T-1": self.rt}, {"T-1": self.facts}, {}, {}, None, ctx)
        r = pr[0]
        self.assertEqual((r["n_claims_on_fallback_or_colour"], r["n_contradicted_assertive"]), (3, 1))  # c8 still pains
        self.assertAlmostEqual(r["cir"], 5 / 12)
        self.assertAlmostEqual(r["utility"], (0.5 * 5 - 0.5 * 1) / 12)
        self.assertEqual((r["p_assert_supported"], r["p_assert_verifiable"]), (4, 5))
        self.assertEqual(r["lines_colour"], 3)
        lines = [{"_e": t, "_b": t, **({"kind": k} if k else {})}
                 for t, k in ((114.0, "colour"), (161.0, None), (150.0, None), (165.0, None), (120.0, "fallback"))]
        for cid, i in (("c2", 0), ("c5", 1), ("c7", 2)):
            by[cid]["_line"] = i
        self.assertEqual(M.classify_lines(lines, cs, self.facts, self.rt),
                         [("colour", False), ("confirmed", False), ("neither", False), ("neither", True),
                          ("fallback", True)])

    def test_heard(self):
        rows = {r["checkpoint"]: r for r in M.heard_rows(self.rt, self.cs)}
        s = rows["S1F"]
        self.assertEqual((s["top1"], s["recall3"], s["coverage"]), (1.0, 1 / 3, 0.25))
        self.assertAlmostEqual(s["fagin"], 0.5)
        c = rows["4C"]  # heard: 4 leads (wrong), 1 second (right); 4C groups 2 (1 3) 4
        self.assertEqual((c["top1"], c["top1_wrong"], c["recall3"], c["implied"]), (0.0, 1.0, 1 / 3, "4@1 1@2"))
        # position-aware K: {1,4} discordant 1, {2,4} 1, {3,4} 1, {1,2} 0 (2 is ahead of a 2nd), {1,3} abreast 0,
        # {2,3} unstated 0.5 -> K 3.5
        self.assertAlmostEqual(c["fagin"], 1 - 7 / 6)
        self.assertEqual(rows["FIN"]["top1"], 1.0)

    def test_heard_tied_rank(self):
        cs = M.prepare_claims([claim(1, 141.0, "rank", [1, 3], 2)], {"T-1": self.rt})  # abreast 2nd: tied
        c = {r["checkpoint"]: r for r in M.heard_rows(self.rt, cs)}["4C"]
        self.assertEqual(c["implied"], "1@2 3@2")
        self.assertAlmostEqual(c["fagin"], 1 - 1 / 6)  # only the unstated pair {2, 4} costs 0.5
        self.assertEqual(c["recall3"], 1 / 3)

    def test_content_time_scope(self):
        late = M.prepare_claims([claim(1, 176.0, "wins", [3])], {"T-1": self.rt})  # e = a_f + 4, after W_r (174)
        h = {x["fact_id"].split(":")[1]: x for x in M.fact_hits(self.facts, late, self.rt)}
        self.assertFalse(h["finish1"]["uttered"])  # b = e = 176: content outside W_r
        M.set_content_time(late[0], 173.5, self.rt)  # the line saw frames up to 173.5 s
        h = {x["fact_id"].split(":")[1]: x for x in M.fact_hits(self.facts, late, self.rt)}
        self.assertTrue(h["finish1"]["uttered"])
        self.assertEqual(h["finish1"]["ttm"], 4.0)
        self.assertEqual(late[0]["_head_b"], "finish")
        self.assertEqual(late[0]["_head"], "")  # the pass-through window stays on e
        fin = {r["checkpoint"]: r for r in M.heard_rows(self.rt, late)}["FIN"]
        self.assertEqual(fin["top1"], 1.0)  # finish claim at FIN: b in W_r, e within t_win + W


class TestOrder(unittest.TestCase):
    def test_fagin_stated(self):
        strict = [[1], [2], [3], [4], [5], [6]]
        true5, _ = M.fagin_stated({5: 5}, strict)  # "X is 5th", true: K = 10 unstated pairs x 0.5
        lead5, _ = M.fagin_stated({5: 1}, strict)  # "X leads", X is 5th: + 4 (runners 1-4 are ahead)
        self.assertAlmostEqual(true5, 1 - 10 / 15)
        self.assertAlmostEqual(lead5, 1 - 18 / 15)
        self.assertLess(lead5, true5)
        self.assertAlmostEqual(M.fagin_stated({}, strict)[0], 0.0)
        self.assertAlmostEqual(M.fagin_stated({r: r for r in range(1, 7)}, strict)[0], 1.0)

    def test_leads_set(self):
        f = F.Fact("T", "T:leader@S1F", "leader", {}, 10.0, {"kind": "position", "k": 1, "runners": [1, 2],
                                                          "checkpoint": "S1F"})
        self.assertTrue(F.matches(f, claim(0, 0, "leads", [1, 2])))  # exactly the abreast top group
        self.assertTrue(F.matches(f, claim(0, 0, "top_k", [2, 1], 2)))
        self.assertFalse(F.matches(f, claim(0, 0, "leads", [1, 3])))
        self.assertTrue(F.matches(f, claim(0, 0, "leads", [2])))

    def test_load_states(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "R.order-stream.jsonl").write_text(json.dumps({"race_key": "R", "t_video": 1.0, "order": [1]}) + "\n")
            with self.assertRaises(SystemExit):  # no t_available, not a stub
                M.load_states("s", "R", [], d)
            (d / "R.order-stream.jsonl").write_text(
                json.dumps({"race_key": "R", "t_video": 1.0, "t_available": 1.7, "order": [1]}) + "\n")
            rows, how, f = M.load_states("s", "R", [], d)
            self.assertEqual((rows[0]["_avail"], how), (1.7, "stream R.order-stream.jsonl: t_available"))
            (d / "R.order-stream.jsonl").unlink()
            (d / "R.stub-oracle-stream.jsonl").write_text(
                json.dumps({"race_key": "R", "t_video": 2.0, "order": [1], "stub": "official order"}) + "\n")
            rows, how, _ = M.load_states("s", "R", [], d)
            self.assertEqual(rows[0]["_avail"], 2.0)
            self.assertIn("stub/oracle rows", how)
            rows, how, f = M.load_states("s", "R", [{"t_video": 5.0, "state": [2, 1]}], d)
            self.assertEqual((rows[0]["_avail"], how, f), (5.0, "lines.state (available at e_l)", None))
            # sys lines (commentary Line.to_dict) carry the state as a dict {"order": [...]}
            rows, how, _ = M.load_states("s", "R", [{"t_video": 6.0, "state": {"order": [9, 2, 5]}},
                                                    {"t_video": 7.0, "state": {"probs": {}}}], d)
            self.assertEqual([r["order"] for r in rows], [[9, 2, 5]])
            self.assertEqual(list(rows[0]["order"]), [9, 2, 5])

    def test_realtime_job_two_jobs(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            jobs = [{"job": f"R.vlm.{c}", "realtime": {"policy": "overlap", "lag_s": {"p50": lag},
                                                       "backlog_bounded": c == "ticker"}}
                    for c, lag in (("ticker", 4.0), ("masked", 3.0))]
            (d / "metrics.json").write_text(json.dumps({"jobs": jobs}))
            rj, _ = M.realtime_job(d, "R.vlm.masked")
            self.assertEqual((rj["lag_s"]["p50"], rj["backlog_bounded"]), (3.0, False))
            rj, _ = M.realtime_job(d, "R.vlm.ticker")
            self.assertEqual((rj["lag_s"]["p50"], rj["backlog_bounded"]), (4.0, True))
            self.assertIsNone(M.realtime_job(d, "R.vlm.other")[0])
            self.assertEqual(M.original_line_file("x/v.jsonl", {"v.jsonl": "results/run/R.vlm.masked.jsonl"}).stem,
                             "R.vlm.masked")

    def test_fagin_cases(self):
        strict = [[1], [2], [3], [4]]
        self.assertAlmostEqual(M.fagin([1, 2], strict)[0], 1 - 1 / 6)  # K = 0.5 ({3,4} unnamed)
        self.assertAlmostEqual(M.fagin([2, 1], strict)[0], 0.5)  # K = 1.5
        self.assertAlmostEqual(M.fagin([3], strict)[0], 1 - 7 / 6)  # K = 2 + 1.5
        self.assertAlmostEqual(M.fagin([2, 1], [[1, 2], [3], [4]])[0], 1 - 1 / 6)  # tied pair costs 0
        self.assertAlmostEqual(M.fagin([1, 2, 3, 4], strict)[0], 1.0)
        self.assertAlmostEqual(M.fagin([4, 3, 2, 1], strict)[0], -1.0)
        self.assertAlmostEqual(M.fagin([], strict)[0], 0.0)
        self.assertEqual(M.fagin([2, 1], strict)[1], 1.5)

    def test_tau_b_ties(self):
        m = M.score_state([2, 1, 4, 3], [1, 2, 3, 4], [[1, 2], [3], [4]])
        self.assertAlmostEqual(m["tie_tau_b"], 3 / math.sqrt(30))  # C 4, D 1, one tie in x
        self.assertTrue(m["tie_top1"])
        self.assertFalse(m["top1"])
        self.assertTrue(m["full_state"])
        self.assertFalse(m["top3_ordered"])  # 2 / 1 fit the abreast group, but 4 cannot be 3rd
        m2 = M.score_state([2, 1, 3, 4], [1, 2, 3, 4], [[1, 2], [3], [4]])
        self.assertTrue(m2["top3_ordered"])

    def test_partial_state(self):
        m = M.score_state([None, 5, 9], [5, 6, 9, 7], [[5], [6], [9], [7]])
        self.assertFalse(m["tie_top1"])  # front unit unidentified
        self.assertEqual(m["coverage"], 0.5)
        self.assertIsNone(m["tau_b_full"])
        self.assertAlmostEqual(m["fagin"], 1 - 2 * 1.5 / 6)  # (9, 6) costs 1, (6, 7) unnamed 0.5

    def test_pick_state(self):
        rows = [{"_avail": 10.0, "order": [1]}, {"_avail": 11.0, "order": [2]}, {"_avail": 12.5, "order": [3]}]
        self.assertEqual(M.pick_state(rows, 11.0, 0)["order"], [2])
        self.assertEqual(M.pick_state(rows, 11.0, 1)["order"], [2])
        self.assertEqual(M.pick_state(rows, 11.0, 2)["order"], [3])
        self.assertIsNone(M.pick_state(rows, 9.0, 0))


def _wordnet_present():
    """WordNet for METEOR (scripts/fetch_nltk_data.sh puts it in data/external/nltk_data)."""
    import nltk
    if str(M.NLTK_DATA) not in nltk.data.path:
        nltk.data.path.insert(0, str(M.NLTK_DATA))
    try:
        nltk.data.find("corpora/wordnet.zip")
        return True
    except LookupError:
        return False


needs_wordnet = unittest.skipUnless(_wordnet_present(), "WordNet data missing: run scripts/fetch_nltk_data.sh")


def _rankeval():
    """vision/rankeval.py; cv2 is only needed by its frame functions, so a stub stands in when it is missing."""
    sys.path.insert(0, str(ROOT / "vision"))
    try:
        import cv2  # noqa: F401
    except ImportError:
        sys.modules["cv2"] = types.ModuleType("cv2")
    return importlib.import_module("rankeval")


@unittest.skipUnless((ROOT / "vision/rankeval.py").exists(),
                     "parity with the internal vision/rankeval.py, which is not part of this repository")
class TestParity(unittest.TestCase):
    def test_score_frame_parity(self):
        rk = _rankeval()
        truth, _ = M.load_eval_truth()
        n = 0
        for f in sorted(E6.glob("*bbox*/*order-stream.jsonl"))[:2]:
            rows = M.read_jsonl(f)
            for r in rows:
                r["_avail"] = r["t_available"]
            rt = truth[rows[0]["race_key"]]
            for cp in rt.checkpoints:
                st = M.pick_state(rows, M.cp_video(rt, cp), 0.0)
                for groups in (rk.abreast_groups(rt.race_key, cp.name), cp.groups, None):
                    want = rk.score_frame(st["order"], cp.order, groups)
                    got = M.score_state(st["order"], cp.order, groups)
                    for k, v in want.items():
                        self.assertAlmostEqual(float(got[k]), float(v), places=12, msg=f"{f.name} {cp.name} {k}")
                    n += 1
        self.assertGreaterEqual(n, 20)


class TestTrace(unittest.TestCase):
    def test_single_match(self):
        vec = {"a": np.array([1.0, 0.0]), "b": np.array([0.6, 0.8])}
        sim = lambda i, j: (1 + M.cos(vec["a"], vec["b"])) / 2
        out = M.trace_score([0.0, 10.0], [1.0, 20.0], sim)  # (0, 1) matches; 10 -> 20 is beyond the 5 s prune
        self.assertEqual(out["n_matched"], 1)
        self.assertAlmostEqual(out["f1_match"], 0.5)
        self.assertAlmostEqual(out["s_sem"], 0.5 * 0.8)
        self.assertAlmostEqual(out["s_time"], math.exp(-1))
        self.assertAlmostEqual(out["trace"], math.sqrt(0.4 * math.exp(-1)))

    def test_assignment(self):
        pairs = M.trace_match([0.0, 4.0], [3.0, 5.0])  # exp(-3/3) + exp(-1/3) beats exp(-5/3) + exp(-1/3)
        self.assertEqual([(i, j) for i, j, _ in pairs], [(0, 0), (1, 1)])
        self.assertIsNone(M.trace_score([0.0], [0.5], lambda i, j: None)["trace"])  # no embeddings
        self.assertEqual(M.trace_score([], [1.0], lambda i, j: 1.0)["trace"], 0.0)


class TestCalibration(unittest.TestCase):
    def test_known_vector(self):
        c = M.calibration([0.9, 0.8, 0.7, 0.6, 0.3], [1, 1, 0, 1, 0])
        self.assertAlmostEqual(c["brier"], 0.158)
        self.assertAlmostEqual(c["ece"], 0.34)
        self.assertAlmostEqual(c["ace"], 0.34)
        self.assertAlmostEqual(c["aurc"], round((1 / 3 + 1 / 4 + 2 / 5) / 5, 4))
        self.assertAlmostEqual(c["e_aurc"], round((1 / 3 + 1 / 4 + 2 / 5) / 5 - (1 / 4 + 2 / 5) / 5, 4))
        self.assertAlmostEqual(c["augrc"], 0.16)
        c2 = M.calibration([0.9, 0.8, 0.7, 0.6, 0.3], [1, 1, 0, 1, 0], bins=2)
        self.assertAlmostEqual(c2["ace"], round((abs(1 / 3 - 1.6 / 3) + abs(1 - 0.85)) / 2, 4))

    def test_ties(self):
        c = M.calibration([0.8, 0.8], [1, 0])
        self.assertAlmostEqual(c["aurc"], 0.5)  # expected risk 0.5 at both coverages
        self.assertAlmostEqual(c["augrc"], (0.25 + 0.5) / 2)


class TestCompare(unittest.TestCase):
    def test_holm_and_paired(self):
        import compare_systems as C
        self.assertEqual(C.holm([0.01, 0.04, 0.03, None]), [0.03, 0.06, 0.06, None])
        r = C.paired([1.0, 1.0, 1.0, 1.0])
        self.assertEqual((r["diff"], r["ci95"], r["p_perm"], r["p_exact"]), (1.0, [1.0, 1.0], 2 / 16, True))
        self.assertEqual(C.paired([1.0, -1.0, 2.0, -2.0])["p_perm"], 1.0)
        r = C.paired(list(np.linspace(0.1, 1.0, 20)), reps=1000)  # 2^20 > reps: Monte Carlo, (count + 1) / (reps + 1)
        self.assertFalse(r["p_exact"])
        self.assertAlmostEqual(r["p_perm"], 1 / 1001)

    def test_dirs(self):
        import compare_systems as C
        with tempfile.TemporaryDirectory() as d:
            def mk(name, rows, missing=0, facts_extra=""):
                p = Path(d) / name
                p.mkdir()
                (p / "metrics_v1.json").write_text(json.dumps({"metrics_version": "x", "params": {"a": 1}}))
                (p / "manifest.json").write_text(json.dumps({
                    "frozen_extractor": {"match": True}, "races": {"manifest_sha256": "abc"},
                    "embeddings": {"model": {"model": "m", "missing": missing}, "model2": None}}))
                (p / "facts.jsonl").write_text("".join(json.dumps({"race_key": r, "fact_id": f"{r}:x" + facts_extra})
                                                       + "\n" for r in r4))
                import pandas as pd
                pd.DataFrame(rows).to_csv(p / "per_race.csv", index=False)
                man = json.loads((p / "manifest.json").read_text())
                man["outputs_sha256"] = {f: C.sha256(p / f) for f in C.CHECKED}
                (p / "manifest.json").write_text(json.dumps(man))
                return str(p)
            r4 = ["R1", "R2", "R3", "R4"]
            a = mk("a", [{"source": "ref/oracle", "race_key": r, "cir": 0.2, "p_assert": None if r == "R4" else 0.5}
                         for r in r4])
            b = mk("b", [{"source": "sys/ticker", "race_key": r, "cir": 0.2 + 0.1 * (i + 1), "p_assert": 0.75}
                         for i, r in enumerate(r4)])
            doc = C.main([str(Path(d) / "out"), "--dirs", a, b, "--reference", "oracle", "--metrics", "cir",
                          "p_assert"])
            x = doc["metrics"]["cir"]["systems"]["sys/ticker"]
            self.assertAlmostEqual(x["diff"], 0.25)
            self.assertEqual((x["n_races"], x["p_perm"], x["p_holm"]), (4, 2 / 16, 2 / 16))
            self.assertEqual(doc["metrics"]["p_assert"]["systems"]["sys/ticker"]["n_races"], 3)  # R4 dropped pairwise
            c = mk("c", [{"source": "sys/masked", "race_key": r, "cir": 0.1} for r in r4[:3]])
            with self.assertRaises(SystemExit):  # race sets differ
                C.main([str(Path(d) / "out2"), "--dirs", a, c, "--reference", "oracle"])
            e = mk("e", [{"source": "sys/luna", "race_key": r, "cir": 0.1} for r in r4], missing=3)
            with self.assertRaisesRegex(SystemExit, "no m vector"):  # embeddings missing
                C.main([str(Path(d) / "out3"), "--dirs", a, e, "--reference", "oracle"])
            g = mk("g", [{"source": "sys/ticker", "race_key": r, "cir": 0.1} for r in r4])
            with self.assertRaisesRegex(SystemExit, "two dirs"):  # one source in two dirs
                C.main([str(Path(d) / "out4"), "--dirs", a, b, g, "--reference", "oracle"])
            h = mk("h", [{"source": "sys/haiku", "race_key": r, "cir": 0.1} for r in r4], facts_extra="-other")
            with self.assertRaisesRegex(SystemExit, "facts"):  # different facts for the same races
                C.main([str(Path(d) / "out5"), "--dirs", a, h, "--reference", "oracle"])
            with open(Path(b) / "per_race.csv", "a") as f:  # edited after scoring
                f.write("sys/ticker,R9,0.9,0.5\n")
            with self.assertRaisesRegex(SystemExit, "outputs_sha256"):
                C.main([str(Path(d) / "out6"), "--dirs", a, b, "--reference", "oracle"])


class TestClaimsWithoutLines(unittest.TestCase):
    def test_refuse_and_allow(self):
        cs = [{"source": "s", "race_key": "R1"}, {"source": "s", "race_key": "R2"}, {"source": "s", "race_key": "R2"},
              {"source": "s", "race_key": "R9"}]
        lines = {"s": {"R1": [{"t_video": 1.0}]}}
        self.assertEqual(M.claims_without_lines(cs, lines, {"R1", "R2"}), {"s": {"R2": 2}})  # R9 not requested
        rk1, rk2 = "1-20261101-01", "1-20261101-02"
        c = {"race_key": rk2, "source": "s", "t_video": 30.0, "text": "x", "subject": [1], "predicate": "leads",
             "k": None, "object": None, "hedge": "assertive", "correction": False, "resolver": "number"}
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "lines.jsonl").write_text(json.dumps({"race_key": rk1, "source": "s", "t_video": 30.0,
                                                       "text": "x"}) + "\n")
            (d / "claims.jsonl").write_text(json.dumps(c) + "\n")
            argv = [str(d / "out"), "--lines", str(d / "lines.jsonl"), "--claims", str(d / "claims.jsonl"),
                    "--races", rk1, rk2, "--no-text", "--boot-reps", "10"]
            with self.assertRaisesRegex(SystemExit, "claims for races without lines"):
                M.main(argv)
            m = M.main(argv + ["--allow-claims-without-lines"])
            self.assertEqual(m["races"]["claims_without_lines"], {"s": {rk2: 1}})
            self.assertEqual(m["sources"]["s"]["group1"]["races_without_lines"], [rk2])


class TestEndToEnd(unittest.TestCase):
    @needs_wordnet
    def test_group4_floor_and_silent_race(self):
        """Two synthetic races; the system speaks in T-1 only. dTRACE pairs T-1's lines with T-2's reference, shifted
        by the start offset difference (100 s); T-2 has no lines and scores 0 in the macro."""
        import argparse
        import dataclasses
        rt1 = race_t1()
        rt2 = dataclasses.replace(race_t1(), race_key="T-2", start_offset_s=200.0)
        truth = {"T-1": rt1, "T-2": rt2}
        vec = {"a": np.array([1.0, 0.0]), "b": np.array([0.0, 1.0])}
        emb = types.SimpleNamespace(model="fake", get=lambda t: vec.get(t))
        refs = {"T-1": ([{"t": 104.0, "t_end": 104.0, "text": "a", "n_words": 1}], 1),
                "T-2": ([{"t": 205.0, "t_end": 205.0, "text": "b", "n_words": 1}], 1)}
        lines = {"T-1": [{"t_video": 105.0, "_e": 105.0, "_b": 105.0, "text": "a", "_norm": "a"}]}
        ctx = {"args": argparse.Namespace(boot_reps=10, gate_threshold=None), "lex": M.Lexical(), "emb": emb,
               "emb2": None, "next_race": {"T-1": "T-2", "T-2": "T-1"}, "facts_origin": {}, "state_src": {},
               "hardware": {}}
        facts = {k: F.provisional_facts(rt) for k, rt in truth.items()}
        agg, pr, *_ = M.eval_source("sys", ["T-1", "T-2"], lines, {}, truth, facts, {}, {}, refs, ctx)
        r1, r2 = pr
        self.assertAlmostEqual(r1["text_trace"], math.sqrt(math.exp(-1)))  # same text, 1 s apart
        self.assertAlmostEqual(r1["floor_trace"], math.sqrt(0.5))  # cos 0 -> S 0.5, shifted to 0 s apart
        self.assertAlmostEqual(r1["text_dtrace"], math.sqrt(math.exp(-1)) - math.sqrt(0.5))
        self.assertEqual(r1["floor_reference_race"], "T-2")
        self.assertEqual((r2["has_lines"], r2["cir"], r2["utility"], r2["heard_top1"], r2["text_trace"],
                          r2["text_n_model"]), (False, 0.0, 0.0, 0.0, 0.0, 0))
        self.assertEqual(agg["group1"]["races_without_lines"], ["T-2"])
        self.assertEqual(agg["group1"]["cir"]["n_races"], 2)  # the silent race counts in the macro


def ciu_fixture():
    """Race T-1 with a fake field, a sheet and six lines (e, text, claims); W_r = [97.5, 174]."""
    import confirmed_facts as CF
    fields = {"T-1": {1: "ALPHA STAR", 2: "BRAVO KING", 3: "CHARLIE ROSE", 4: "DELTA DAWN"}}
    f = lambda typ, n, fld, v: {"id": CF.fact_key(typ, n, fld), "subject": {"type": typ, "number": n}, "field": fld,
                                "value": v}
    sheet = CF.Sheet("T-1", [f("horse", 1, "weight", 54), f("horse", 4, "weight", 55),
                             f("race", None, "distance", 1200)])
    texts = [(105.0, "Alpha Star carries 54 kg."),           # 0 unit, correct (no checkpoint near)
             (112.5, "Number 1 leads, carrying 54 kg."),     # 1 order claim: not a prompt unit; correct, S1F top 3
             (120.0, "Bravo King is in good form."),          # 2 unit, no fact, interpretation
             (130.0, "Over 1400 metres today."),              # 3 unit, wrong race fact
             (140.5, "Number 4 Delta Dawn carries 55 kg."),   # 4 unit, correct; 4C: runner 4 is 4th (not top 3)
             (180.0, "Alpha Star carries 54 kg.")]            # 5 out of scope (b > 174)
    lines = [{"t_video": e, "_e": e, "_b": e, "text": t, "chunk": k} for k, (e, t) in enumerate(texts)]
    cs = M.prepare_claims([claim(1, 112.5, "leads", [1])], {"T-1": race_t1()})
    cs[0]["_line"] = 1
    return CF.Matcher(fields, set(), [sheet]), sheet, lines, cs


class TestCIU(unittest.TestCase):
    def test_prompt_driven(self):
        mt, sheet, lines, cs = ciu_fixture()
        row, ms = M.ciu_race(race_t1(), lines, cs, sheet, mt, "prompt", None, None)
        self.assertEqual((row["ciu_n_units"], row["ciu_n_units_correct"], row["ciu"]), (4, 2, 0.5))
        self.assertEqual((row["cf_correct"], row["cf_wrong"], row["cf_unconfirmed"]), (3, 1, 0))
        self.assertAlmostEqual(row["cf_precision"], 3 / 4)
        self.assertEqual((row["cf_correct_units"], row["cf_wrong_units"]), (2, 1))
        self.assertEqual((row["cf_distinct_correct"], row["cf_repeat_correct"]), (2, 1))  # 54 kg said twice
        self.assertAlmostEqual(row["cf_distinct_per_min"], 2 / (76.5 / 60))
        self.assertEqual((row["cf_rel_num"], row["cf_rel_den"], row["cf_relevance"]), (1, 2, 0.5))
        self.assertEqual((row["interp_units"], row["interp_share"]), (1, 0.25))
        self.assertIsNone(row["silence_share"])  # no logged steps
        self.assertIsNone(row["amb_n_windows"])  # no stream: n/a
        self.assertEqual(sorted({m["line"] for m in ms if m["in_wr"]}), [0, 1, 3, 4])
        self.assertEqual(ms[0]["span_text"], "carries 54 kg.")
        # line 5 (b = 180 > W_r end 174): counted outside W_r only, never in CIU
        self.assertEqual((row["cfo_lines"], row["cfo_correct"], row["cfo_wrong"], row["cfo_unconfirmed"]),
                         (1, 1, 0, 0))

    def test_gated_b4_meta(self):
        mt, sheet, lines, cs = ciu_fixture()
        b4 = lambda k, out, t, src=None: {"k": k, "t_chunk_end": t, "silent": out == "silent", "system":
                                          "verifier_gated", "meta": {"verifier": {"outcome": out,
                                                                                  "fallback_source": src}}}
        steps = [b4(0, "fallback", 104.0, "inventory:runner:1:weight"), b4(1, "pass", 112.0),
                 {"k": 2, "t_chunk_end": 119.0, "silent": False, "meta": {"action": "colour"}},
                 b4(3, "retried_pass", 129.0), b4(4, "fallback", 140.0, "state_template"),
                 b4(5, "fallback", 179.0, "inventory:race:distance"), b4(6, "silent", 150.0)]
        row, _ = M.ciu_race(race_t1(), lines, cs, sheet, mt, "gated", steps, None, mapping="b4")
        # units: line 0 (inventory fallback), 2 (colour policy); 1 / 3 passed, 4 is the state order template
        self.assertEqual((row["ciu_n_units"], row["ciu_n_units_correct"], row["ciu"]), (2, 1, 0.5))
        self.assertEqual((row["cf_correct_units"], row["cf_wrong_units"]), (1, 0))
        self.assertEqual((row["silence_n_steps"], row["silence_steps"]), (6, 1))  # step 5 is outside W_r
        with self.assertRaisesRegex(SystemExit, "no logged step"):
            M.ciu_race(race_t1(), lines, cs, sheet, mt, "gated", steps[1:], None, mapping="b4")
        for bad in ([dict(r, meta={}) if r["k"] == 3 else r for r in steps],
                    [b4(0, "fallback", 104.0)] + steps[1:]):  # no verdict / fallback without its source
            with self.assertRaisesRegex(SystemExit, "no b4 gate meta"):
                M.ciu_race(race_t1(), lines, cs, sheet, mt, "gated", bad, None, mapping="b4")
        oa = [{"k": k, "t_chunk_end": t, "silent": False, "meta": {"order_abstain": k in (0, 4)}}
              for k, t in enumerate((104.0, 112.0, 119.0, 129.0, 140.0, 179.0))]
        row, _ = M.ciu_race(race_t1(), lines, cs, sheet, mt, "gated", oa, None, mapping="order_abstain")
        self.assertEqual((row["ciu_n_units"], row["ciu_n_units_correct"]), (2, 2))  # lines 0 and 4

    def test_step_state_gpu_turn_rows(self):
        # GPU turn rows carry "text" ("" = silent); a turn that spoke into a multi-turn line is not silent even when
        # the line closes on a later turn's chunk
        rows = [{"k": 1, "text": "and they are"}, {"k": 2, "text": ""}, {"k": 3, "text": "off now"}]
        chunks_with_lines = {3}
        self.assertEqual([M.step_state(r, chunks_with_lines) for r in rows], ["written", "silent", "written"])
        self.assertEqual(M.step_state({"k": 4, "text": "   "}, set()), "silent")
        self.assertEqual(M.step_state({"k": 5}, {5}), "written")  # harness rows keep the chunk rule
        self.assertEqual(M.step_state({"k": 6}, set()), "silent")

    def test_step_state(self):
        st = lambda r, mp="b4", have=(0,): M.step_state(r, set(have), mp)
        fb = lambda src: {"k": 0, "silent": False, "meta": {"verifier": {"outcome": "fallback", "fallback_source": src}}}
        self.assertEqual(st(fb("inventory:runner:3:weight")), "abstain")
        self.assertEqual(st(fb("state_template")), "order")
        self.assertIsNone(st(fb(None)))  # not logged: refused by the caller, never guessed
        self.assertEqual(st({"k": 0, "silent": False, "meta": {"verifier": {"outcome": "pass"}}}), "order")
        self.assertEqual(st({"k": 0, "silent": False, "meta": {"verifier": {"outcome": "retried_pass"}}}), "order")
        self.assertEqual(st({"k": 0, "silent": True, "meta": {"verifier": {"outcome": "silent"}}}), "silent")
        self.assertEqual(st({"k": 0, "silent": False, "meta": {"action": "colour"}}), "abstain")
        self.assertEqual(st({"k": 0, "silent": False, "meta": {"order_abstain": False}}, "order_abstain"), "order")
        self.assertIsNone(st({"k": 0, "silent": False, "meta": {}}, "order_abstain"))
        self.assertEqual(st({"k": 1, "meta": {}}, None), "silent")  # vlm row: no line of step 1
        self.assertEqual(st({"k": 0, "meta": {}}, None), "written")
        self.assertFalse(M.has_gate({"meta": {"action": "colour"}}))

    def test_source_mechanism(self):
        b4 = [{"k": 0, "system": "verifier_gated", "meta": {"verifier": {"outcome": "pass"}}}]
        oa = [{"k": 0, "system": "ours", "meta": {"order_abstain": True}}]
        plain = [{"k": 0, "system": "writer_ungated", "meta": {}}]
        self.assertEqual(M.source_mechanism("b4", {"R1": b4}, ["R1"], False), ("gated", "b4"))  # by 'system'
        self.assertEqual(M.source_mechanism("ours", {"R1": oa}, ["R1"], True), ("gated", "order_abstain"))
        self.assertEqual(M.source_mechanism("b3", {"R1": plain}, ["R1"], False), ("prompt", None))
        with self.assertRaisesRegex(SystemExit, "not declared gated"):
            M.source_mechanism("ours", {"R1": oa}, ["R1"], False)
        with self.assertRaisesRegex(SystemExit, "no calls file"):
            M.source_mechanism("b4", {"R1": b4}, ["R1", "R2"], False)
        with self.assertRaisesRegex(SystemExit, "no calls file"):
            M.source_mechanism("ours", {}, ["R1"], True)
        with self.assertRaisesRegex(SystemExit, "no calls file"):  # B4 named by its line source, calls file missing
            M.source_mechanism("sys:verifier_gated:m:ticker", {}, ["R"], False)
        self.assertEqual(M.source_mechanism("sys:writer_ungated:m:ticker", {}, ["R"], False), ("prompt", None))

    def test_b4_mock_calls(self):
        """B4 mapping on the logged steps of both B4 mock runs: inventory fallback -> abstain, state template /
        pass / retried_pass -> order, no line -> silent; no written step is left unmapped."""
        import glob
        fs = sorted(glob.glob(str(ROOT / "results/20261123-2224-b4-pitwall-mock/oracle-b4-scripted/calls/*.jsonl"))
                    + glob.glob(str(B3B4_MOCK / "calls/*verifier_gated*.jsonl")))
        if not fs:
            self.skipTest("B4 mock runs not present")
        for f in fs:
            rows = M.read_jsonl(f)
            lines = M.read_jsonl(Path(f).parents[1] / (Path(f).stem + ".jsonl"))
            chunks = {ln["chunk"] for ln in lines}
            got = {r["k"]: M.step_state(r, chunks, "b4") for r in rows}
            for r in rows:
                v = r["meta"]["verifier"]
                want = "silent" if r.get("silent", r["k"] not in chunks) else \
                    "abstain" if str(v.get("fallback_source")).startswith("inventory") else "order"
                self.assertEqual(got[r["k"]], want, (f, r["k"]))
            self.assertTrue(all(got[ln["chunk"]] in ("abstain", "order") for ln in lines))
            self.assertEqual(M.source_mechanism("b4", {"R": rows}, ["R"], False), ("gated", "b4"))

    def test_na_handling(self):
        mt, sheet, lines, cs = ciu_fixture()
        rt = race_t1()
        row, ms = M.ciu_race(rt, [], [], sheet, mt, "prompt", None, None)  # silent race
        self.assertEqual((row["ciu"], row["ciu_n_units"], row["cf_precision"]), (None, 0, None))
        row, ms = M.ciu_race(rt, lines, cs, None, mt, "prompt", [{"k": 0, "t_chunk_end": 104.0}], None)  # no sheet
        self.assertEqual((row["ciu"], row["ciu_sheet"], ms), (None, False, []))
        self.assertEqual(row["silence_share"], 0.0)  # silence does not need a sheet
        blk = M.ciu_block([{"race_key": "T-1", "has_lines": True, **row}], [], ("prompt", None), 10)
        self.assertEqual(blk["ciu"]["value"], None)
        self.assertEqual(blk["races_na"]["T-1"]["reason"], "no sheet")
        self.assertEqual(blk["ambiguity"], "n/a: no shared order stream given")

    def test_ambiguity_windows(self):
        row = lambda t, order, conf: {"_avail": t, "order": order,
                                      "units": [{"saddle_no": n, "conf": c} for n, c in zip(order, conf)]}
        rows = [row(100.0, [1, 2, 3], [0.9, 0.9, 0.9]), row(110.0, [1, 2, None], [0.9, 0.9, None]),
                row(115.0, [1, 2, 3], [0.9, 0.4, 0.9]), row(125.0, [1, 2, 3], [0.9, 0.8, 0.7]),
                row(170.0, [2, 1, 3], [0.3, 0.9, 0.9])]
        self.assertEqual([M.top3_conf(r) for r in rows], [0.9, 0.0, 0.4, 0.7, 0.3])
        self.assertEqual(M.top3_conf({"order": [1, 2, 3], "units": []}), 1.0)  # no conf recorded = sure
        w = M.ambiguity_windows(rows, 0.5, 97.5, 174.0)
        self.assertEqual(w, [(110.0, 125.0), (170.0, 174.0)])  # contiguous rows merged; last clipped to W_r
        mt, sheet, lines, cs = ciu_fixture()
        cs2 = cs + M.prepare_claims([claim(20, 171.0, "leads", [4])], {"T-1": race_t1()})  # contradicted at FIN
        r, _ = M.ciu_race(race_t1(), lines, cs2, sheet, mt, "prompt", None, w)
        # window 1 holds lines 1 (correct fact) and 2; window 2 has no line but a contradicted order claim
        self.assertEqual((r["amb_n_windows"], r["amb_correct_fact"], r["amb_wrong_order"], r["amb_silence"]),
                         (2, 1, 1, 1))

    def test_tor_aliases_in_eval_source(self):
        import argparse
        rt = race_t1()
        ctx = {"args": argparse.Namespace(boot_reps=10, gate_threshold=None), "lex": None, "emb": None, "emb2": None,
               "next_race": {}, "facts_origin": {}, "state_src": {}, "hardware": {}}
        cs = M.prepare_claims([dict(c) for c in CLAIMS], {"T-1": rt})
        agg, pr, *_ = M.eval_source("sys", ["T-1"], {}, {"T-1": cs}, {"T-1": rt}, {"T-1": F.provisional_facts(rt)},
                                    {}, {}, None, ctx)
        for old, new in M.TOR_ALIASES.items():
            self.assertEqual(pr[0][new], pr[0][old])
            self.assertEqual(agg["group1"][new], agg["group1"][old])
        self.assertAlmostEqual(pr[0]["tor"], 5 / 12)
        self.assertIsNone(agg["ciu"])  # no sheets: no CIU group


class TestCIUEndToEnd(unittest.TestCase):
    def test_main_with_sheets(self):
        """A sys line file for one real race plus the human ASR, --no-text: CIU columns, mentions file, refusal for a
        race without a sheet, the human scored as a prompt-driven source."""
        hc_file = ROOT / "data/processed/claims/human_asr_v3.3.jsonl"
        human = hc_file.is_file()  # human claims are not part of the public repository: sys-only checks then
        hc_args = ["--human-claims", str(hc_file)] if human else []
        rk, rk2 = "1-20261101-01", "1-20261101-02"
        truth, _ = M.load_eval_truth()
        t0 = truth[rk].start_offset_s
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "sheets").mkdir()
            facts = [{"id": "horse.5.weight", "subject": {"type": "horse", "number": 5}, "field": "weight",
                      "value": 53}, {"id": "race.distance", "subject": {"type": "race", "number": None},
                                     "field": "distance", "value": 1200}]
            (d / "sheets" / f"{rk}.json").write_text(json.dumps({"race_key": rk, "facts": facts}))
            ls = [(t0 + 2, "Over 1,200 metres, they are off."), (t0 + 10, "Number 5 Winner Rising leads."),
                  (t0 + 20, "Winner Rising carries 53 kilos.")]
            (d / "lines.jsonl").write_text("".join(json.dumps({"race_key": rk, "source": "s", "t_video": t,
                                                               "text": x}) + "\n" for t, x in ls))
            argv = [str(d / "out"), "--lines", str(d / "lines.jsonl"), "--races", rk, "--no-text", "--boot-reps",
                    "10", "--sheets", str(d / "sheets"), *hc_args]
            m = M.main(argv)
            c = m["sources"]["s"]["ciu"]
            self.assertEqual((c["mechanism"], c["n_units"], c["n_units_with_correct"], c["ciu"]["value"]),
                             ("prompt", 2, 2, 1.0))
            self.assertEqual(c["counts"], {"correct": 2, "wrong": 0, "unconfirmed": 0})
            self.assertEqual(m["ciu_inputs"]["mechanism"],
                             {**({"human_asr": ["prompt", None]} if human else {}), "s": ["prompt", None]})
            import pandas as pd
            mm = pd.read_csv(d / "out" / "ciu_mentions.csv")
            if human:
                self.assertIsNotNone(m["sources"]["human_asr"]["ciu"]["n_units"])
                self.assertTrue(mm[mm["source"] == "human_asr"]["span_text"].isna().all())  # no caption text written
            self.assertEqual(sorted(mm[mm["source"] == "s"]["key"]), ["horse.5.weight", "race.distance"])
            self.assertTrue({"in_wr", "fact", "unit"} <= set(mm.columns))
            self.assertTrue(mm[mm["source"] == "s"]["in_wr"].all())
            # M6: --sheets leaves the human's non-CIU columns as they are without it (CIU lines are separate)
            m0 = M.main([str(d / "out0"), "--lines", str(d / "lines.jsonl"), "--races", rk, "--no-text", "--boot-reps",
                         "10", *hc_args])
            a0 = pd.read_csv(d / "out0" / "per_race.csv")
            a1 = pd.read_csv(d / "out" / "per_race.csv")[list(a0.columns)]
            pd.testing.assert_frame_equal(a0, a1)
            for g in ("group1", "group2", "group3b") if human else ():
                self.assertEqual(m0["sources"]["human_asr"][g], m["sources"]["human_asr"][g])
            # M7: captions are hashed whenever the text normaliser is built (here: --no-text with --sheets)
            man = json.loads((d / "out" / "manifest.json").read_text())
            self.assertTrue(any(k.startswith("data/interim/captions/") for k in man["inputs_sha256"]))
            self.assertEqual(list(m["ciu_inputs"]["sheet_sha256"]), [rk])
            if human:  # whole-caption lines outside W_r
                self.assertGreater(m["sources"]["human_asr"]["ciu"]["outside_wr"]["n_lines"], 0)
            with self.assertRaisesRegex(SystemExit, "no sheet"):
                M.main([str(d / "out2"), "--lines", str(d / "lines.jsonl"), "--races", rk, rk2, "--no-text",
                        "--boot-reps", "10", "--sheets", str(d / "sheets")])
            m2 = M.main([str(d / "out3"), "--lines", str(d / "lines.jsonl"), "--races", rk, rk2, "--no-text",
                         "--boot-reps", "10", "--sheets", str(d / "sheets"), "--allow-partial-sheets"])
            self.assertEqual(m2["sources"]["s"]["ciu"]["races_na"][rk2]["reason"], "no sheet")

    def test_main_b4_declared_by_system(self):
        """B4 / B3 mock lines (fallback-phase mock): B4 is gated by its step 'system' field, B3 prompt-driven;
        declaring B3 gated without order_abstain meta is refused."""
        run = B3B4_MOCK
        b4, b3 = run / "1-20261107-04.sys-verifier_gated.ticker.jsonl", run / "1-20261107-04.sys-writer_ungated.ticker.jsonl"
        if not (b4.is_file() and (ROOT / "data/interim/sheets/1-20261107-04.json").is_file()):
            self.skipTest("mock run or sheet not present")
        with tempfile.TemporaryDirectory() as d:
            argv = [str(Path(d) / "out"), "--lines", str(b4), str(b3), "--races", "1-20261107-04", "--no-text",
                    "--boot-reps", "10", "--sheets", str(ROOT / "data/interim/sheets")]
            m = M.main(argv)
            mech = m["ciu_inputs"]["mechanism"]
            self.assertEqual(mech["sys:verifier_gated:openai/gpt-6.1-terra:ticker"], ["gated", "b4"])
            self.assertEqual(mech["sys:writer_ungated:openai/gpt-6.1-terra:ticker"], ["prompt", None])
            c = m["sources"]["sys:verifier_gated:openai/gpt-6.1-terra:ticker"]["ciu"]
            self.assertEqual(c["n_units"], 8)  # the 8 inventory fallbacks; the 30 state-template steps are order
            with self.assertRaisesRegex(SystemExit, "no order_abstain gate meta"):
                M.main([str(Path(d) / "out2"), *argv[1:], "--gated", "writer_ungated"])

    def test_compare_refuses_other_sheets(self):
        import compare_systems as C
        import pandas as pd
        with tempfile.TemporaryDirectory() as d:
            def mk(name, src, sha):
                p = Path(d) / name
                p.mkdir()
                pd.DataFrame([{"source": src, "race_key": "R1", "ciu": 0.5}]).to_csv(p / "per_race.csv", index=False)
                (p / "metrics_v1.json").write_text(json.dumps({"metrics_version": "x", "params": {}, "ciu_inputs": {
                    "sheet_sha256": {"R1": sha}, "ambiguity_stream_sha256": None}}))
                (p / "facts.jsonl").write_text("")
                (p / "manifest.json").write_text(json.dumps({
                    "frozen_extractor": {"match": True}, "races": {}, "embeddings": {},
                    "outputs_sha256": {f: C.sha256(p / f) for f in C.CHECKED}}))
                return str(p)
            a, b, c = mk("a", "ref", "s1"), mk("b", "sys", "s1"), mk("c", "sys2", "s2")
            C.main([str(Path(d) / "o1"), "--dirs", a, b, "--reference", "ref", "--metrics", "ciu", "--reps", "10"])
            with self.assertRaisesRegex(SystemExit, "sheets, ambiguity streams or Whisper"):
                C.main([str(Path(d) / "o2"), "--dirs", a, c, "--reference", "ref", "--metrics", "ciu"])

    def test_compare_alias_for_old_dirs(self):
        import compare_systems as C
        import pandas as pd
        pr = pd.DataFrame([{"source": "a", "race_key": "R1", "cir": 0.5}])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x"
            p.mkdir()
            pr.to_csv(p / "per_race.csv", index=False)
            for f in ("metrics_v1.json", "facts.jsonl"):
                (p / f).write_text(json.dumps({"metrics_version": "x", "params": {}}) if f.endswith("json") else "")
            (p / "manifest.json").write_text(json.dumps({
                "frozen_extractor": {"match": True}, "races": {}, "embeddings": {},
                "outputs_sha256": {f: C.sha256(p / f) for f in C.CHECKED}}))
            systems = C.load([p])
            self.assertEqual(systems["a"][1].at["R1", "tor"], 0.5)


def _whisper_present():
    """Every transcript listed in data/raw/krbc_whisper/SHA256SUMS exists (team data, not in the public repository)."""
    sums = M.WHISPER_DIR / "SHA256SUMS"
    if not sums.is_file():
        return False
    files = [ln.split(None, 1)[1].strip().lstrip("./") for ln in sums.read_text(encoding="utf-8").splitlines()
             if len(ln.split(None, 1)) == 2]
    files = [f for f in files if f.startswith("out/")]
    return bool(files) and all((M.WHISPER_DIR / f).is_file() for f in files)


WHISPER_ABSENT = "team Whisper transcripts absent from data/raw/krbc_whisper/out/ (docs/data.md)"


class TestWhisperReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.truth, cls.keys = M.load_eval_truth()

    def test_refusal_without_transcripts(self):
        """No SHA256SUMS, or no eval race with a transcript: a clear refusal naming out/, docs/data.md and --no-text;
        one valid transcript is enough (that race covered, no refusal)."""
        msg = r"Whisper transcripts in .*/w/out/ \((.*)\); see docs/data\.md, or score without group 4 with --no-text"
        with tempfile.TemporaryDirectory() as d:
            w = Path(d) / "w"
            w.mkdir()
            with self.assertRaisesRegex(SystemExit, msg) as cm:
                M.whisper_files(self.keys, self.truth, w)
            self.assertIn("SHA256SUMS is missing", str(cm.exception))
            (w / "SHA256SUMS").write_text("")
            with self.assertRaisesRegex(SystemExit, msg) as cm:
                M.whisper_files(self.keys, self.truth, w)
            self.assertIn("no eval race has a transcript", str(cm.exception))
            rk = self.keys[0]
            f = w / "out" / "day" / f"R01_{self.truth[rk].video_id}.json"
            f.parent.mkdir(parents=True)
            f.write_text(json.dumps({"audio": f"audio/day/{f.stem}.m4a", "seconds": 1.0, "segments": []}))
            (w / "SHA256SUMS").write_text(f"{M.sha256(f)}  ./out/day/{f.name}\n")
            self.assertEqual(M.whisper_files(self.keys, self.truth, w), {rk: f})
        if not (M.WHISPER_DIR / "out").is_dir():  # public repository: the default folder is named
            with self.assertRaisesRegex(SystemExit, "data/raw/krbc_whisper/out/"):
                M.whisper_files(self.keys, self.truth)

    def test_mapping_31_of_52(self):
        if not _whisper_present():
            self.skipTest(WHISPER_ABSENT)
        wf = M.whisper_files(self.keys, self.truth)
        self.assertEqual((len(self.keys), len(wf)), (52, 31))
        days = sorted({rk.split("-")[1] for rk in wf})
        self.assertEqual(days, ["20261101", "20261107", "20261114"])
        self.assertFalse(any(rk.split("-")[1] in ("20261108", "20261115") for rk in wf))
        with tempfile.TemporaryDirectory() as d:  # a file that differs from SHA256SUMS is refused
            import shutil
            shutil.copytree(M.WHISPER_DIR, Path(d) / "w")
            f = wf[self.keys[0]]
            (Path(d) / "w" / f.relative_to(M.WHISPER_DIR)).write_text("{}")
            with self.assertRaisesRegex(SystemExit, "SHA256SUMS"):
                M.whisper_files(self.keys, self.truth, Path(d) / "w")

    def test_overlap_rule(self):
        """W_r of 1-20261101-01 = [20.45, 85.75]; a segment counts when it overlaps W_r (all its words kept); end =
        min(end, seconds); start >= end skipped; line time = max(segment start, W_r start)."""
        rk = "1-20261101-01"
        rt = self.truth[rk]
        lo, hi = M.race_window(rt)
        segs = [{"start": 1.0, "end": lo - 0.5, "text": "before the window"},
                {"start": lo - 3.0, "end": lo + 1.0, "text": "And they are away"},
                {"start": 40.0, "end": 44.0, "text": "Number 5 Winner Rising leads by two lengths"},
                {"start": hi + 1.0, "end": hi + 5.0, "text": "after the window"},
                {"start": 50.0, "end": 49.0, "text": "start after end"}]
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "R01_x.json"
            f.write_text(json.dumps({"seconds": 42.0, "segments": segs}))
            lines, n = M.TextNorm().whisper_reference(rk, rt, f)
        self.assertEqual([ln["t"] for ln in lines], [lo, 40.0])  # line time = max(start, W_r start)
        self.assertEqual(lines[1]["t_end"], 42.0)  # end = min(end, seconds)
        self.assertEqual(lines[1]["text"], "horse5 leads by 2 lengths")  # same normalisation as the model lines
        self.assertEqual(n, 4 + 8)
        self.assertEqual(lines[0]["text"], "and they are away")  # every word of the overlapping segment

    def test_floor_pairing(self):
        self.assertEqual(M.next_covered(["A", "B", "C", "D"], {"A", "C", "D"}), {"A": "C", "C": "D", "D": "A"})

    def test_uncovered_race_na(self):
        """T-1 covered, T-2 not: T-2 has no group-4 values (n/a, not 0) and the macro is over T-1 only."""
        import argparse
        import dataclasses
        rt1 = race_t1()
        rt2 = dataclasses.replace(race_t1(), race_key="T-2", start_offset_s=200.0)
        truth = {"T-1": rt1, "T-2": rt2}
        emb = M.FakeEmbedder()
        refs = {"T-1": ([{"t": 104.0, "t_end": 105.0, "text": "a b", "n_words": 2}], 2)}
        lines = {"T-1": [{"t_video": 105.0, "_e": 105.0, "_b": 105.0, "text": "a b", "_norm": "a b"}],
                 "T-2": [{"t_video": 205.0, "_e": 205.0, "_b": 205.0, "text": "a b", "_norm": "a b"}]}
        ctx = {"args": argparse.Namespace(boot_reps=10, gate_threshold=None), "lex": M.Lexical(), "emb": emb,
               "emb2": None, "next_race": {"T-1": "T-1"}, "facts_origin": {}, "state_src": {}, "hardware": {}}
        facts = {k: F.provisional_facts(rt) for k, rt in truth.items()}
        agg, pr, *_ = M.eval_source("sys", ["T-1", "T-2"], lines, {}, truth, facts, {}, {}, refs, ctx)
        self.assertAlmostEqual(pr[0]["text_trace"], math.sqrt(math.exp(-1)))  # identical text, 1 s apart
        self.assertNotIn("text_trace", pr[1])
        self.assertEqual(agg["group4"]["trace"]["n_races"], 1)
        self.assertEqual(agg["group4"]["races_without_reference"], ["T-2"])
        self.assertEqual(pr[1]["tor"], pr[1]["cir"])  # other groups still scored for the uncovered race

    def test_fake_embedder_and_no_paid_call(self):
        e = M.FakeEmbedder()
        self.assertTrue(np.array_equal(e.get("horse5 leads"), M.FakeEmbedder().get("horse5 leads")))
        self.assertAlmostEqual(M.cos(e.get("a b"), e.get("a b")), 1.0, places=5)
        with tempfile.TemporaryDirectory() as d:  # without --embed the API is never called
            emb = M.Embedder(M.EMBED_MODEL, Path(d) / "c.jsonl", enabled=False)
            emb._api_key = lambda: (_ for _ in ()).throw(AssertionError("API key read"))
            emb.ensure(["some text"])
            self.assertEqual(emb.stats["missing"], 1)
        with self.assertRaises(SystemExit):  # --embed and --no-embed together
            M.main(["x", "--embed", "--no-embed"])

    @needs_wordnet
    def test_main_covered_and_uncovered(self):
        """main with text on: a covered race gets group 4 against its Whisper reference, an uncovered one is n/a;
        the Whisper sha is recorded; without --embed / --embed-fake the API key is never read."""
        if not _whisper_present():
            self.skipTest(WHISPER_ABSENT)
        cov, unc = "1-20261101-01", "1-20261108-01"
        t0, t1 = self.truth[cov].start_offset_s, self.truth[unc].start_offset_s
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "lines.jsonl").write_text("".join(json.dumps({"race_key": rk, "source": "s", "t_video": t, "text": x})
                                                   + "\n" for rk, t, x in [
                (cov, t0 + 1, "And they are away."), (cov, t0 + 10, "Number 5 Winner Rising leads."),
                (unc, t1 + 10, "They are racing.")]))
            argv = [str(d / "out"), "--lines", str(d / "lines.jsonl"), "--races", cov, unc, "--boot-reps", "10",
                    "--embed-cache", str(d / "cache.jsonl")]
            m = M.main(argv + ["--embed-fake"])
            g4 = m["sources"]["s"]["group4"]
            self.assertEqual((g4["n_races_with_reference"], g4["races_without_reference"]), (1, [unc]))
            self.assertEqual(g4["dtrace"]["n_races"], 1)
            ref = m["group4_reference"]
            fl = ref["floor"][cov]["race"]  # the next covered eval race
            self.assertEqual(set(ref["whisper_sha256"]), {cov, unc, fl})  # scored + floor races
            self.assertIsNone(ref["whisper_sha256"][unc])
            self.assertEqual(ref["floor"][cov]["sha256"], ref["whisper_sha256"][fl])
            self.assertNotIn(unc, ref["floor"])
            self.assertEqual(ref["whisper_sha256"][cov], M.sha256(M.WHISPER_DIR / ref["files"][cov].split(
                "krbc_whisper/", 1)[1]))
            man = json.loads((d / "out" / "manifest.json").read_text())
            self.assertIn(ref["files"][cov], man["inputs_sha256"])
            self.assertEqual(man["embeddings"]["model"]["model"], M.FAKE_EMBED_MODEL)
            orig = M.Embedder._api_key
            M.Embedder._api_key = staticmethod(lambda: (_ for _ in ()).throw(AssertionError("API key read")))
            try:
                m2 = M.main([str(d / "out2"), *argv[1:]])  # no --embed: cached vectors only, missing counted
            finally:
                M.Embedder._api_key = orig
            self.assertGreater(json.loads((d / "out2" / "manifest.json").read_text())["embeddings"]["model"]
                               ["missing"], 0)
            self.assertIsNone(m2["sources"]["s"]["group4"]["trace"]["value"])

    def test_whisper_refusals(self):
        """A video with two files and a file whose audio path names another video are refused."""
        if not _whisper_present():
            self.skipTest(WHISPER_ABSENT)
        import shutil
        wf = M.whisper_files(self.keys, self.truth)
        rk = self.keys[0]
        src = wf[rk]
        with tempfile.TemporaryDirectory() as d:
            w = Path(d) / "w"
            shutil.copytree(M.WHISPER_DIR, w)
            dup = w / "out" / "copy" / src.name
            dup.parent.mkdir()
            shutil.copy(src, dup)
            with self.assertRaisesRegex(SystemExit, "several Whisper files"):
                M.whisper_files(self.keys, self.truth, w)
        with tempfile.TemporaryDirectory() as d:
            w = Path(d) / "w"
            shutil.copytree(M.WHISPER_DIR, w)
            f = w / src.relative_to(M.WHISPER_DIR)
            doc = json.loads(f.read_text())
            doc["audio"] = "stt1/audio/x/R01_other.m4a"
            f.write_text(json.dumps(doc))
            sums = (w / "SHA256SUMS").read_text().replace(M.sha256(src), M.sha256(f))  # sha kept consistent
            (w / "SHA256SUMS").write_text(sums)
            with self.assertRaisesRegex(SystemExit, "names another video"):
                M.whisper_files(self.keys, self.truth, w)

    def test_embedding_budget_shared(self):
        """The robustness embedder is built after the primary has spent and gets only the rest of the budget; with
        stubbed HTTP their total spend stays within --embed-budget-usd."""
        import argparse
        calls = []

        class Resp:
            status_code = 200

            def __init__(self, n, cost):
                self._d = {"data": [{"index": i, "embedding": [1.0, 0.0]} for i in range(n)], "usage": {"cost": cost}}

            def json(self):
                return self._d

        def post(url, headers, json, timeout):  # cost = 1e-3 per text
            calls.append((json["model"], len(json["input"])))
            return Resp(len(json["input"]), 1e-3 * len(json["input"]))

        fake_requests = types.SimpleNamespace(post=post)
        orig_mod, orig_key = sys.modules.get("requests"), M.Embedder._api_key
        sys.modules["requests"] = fake_requests
        M.Embedder._api_key = staticmethod(lambda: "test-key")
        try:
            with tempfile.TemporaryDirectory() as d:
                args = argparse.Namespace(embed_fake=False, embed=True, embed_model=M.EMBED_MODEL,
                                          embed_model2="openai/text-embedding-3-small", embed_cache_seed=[],
                                          embed_budget_usd=0.05)
                emb, emb2 = M.build_embedders(args, Path(d) / "c.jsonl", [f"text {i}" for i in range(10)])
                self.assertAlmostEqual(emb.stats["cost_usd"], 0.01)
                self.assertAlmostEqual(emb2.budget, 0.05 - 0.01)  # the rest of the budget, not the whole
                self.assertLessEqual(emb.stats["cost_usd"] + emb2.stats["cost_usd"], 0.05 + 1e-12)
                self.assertEqual([c[0] for c in calls], [M.EMBED_MODEL, "openai/text-embedding-3-small"])
        finally:
            M.Embedder._api_key = orig_key
            if orig_mod is None:
                sys.modules.pop("requests", None)
            else:
                sys.modules["requests"] = orig_mod

    def test_bleu_corpus_na_without_reference(self):
        import argparse
        rt1 = race_t1()
        ctx = {"args": argparse.Namespace(boot_reps=10, gate_threshold=None), "lex": M.Lexical(),
               "emb": M.FakeEmbedder(), "emb2": None, "next_race": {}, "facts_origin": {}, "state_src": {},
               "hardware": {}}
        lines = {"T-1": [{"t_video": 105.0, "_e": 105.0, "_b": 105.0, "text": "a", "_norm": "a"}]}
        agg, pr, *_ = M.eval_source("sys", ["T-1"], lines, {}, {"T-1": rt1}, {"T-1": F.provisional_facts(rt1)}, {},
                                    {}, {}, ctx)  # refs given, but no scored race has a reference
        self.assertIsNone(agg["group4"]["bleu4_corpus"])
        self.assertEqual(agg["group4"]["races_without_reference"], ["T-1"])

    def test_compare_human_descriptive_and_fake(self):
        """human_asr is left out by default; when named it is descriptive, outside Holm; fake-embedded dirs need
        --allow-fake."""
        import compare_systems as C
        import pandas as pd
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a"
            p.mkdir()
            rows = [{"source": s, "race_key": f"R{i}", "text_dtrace": v + 0.01 * i}
                    for s, v in (("ref", 0.0), ("sys1", 0.1), ("sys2", 0.2), ("human_asr", 0.5)) for i in range(4)]
            pd.DataFrame(rows).to_csv(p / "per_race.csv", index=False)
            (p / "metrics_v1.json").write_text(json.dumps({"metrics_version": "x", "params": {}}))
            (p / "facts.jsonl").write_text("")
            (p / "manifest.json").write_text(json.dumps({
                "frozen_extractor": {"match": True}, "races": {},
                "embeddings": {"model": {"model": "fake:hashbow-256", "missing": 0}, "model2": None},
                "outputs_sha256": {f: C.sha256(p / f) for f in C.CHECKED}}))
            with self.assertRaisesRegex(SystemExit, "fake embedder"):
                C.main([str(Path(d) / "o0"), "--dirs", str(p), "--reference", "ref", "--metrics", "text_dtrace"])
            doc = C.main([str(Path(d) / "o1"), "--dirs", str(p), "--reference", "ref", "--metrics", "text_dtrace",
                          "--reps", "10", "--allow-fake"])
            self.assertEqual((doc["systems"], doc["allow_fake"]), (["sys1", "sys2"], True))
            doc2 = C.main([str(Path(d) / "o2"), "--dirs", str(p), "--reference", "ref", "--metrics", "text_dtrace",
                           "--reps", "10", "--allow-fake", "--systems", "sys1", "sys2", "human_asr"])
            res, res1 = doc2["metrics"]["text_dtrace"]["systems"], doc["metrics"]["text_dtrace"]["systems"]
            self.assertTrue(res["human_asr"]["descriptive"])
            self.assertIsNone(res["human_asr"]["p_holm"])
            self.assertEqual(res["sys1"]["p_holm"], res1["sys1"]["p_holm"])  # Holm family unchanged by the human row
            self.assertEqual(doc2["descriptive_systems"], ["human_asr"])

    def test_compare_refuses_other_whisper(self):
        import compare_systems as C
        import pandas as pd
        with tempfile.TemporaryDirectory() as d:
            def mk(name, src, sha, floor=None):
                floor = floor or {"race": "R2", "sha256": "f1"}
                p = Path(d) / name
                p.mkdir()
                pd.DataFrame([{"source": src, "race_key": "R1", "text_dtrace": 0.1}]).to_csv(p / "per_race.csv",
                                                                                         index=False)
                (p / "metrics_v1.json").write_text(json.dumps({"metrics_version": "x", "params": {},
                                                               "group4_reference": {"whisper_sha256": {"R1": sha},
                                                                                    "floor": {"R1": floor}}}))
                (p / "facts.jsonl").write_text("")
                (p / "manifest.json").write_text(json.dumps({
                    "frozen_extractor": {"match": True}, "races": {}, "embeddings": {},
                    "outputs_sha256": {f: C.sha256(p / f) for f in C.CHECKED}}))
                return str(p)
            a, b, c = mk("a", "ref", "w1"), mk("b", "sys", "w1"), mk("c", "sys2", "w2")
            C.main([str(Path(d) / "o1"), "--dirs", a, b, "--reference", "ref", "--metrics", "text_dtrace",
                    "--reps", "10"])
            with self.assertRaisesRegex(SystemExit, "Whisper"):
                C.main([str(Path(d) / "o2"), "--dirs", a, c, "--reference", "ref", "--metrics", "text_dtrace"])
            e = mk("e", "sys3", "w1", {"race": "R2", "sha256": "f2"})  # same reference, other floor file
            with self.assertRaisesRegex(SystemExit, "Whisper"):
                C.main([str(Path(d) / "o3"), "--dirs", a, e, "--reference", "ref", "--metrics", "text_dtrace"])


class TestText(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tn = M.TextNorm()
        cls.truth, _ = M.load_eval_truth()

    def test_model_line_tokens(self):
        lines = [{"t_video": 50.0, "text": "Number 5 Winner Rising takes the lead, two lengths clear."}]
        self.assertEqual(self.tn.model_lines("1-20261101-01", lines)[0],
                         "horse5 takes the lead 2 lengths clear")

    def test_reference_lines(self):
        rk = "1-20261101-01"
        rt = self.truth[rk]
        lines, n_raw = self.tn.reference(rk, rt, ROOT / "data/interim/captions")
        lo, hi = M.race_window(rt)
        self.assertGreater(len(lines), 5)
        self.assertTrue(all(lo <= ln["t"] <= ln["t_end"] <= hi for ln in lines))
        self.assertTrue(all(ln["t_end"] - ln["t"] <= M.REF_MAX + 1e-6 for ln in lines))
        self.assertEqual(sum(ln["n_words"] for ln in lines), n_raw)
        self.assertTrue(any("horse" in ln["text"] for ln in lines))


class TestEmbedKey(unittest.TestCase):
    """Embedder._api_key: environment first, then ~/.env when it exists; a clear refusal otherwise."""

    def test_environment_first_then_env_file_then_refusal(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            env_file = Path(d) / ".env"
            with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-test-env", "HOME": d}):
                self.assertEqual(M.Embedder._api_key(), "sk-test-env")  # no file needed
            with mock.patch.dict(os.environ, {"HOME": d}):
                os.environ.pop("OPENROUTER_API_KEY", None)
                with self.assertRaisesRegex(SystemExit, "OPENROUTER_API_KEY is not set"):
                    M.Embedder._api_key()  # no ~/.env at all: no FileNotFoundError
                env_file.write_text("OTHER=1\n")
                with self.assertRaisesRegex(SystemExit, "OPENROUTER_API_KEY is not set"):
                    M.Embedder._api_key()
                env_file.write_text("OTHER=1\nOPENROUTER_API_KEY='sk-test-file'\n")
                self.assertEqual(M.Embedder._api_key(), "sk-test-file")
                self.assertEqual(M.Embedder._api_key(env_file), "sk-test-file")


if __name__ == "__main__":
    unittest.main(verbosity=1)
