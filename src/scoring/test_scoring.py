"""Unit tests on real records with the hand-made fixture (fixtures/claims_fixture.jsonl).

Run: uv run python -I src/scoring/test_scoring.py
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import pandas as pd
import score
from judge import holds_order, holds_trend, judge_checkpoint, judge_continuous
from truth import ContinuousOrder, _cp_distance, load_truth, parse_groups

FIXTURE = os.path.join(HERE, "fixtures/claims_fixture.jsonl")
TRUTH = load_truth()
COS = {k: ContinuousOrder(rt) for k, rt in TRUTH.items() if rt.curves and not rt.excluded}
CLAIMS = score.read_claims(FIXTURE)


class TestGroups(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_groups("(^5,6,10,11),4-(3,7,8),(1,2),9"), [[5], [6, 10, 11], [4], [3, 7, 8], [1, 2], [9]])
        self.assertEqual(parse_groups("(4,^6),2-3,5-7≡1 ·8"), [[6], [4], [2], [3], [5], [7], [1]])
        self.assertEqual(parse_groups("1≡4=(3,5),(2,7),6-11-(8,9) ·10")[-1], [8, 9])

    def test_holds(self):
        g = [[5], [6, 10, 11], [4]]
        self.assertTrue(holds_order("rank", [11], 2, None, g))
        self.assertFalse(holds_order("rank", [4], 4, None, g))
        self.assertTrue(holds_order("top_k", [6, 10], 3, None, g))
        self.assertFalse(holds_order("top_k", [6, 10, 11], 3, None, g))
        self.assertTrue(holds_order("last", [10, 4], None, None, g))
        self.assertFalse(holds_order("last", [5, 4], None, None, g))
        self.assertTrue(holds_order("ahead_of", [10, 11], None, [6], g))
        self.assertFalse(holds_order("ahead_of", [4], None, [6, 5], g))
        self.assertTrue(holds_trend("gaining", [4], [[1], [2], [4]], [[1], [4, 2]]))
        self.assertFalse(holds_trend("fading", [4], [[1], [2], [4]], [[1], [4, 2]]))

    def test_truth_conventions(self):
        rt = TRUTH["1-20261101-01"]
        self.assertNotIn("3C", [c.name for c in rt.checkpoints])  # duplicate of S1F
        g3f = next(c for c in rt.checkpoints if c.name == "G3F")
        self.assertEqual(g3f.group_source, "time_ties")
        self.assertEqual(g3f.groups[:2], [[5], [4, 6, 10]])
        fin = next(c for c in rt.checkpoints if c.name == "FIN")
        self.assertTrue(all(len(g) == 1 for g in fin.groups))
        r2 = TRUTH["1-20261101-02"]
        self.assertEqual(r2.unranked, {8})
        self.assertIsNone(r2.finish_ord[8])
        self.assertTrue(TRUTH["1-20261108-03"].excluded)


class TestFixture(unittest.TestCase):
    def test_checkpoint_v0(self):
        for c in CLAIMS:
            with self.subTest(c["claim_id"]):
                r = judge_checkpoint(c, TRUTH.get(c["race_key"]))
                self.assertEqual(r["verdict"], c["expect_v0"], r)
                if c.get("expect_v0_reason"):
                    self.assertEqual(r["reason"], c["expect_v0_reason"], r)
                for col in ("next", "rank"):
                    if c.get(f"expect_v0_{col}"):
                        self.assertEqual(r[f"{col}_verdict"], c[f"expect_v0_{col}"], (col, r))
                    if c.get(f"expect_v0_{col}_reason"):
                        self.assertEqual(r[f"{col}_reason"], c[f"expect_v0_{col}_reason"], (col, r))
                if c.get("expect_v0_truth_prefix"):
                    self.assertTrue(r["truth"].startswith(c["expect_v0_truth_prefix"]), r)
                if c["predicate"] not in ("gaining", "fading"):
                    self.assertEqual((r["next_verdict"], r["rank_verdict"]), (r["verdict"], r["verdict"]))

    def test_continuous(self):
        for c in CLAIMS:
            if "expect_cont" not in c:
                continue
            with self.subTest(c["claim_id"]):
                r = judge_continuous(c, TRUTH.get(c["race_key"]), COS.get(c["race_key"]), 3.0, 1.0)
                self.assertEqual(r["verdict"], c["expect_cont"], r)
                if c.get("expect_cont_reason"):
                    self.assertEqual(r["reason"], c["expect_cont_reason"], r)

    def test_continuous_reasons(self):
        by = {c["claim_id"]: c for c in CLAIMS}
        k = "1-20261101-01"
        self.assertEqual(judge_continuous(by["F14"], TRUTH[k], COS[k], 3, 1)["reason"], "before_first_checkpoint")
        self.assertEqual(judge_continuous(by["F15"], TRUTH[k], COS[k], 3, 1)["reason"], "after_finish")
        # point evaluation at an off-grid time snaps to the nearest grid time
        r = judge_continuous(by["F27"], TRUTH[k], COS[k], 0.33, -0.33)
        self.assertEqual((r["verdict"], r["tau"]), ("supported", 16.4), r)
        # trend claims compare the two ends of the window; a point window has no span
        self.assertEqual(judge_continuous(by["G04"], TRUTH[k], COS[k], 0.5, -0.5)["reason"], "span_too_short")
        r = judge_continuous(by["G04"], TRUTH[k], COS[k], 3, 1)
        self.assertEqual(r["reason"], "continuous_gap", r)
        self.assertIn("#11 rank", r["truth"])

    def test_strict_and_align_ok(self):
        by = {c["claim_id"]: c for c in CLAIMS}
        rt = TRUTH["1-20261101-01"]
        # S1F (^5,6,10,11): 10 can be 2nd with ties, strictly it is 3rd
        self.assertEqual(judge_checkpoint(by["F03"], rt)["verdict"], "supported")
        self.assertEqual(judge_checkpoint(by["F03"], rt, strict=True)["verdict"], "contradicted")
        self.assertEqual(judge_checkpoint(by["F01"], rt, strict=True)["verdict"], "supported")
        self.assertEqual([k for k, r in TRUTH.items() if not r.align_ok],
                         ["1-20261108-03", "1-20261115-04", "1-20261115-08"])

    def test_lag_window(self):
        by = {c["claim_id"]: c for c in CLAIMS}
        rt = TRUTH["1-20261101-01"]
        # 39.8 is 3.15 s after S1F: outside lag 3, inside lag 4
        self.assertEqual(judge_checkpoint(by["F28"], rt, lag_max=4.0)["verdict"], "supported")
        # label lag shifts the claim later on the race clock
        self.assertEqual(judge_checkpoint(by["F25"], rt, label_lag_s=-0.2)["verdict"], "unverifiable")


class TestContinuousModel(unittest.TestCase):
    def test_curves_hit_official_times(self):
        for key in ["1-20261101-01", "1-20261101-02", "1-20261107-03"]:
            rt = TRUTH[key]
            for cp in rt.checkpoints:
                d = _cp_distance(cp.name, rt.distance) if cp.name not in rt.corner_dist else rt.corner_dist[cp.name]
                for r, t in cp.times.items():
                    self.assertAlmostEqual(rt.curves[r].time_at(d), t, delta=0.02 if cp.name in rt.corner_dist else 1e-6)

    def test_monotone_positions(self):
        for co in COS.values():
            self.assertTrue((np.diff(co.pos, axis=0) >= -1e-9).all())

    def test_strict_order_at_tie_zero(self):
        rt = TRUTH["1-20261101-01"]
        co = ContinuousOrder(rt, tie_s=0.0)
        fin_leader = next(c for c in rt.checkpoints if c.name == "G1F")
        g = co.groups_at_index(co.index(fin_leader.t_race))
        self.assertEqual(g[0], [5])
        self.assertEqual([r for x in g for r in x][:2], [5, 6])


class TestPrematureFinish(unittest.TestCase):
    def test_counts(self):
        k = "1-20261101-01"  # G1F leader at 48.4 s, winner (#5) at 61.6 s; #4 third
        off = 22.95
        rows = [("wins", "wins", "6", None, "assertive", 30.0), ("wins", "wins", "5", None, "assertive", 55.0),
                ("wins", "wins", "5", None, "hedged", 40.0), ("wins", "wins", "5", None, "assertive", 70.0),
                ("finish_rank", "finish_rank", "4", 3, "assertive", 20.0), ("wins", "wins", "", None, "assertive", 25.0),
                ("leads", "leads", "5", None, "assertive", 20.0),
                ("leads", "wins", "6", None, "assertive", 35.0),  # premature call re-read as leads: still counted
                ("wins", "wins", "6", None, "assertive", 61.596)]  # 0.004 s before the winner: counted (unrounded)
        d = pd.DataFrame([{"race_key": k, "predicate": p, "predicate_orig": po, "subject": sj, "k": kk, "hedge": h,
                           "t_video": t + off, "t_race": round(t, 2), "v0_verdict": "unverifiable", "v0_reason": ""}
                          for p, po, sj, kk, h, t in rows])
        pf = score.premature_finish_calls(d, TRUTH)
        self.assertEqual(pf["finish_claims"], 8)
        self.assertEqual(pf["before_G1F"], {"n": 4, "share": 0.5, "correct": 1, "wrong": 2, "unresolved": 1})
        self.assertEqual(pf["before_finish"], {"n": 6, "share": 0.75, "correct": 2, "wrong": 3, "unresolved": 1})
        self.assertEqual(pf["hedged_in_race_before_finish"], 1)


class TestPostSwitch(unittest.TestCase):
    def test_sensitivity(self):
        claims = [dict(c) for c in CLAIMS]
        for c in claims:
            if c["claim_id"] == "F02":  # in-race leads claim, contradicted at S1F
                c["post_switch"] = True
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "claims.jsonl")
            with open(path, "w") as f:
                f.writelines(json.dumps(c) + "\n" for c in claims)
            df, m = score.main([path, os.path.join(d, "out"), "--no-sweep"])
        h = m["sources"]["fixture"]["headline"]
        sens = h["sensitivity"]
        self.assertEqual(sens["n_order_post_switch"], 1)
        self.assertEqual(sens["order_excl_post_switch"]["verifiable"], h["order"]["verifiable"] - 1)
        self.assertEqual(sens["order_excl_post_switch"]["contradicted"], h["order"]["contradicted"] - 1)
        self.assertEqual(int(df.post_switch.sum()), 1)


class TestSwitchRule(unittest.TestCase):
    def test_branches(self):
        k, off = "1-20261101-01", 22.95  # G1F leader 48.4 s; 4C 30.4 s (5 (4 6 10) ...); finish 5, 6, 4, ...
        base = {"race_key": k, "source": "m", "hedge": "assertive", "correction": False, "resolver": "name",
                "object": None, "post_switch": True}
        claims = [
            {**base, "claim_id": "p1", "t_video": off + 31, "predicate": "finish_rank", "k": 2, "subject": [6],
             "switch_t_video": off + 30, "alt_predicate": "rank"},  # premature: rank 2 at 4C (6 in 2-4)
            {**base, "claim_id": "p2", "t_video": off + 31, "predicate": "leads", "k": None, "subject": [6],
             "switch_t_video": off + 30, "running_only": True},  # premature: kept, 5 leads -> contradicted
            {**base, "claim_id": "f1", "t_video": off + 62, "predicate": "finish_rank", "k": 2, "subject": [6],
             "switch_t_video": off + 61, "alt_predicate": "rank"},  # real finish call: finish reading, 6 was 2nd
            {**base, "claim_id": "f2", "t_video": off + 62, "predicate": "leads", "k": None, "subject": [5],
             "switch_t_video": off + 61, "running_only": True},  # dropped
            {**base, "claim_id": "n1", "t_video": off + 31, "predicate": "leads", "k": None, "subject": [5],
             "running_only": True},  # no switch time: finish branch, dropped
        ]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "claims.jsonl")
            with open(path, "w") as f:
                f.writelines(json.dumps(c) + "\n" for c in claims)
            df, m = score.main([path, os.path.join(d, "out"), "--no-sweep"])
        v = df.set_index("claim_id")
        self.assertEqual((v.loc["p1", "predicate"], v.loc["p1", "v0_verdict"]), ("rank", "supported"))
        self.assertEqual((v.loc["p2", "predicate"], v.loc["p2", "v0_verdict"]), ("leads", "contradicted"))
        self.assertEqual((v.loc["f1", "predicate"], v.loc["f1", "v0_verdict"]), ("finish_rank", "supported"))
        self.assertEqual((v.loc["f2", "v0_verdict"], v.loc["f2", "v0_reason"]),
                         ("excluded", "running_only_after_finish_call"))
        self.assertEqual(v.loc["n1", "switch_branch"], "finish_call_no_switch_time")
        sr = m["sources"]["m"]["headline"]["post_switch_rule"]
        self.assertEqual(sr, {"post_switch": 5, "not_scored_race": 0,
                              "premature_switch": {"n": 2, "reinterpreted": 1, "running_only_kept": 1},
                              "finish_call": {"n": 3, "after_finish_guard": 0, "no_switch_time": 1,
                                              "running_only_dropped": 2}})
        h = m["sources"]["m"]["headline"]
        self.assertEqual((h["order"]["supported"], h["order"]["verifiable"]), (1, 2))  # p1, p2
        self.assertEqual(h["sensitivity"]["order_excl_post_switch"]["verifiable"], 0)  # rule ignored: all left out
        self.assertEqual(m["sources"]["m"]["n_excluded"], 0)  # dropped claims are not race exclusions


class TestSwitchGuard(unittest.TestCase):
    """review4: after a premature switch, claims at or after the official winner time keep the finish reading."""

    def rule(self, claims):
        return {c["claim_id"]: c for c in score.apply_switch_rule(claims, TRUTH)}

    def test_probe_post_finish_ordinals(self):
        # 1-20261107-04: offset 6.85, G1F 77.7, winner (#5) 91.5; result 5 6 9 ...; claims as extractor v3.2 emits
        # them for "Senna K cruises to an easy victory." at 40.0 and "Unicorn Prince wins it! Into The Galaxy
        # second, Senna K third." at 99.0 (race 92.15)
        k, sw = "1-20261107-04", 40.0
        base = {"race_key": k, "source": "m", "hedge": "assertive", "correction": False, "resolver": "name",
                "object": None}
        claims = [{**base, "claim_id": "w9", "t_video": 40.0, "predicate": "wins", "k": None, "subject": [9]},
                  {**base, "claim_id": "s6", "t_video": 99.0, "predicate": "finish_rank", "k": 2, "subject": [6],
                   "post_switch": True, "alt_predicate": "rank", "switch_t_video": sw},
                  {**base, "claim_id": "t9", "t_video": 99.0, "predicate": "finish_rank", "k": 3, "subject": [9],
                   "post_switch": True, "alt_predicate": "rank", "switch_t_video": sw},
                  {**base, "claim_id": "w5", "t_video": 99.0, "predicate": "wins", "k": None, "subject": [5]}]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "c.jsonl")
            with open(path, "w") as f:
                f.writelines(json.dumps(c) + "\n" for c in claims)
            df, m = score.main([path, os.path.join(d, "o"), "--no-sweep"])
        v = df.set_index("claim_id")
        self.assertEqual(list(v.loc[["s6", "t9"], "switch_branch"]), ["finish_call_after_finish"] * 2)
        self.assertEqual(list(v.loc[["s6", "t9"], "predicate"]), ["finish_rank"] * 2)
        h = m["sources"]["m"]["headline"]
        self.assertEqual((h["order"]["verifiable"], h["finish"]["supported"], h["finish"]["verifiable"]), (0, 3, 3))
        self.assertEqual(h["post_switch_rule"]["finish_call"]["after_finish_guard"], 2)
        # the early wrong call is counted by the premature metric
        self.assertEqual(h["premature_finish_calls"]["before_G1F"]["wrong"], 1)

    def test_strict_boundaries(self):
        k, off = "1-20261101-01", 22.95  # G1F leader 48.4 s, winner 61.6 s
        base = {"race_key": k, "source": "m", "predicate": "finish_rank", "k": 2, "subject": [6], "post_switch": True,
                "alt_predicate": "rank"}
        r = self.rule([{**base, "claim_id": "at_g1f", "t_video": off + 50, "switch_t_video": off + 48.4},
                       {**base, "claim_id": "pre", "t_video": off + 50, "switch_t_video": off + 48.3},
                       {**base, "claim_id": "at_win", "t_video": off + 61.6, "switch_t_video": off + 30},
                       {**base, "claim_id": "pad", "t_video": off + 62.5, "switch_t_video": off + 30},
                       {**base, "claim_id": "excl", "race_key": "1-20261108-03", "t_video": 50, "switch_t_video": 20},
                       {**base, "claim_id": "norec", "race_key": "9-20991231-01", "t_video": 50, "switch_t_video": 20}])
        self.assertEqual(r["at_g1f"]["_switch_branch"], "finish_call")  # switch exactly at G1F: a finish call
        self.assertEqual((r["pre"]["_switch_branch"], r["pre"]["predicate"]), ("premature_switch", "rank"))
        self.assertEqual(r["at_win"]["_switch_branch"], "finish_call_after_finish")  # at the winner time: finish
        self.assertEqual(r["pad"]["_switch_branch"], "finish_call_after_finish")  # no pad
        self.assertEqual((r["excl"]["_switch_branch"], r["norec"]["_switch_branch"]), ("excluded_race", "no_race_record"))

    def test_summarize_loader_applies_rule(self):
        import score_run
        k, off = "1-20261101-01", 22.95
        c = {"race_key": k, "source": "m", "claim_id": "x", "t_video": off + 31, "predicate": "finish_rank", "k": 2,
             "subject": [6], "post_switch": True, "alt_predicate": "rank", "switch_t_video": off + 30}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "c.jsonl"
            path.write_text(json.dumps(c) + "\n")
            (Path(d) / "empty.jsonl").write_text("")
            got = score_run.load_scored_claims(path, TRUTH)
            self.assertEqual(score_run.load_scored_claims(Path(d) / "empty.jsonl", TRUTH), [])
        self.assertEqual((got[0]["predicate"], got[0]["_switch_branch"]), ("rank", "premature_switch"))


class TestPostFinishGate(unittest.TestCase):
    def test_gate(self):
        k, off = "1-20261101-01", 22.95  # winner 61.6 s; FIN order 5 6 4 10 11 ...
        base = {"race_key": k, "source": "m", "hedge": "assertive", "correction": False, "resolver": "name",
                "object": None, "k": None}
        claims = [{**base, "claim_id": "in", "t_video": off + 49.0, "predicate": "leads", "subject": [5]},  # G1F
                  {**base, "claim_id": "at", "t_video": off + 61.6, "predicate": "rank", "k": 2, "subject": [6]},
                  {**base, "claim_id": "after", "t_video": off + 62.5, "predicate": "rank", "k": 3, "subject": [6]},
                  {**base, "claim_id": "fin", "t_video": off + 62.5, "predicate": "finish_rank", "k": 2, "subject": [6]}]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "c.jsonl")
            with open(path, "w") as f:
                f.writelines(json.dumps(c) + "\n" for c in claims)
            df, m = score.main([path, os.path.join(d, "o"), "--no-sweep"])
        v = df.set_index("claim_id")
        self.assertEqual(list(v.loc[["in", "at", "after", "fin"], "post_finish_order"]), [False, True, True, False])
        h = m["sources"]["m"]["headline"]
        g = lambda x: (x["supported"], x["verifiable"])
        self.assertEqual(g(h["order"]), (1, 1))  # only the in-race claim
        self.assertEqual(g(h["post_finish_placing_calls"]), (1, 2))  # "at": 6 second (yes), "after": 6 third (no)
        self.assertEqual(g(h["sensitivity"]["order_incl_post_finish"]), (2, 3))
        self.assertEqual(g(h["finish"]), (1, 1))  # finish claims are not gated
        self.assertEqual(m["scorer_version"], score.SCORER_VERSION)

    def test_switch_times(self):
        k = "1-20261107-04"  # offset 6.85, G1F 77.7
        d = pd.DataFrame([
            {"race_key": k, "v0_reason": "", "predicate_orig": "wins", "hedge": "assertive", "t_video": 40.0,
             "switch_t_video": None, "post_switch": False},
            {"race_key": k, "v0_reason": "", "predicate_orig": "finish_rank", "hedge": "assertive", "t_video": 99.0,
             "switch_t_video": 40.0, "post_switch": True},
            {"race_key": k, "v0_reason": "", "predicate_orig": "wins", "hedge": "assertive", "t_video": 99.0,
             "switch_t_video": None, "post_switch": False}])
        r = score.switch_times(d, TRUTH)[0]
        self.assertEqual((r["switch_t_race"], r["n_switches"], r["n_premature_switches"], r["n_tagged_claims"]),
                         ("33.15", 1, 1, 1))
        self.assertEqual((r["first_assertive_win_t_race"], r["first_finish_call_before_g1f"]), (33.15, True))


class TestCompare(unittest.TestCase):
    def test_pair_nearest_time(self):
        import compare
        key = ["race_key", "text"]
        pre = pd.DataFrame({"race_key": ["r"] * 3, "text": ["X"] * 3, "t_video": [10.0, 50.0, 90.0], "v": [1, 2, 3]})
        post = pd.DataFrame({"race_key": ["r"] * 2, "text": ["X"] * 2, "t_video": [49.0, 91.0], "v": [2, 3]})
        j = compare._pair(pre, post, key, ["t_video", "v"], 5.0)
        both = j[j._merge == "both"].sort_values("t_video_pre")
        self.assertEqual(list(zip(both.t_video_pre, both.t_video_post)), [(50.0, 49.0), (90.0, 91.0)])
        self.assertEqual(j[j._merge == "left_only"].t_video_pre.tolist(), [10.0])
        # beyond the tolerance nothing pairs
        j = compare._pair(pre, post.assign(t_video=[70.0, 70.0]), key, ["t_video", "v"], 5.0)
        self.assertEqual((j._merge == "both").sum(), 0)


class TestContentTime(unittest.TestCase):
    def test_join(self):
        import content_time
        line = {"race_key": "r", "source": "m", "t_video": 20.5, "t_chunk_end": 15.0, "text": "x"}
        claim = {"race_key": "r", "source": "m", "t_video": 20.5, "t_end": 20.5, "claim_id": "c1", "k": 2}
        out = content_time.content_time([claim], [line, {**line, "t_video": 23.0, "t_chunk_end": 17.5}])
        self.assertEqual((out[0]["t_video"], out[0]["t_end"], out[0]["t_video_live"], out[0]["k"]), (15.0, 15.0, 20.5, 2))
        with self.assertRaises(ValueError):  # duplicate line time
            content_time.content_time([claim], [line, dict(line)])
        with self.assertRaises(ValueError):  # claim without a line
            content_time.content_time([{**claim, "t_video": 99.0}], [line])
        # switch_t_video is mapped through the same index (review4 M2)
        sw_line = {**line, "t_video": 18.0, "t_chunk_end": 12.5}
        out = content_time.content_time([{**claim, "switch_t_video": 18.0}], [line, sw_line])
        self.assertEqual((out[0]["switch_t_video"], out[0]["switch_t_video_live"]), (12.5, 18.0))
        with self.assertRaises(ValueError):  # switch time without a line
            content_time.content_time([{**claim, "switch_t_video": 19.0}], [line, sw_line])


class TestScoreRun(unittest.TestCase):
    def test_line_files(self):
        import score_run
        ok = ["1-20261107-04.vlm.ticker.jsonl", "1-20261101-11.pipe.masked.jsonl"]
        bad = ["resumes.jsonl", "manifest.json", "1-20261107-04.vlm.ticker.claims.json", "calls.jsonl",
               "1-20261107-04.vlm.ticker-stream.jsonl", "1-20261107-04.stub-stream.jsonl"]  # stub-oracle streams
        self.assertTrue(all(score_run.LINE_RE.match(n) for n in ok))
        self.assertFalse(any(score_run.LINE_RE.match(n) for n in bad))

    def test_rulesets_and_lines(self):
        import score_run
        labs = score_run.labels("v3")
        self.assertEqual(list(labs), ["v3", "v2", "v1a"])  # headline label first
        self.assertEqual((labs["v3"]["code"], labs["v3"]["args"]), ("claims", ["--version", "v3"]))
        self.assertEqual(labs["v2"]["args"], ["--version", "v2"])  # explicit, not the default by accident
        self.assertEqual((labs["v1a"]["code"], labs["v1a"]["args"]), ("claims_v1a", []))
        self.assertEqual(labs["v3"]["human_claims"], "data/processed/claims/human_asr_v3.jsonl")
        new = score_run.labels("v9")  # configurable headline label, no reference run
        self.assertEqual(list(new), ["v9", "v2", "v1a"])
        self.assertEqual((new["v9"]["args"], new["v9"]["reference_run"]), (["--version", "v9"], None))
        self.assertEqual(score_run.PRIMARY, "v3.3")
        self.assertEqual(list(score_run.labels()), ["v3.3", "v2", "v1a"])
        self.assertTrue(all(lab["reference_run"] for lab in score_run.labels().values()))
        self.assertEqual(list(score_run.labels("v2")), ["v2", "v1a"])
        with tempfile.TemporaryDirectory() as d:
            ok, txt = Path(d) / "1-20261107-04.vlm.ticker.jsonl", Path(d) / "lines.txt"
            ok.write_text("{}\n")
            txt.write_text("{}\n")
            score_run.check_lines([ok])
            with self.assertRaises(SystemExit):
                score_run.check_lines([ok, txt])
            with self.assertRaises(SystemExit):
                score_run.check_lines([Path(d) / "missing.jsonl"])
            self.assertEqual(score_run.rel_project(ok, Path(d)), "1-20261107-04.vlm.ticker.jsonl")

    def test_extractor_guard(self):
        import score_run
        with tempfile.TemporaryDirectory() as d:
            proj, out = Path(d) / "proj", Path(d) / "out"
            (out / "code/claims").mkdir(parents=True)
            (out / "data/processed/claims").mkdir(parents=True)
            fake = "import sys\nout = sys.argv[sys.argv.index('--out') + 1]\nopen(out, 'w').write('{\"x\": 1}\\n')\n"
            (out / "code/claims/extract.py").write_text(fake)
            (out / "code/claims/names.py").write_text("# names\n")
            (out / "data/processed/claims/human_asr_v9.jsonl").write_text('{"x": 1}\n')
            sums = "".join(f"{score_run.sha256(out / 'code/claims' / f)}  {f}\n" for f in ("extract.py", "names.py"))
            (proj / "frozen").mkdir(parents=True)
            (proj / "frozen/code_sha256.txt").write_text(sums)
            saved = score_run.FROZEN_SNAPSHOTS
            try:
                score_run.FROZEN_SNAPSHOTS = {"vX": "frozen/code_sha256.txt"}
                g = score_run.extractor_guard(proj, out, "v9")
                self.assertEqual((g["frozen_snapshots_matched"], g["human_output_match"]), (["vX"], True))
                (out / "data/processed/claims/human_asr_v9.jsonl").write_text('{"x": 2}\n')  # output differs
                with self.assertRaises(SystemExit):
                    score_run.extractor_guard(proj, out, "v9")
                (out / "code/claims/names.py").write_text("# edited\n")  # not a frozen snapshot
                with self.assertRaises(SystemExit):
                    score_run.extractor_guard(proj, out, "v9")
            finally:
                score_run.FROZEN_SNAPSHOTS = saved

    def test_access_mode(self):
        import score_run
        self.assertEqual(score_run.access("r", 0), "r")
        self.assertEqual(score_run.access("rb", 0), "r")
        self.assertEqual(score_run.access("w", 0), "w")
        self.assertEqual(score_run.access("r+", 0), "w")
        self.assertEqual(score_run.access(None, os.O_RDONLY), "r")  # os.open read: kept as a read
        self.assertEqual(score_run.access(None, os.O_WRONLY | os.O_CREAT), "w")

    def test_check_code(self):
        import score_run
        with tempfile.TemporaryDirectory() as d:
            s = Path(d)
            (s / "code/scoring").mkdir(parents=True)
            (s / "code/scoring/judge.py").write_text("x = 1\n")
            h = score_run.sha256(s / "code/scoring/judge.py")
            m = {"code": {"code/scoring/judge.py": {"sha256": h}}}
            (s / "code/SHA256SUMS").write_text(f"{h}  code/scoring/judge.py\n")
            self.assertEqual(score_run.check_code(s, m), ([], []))
            # edit the file and its SUMS line: still caught against the manifest
            (s / "code/scoring/judge.py").write_text("x = 2\n")
            h2 = score_run.sha256(s / "code/scoring/judge.py")
            (s / "code/SHA256SUMS").write_text(f"{h2}  code/scoring/judge.py\n")
            self.assertEqual(score_run.check_code(s, m)[0], ["code/scoring/judge.py", "code/SHA256SUMS"])
            # a file the manifest does not list
            (s / "code/scoring/judge.py").write_text("x = 1\n")
            (s / "code/SHA256SUMS").write_text(f"{h}  code/scoring/judge.py\n")
            (s / "code/scoring/extra.py").write_text("y = 1\n")
            self.assertEqual(score_run.check_code(s, m), ([], ["code/scoring/extra.py"]))

    def test_sweep_filenames(self):
        names = score.sweep_filenames(["human_asr", "model:google/gemini:vlm:ticker", "model:google_gemini:vlm:ticker"])
        self.assertEqual(names["human_asr"], "sweep_human_asr.csv")
        self.assertEqual(names["model:google/gemini:vlm:ticker"], "sweep_model_google_gemini_vlm_ticker.csv")
        self.assertNotEqual(names["model:google_gemini:vlm:ticker"], names["model:google/gemini:vlm:ticker"])
        self.assertEqual(len(set(names.values())), 3)


class TestEndToEnd(unittest.TestCase):
    def test_cli_and_corrections(self):
        with tempfile.TemporaryDirectory() as d:
            df, m = score.main([FIXTURE, d, "--no-sweep"])
            self.assertTrue(os.path.exists(os.path.join(d, "verdicts.csv")))
            s = m["sources"]["fixture"]
            self.assertEqual(s["n_excluded"], 1)
            v0 = s["checkpoint_v0"]
            n_other = sum(c["predicate"] == "other" for c in CLAIMS)
            self.assertEqual((v0["n_all"], v0["n_other"], v0["n"]), (len(CLAIMS) - 1, n_other, len(CLAIMS) - 1 - n_other))
            exp = pd.Series([c["expect_v0"] for c in CLAIMS])
            self.assertEqual(v0["supported"], int((exp == "supported").sum()))
            self.assertEqual(v0["contradicted"], int((exp == "contradicted").sum()))
            with open(os.path.join(d, "metrics.json")) as f:
                json.load(f)
            pair = df[df.claim_id.isin(["F46", "F47"])].copy()
            cr = score.corrections(pair)
            self.assertEqual(cr["moves"], {"toward": 1})


if __name__ == "__main__":
    unittest.main(verbosity=1)
