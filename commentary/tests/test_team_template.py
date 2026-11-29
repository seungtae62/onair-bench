"""systems/team_template.py: the gate contract (order_abstain on every step), routes and determinism, offline."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import systems  # noqa: E402
from systems import base  # noqa: E402
from systems import team_template as T  # noqa: E402


def row(t, order, **kw):
    return {"race_key": "T-20261107-04", "t_video": t, "order": order, **kw}


def run_steps(sys_, feeds, start=10.0, step_s=2.5):
    out = []
    for k, feed in enumerate(feeds):
        b = start + step_s * k
        ctx = base.FakeCtx(feed=feed, t_dispatch=b, step=k, n_step=k, window=(b - step_s, b), has_stream=True)
        out.append(sys_.step(ctx))
    return out


def test_loads_as_a_plugin_and_needs_no_model_or_video():
    cls = systems.load("team_template")
    s = cls()
    assert (s.uses_llm, s.needs_frames, s.needs_feed) == (False, False, True)


def test_confident_reading_asserts_order_else_abstains_with_a_fact():
    s = T.System({"threshold": 0.5, "min_gap_s": 2.5})
    res = run_steps(s, [[row(9.0, [3, 1, 2], top3_conf=0.9)], [], [row(14.0, [1, 3, 2], top3_conf=0.2)], []])
    assert [r.meta["gate"]["route"] for r in res] == ["order", "fact", "fact", "fact"]
    assert [r.meta["order_abstain"] for r in res] == [False, True, True, True]
    assert res[0].lines[0].kind == "claim" and res[0].lines[0].text.startswith("Number 3 Horse 3 leads")
    assert all(r.lines[0].kind == "fallback" for r in res[1:])
    texts = [r.lines[0].text for r in res[1:]]
    assert len(set(texts)) == len(texts)  # a fact is said once per race


def test_every_step_carries_bool_order_abstain_and_gap_makes_silence():
    s = T.System({"min_gap_s": 5.0})
    res = run_steps(s, [[]] * 6)
    assert all(isinstance(r.meta["order_abstain"], bool) for r in res)
    assert [bool(r.lines) for r in res] == [True, False, True, False, True, False]
    assert [r.meta["gate"]["route"] for r in res][:2] == ["fact", "silent"]


def test_front_conf_follows_the_scorer_rule():
    assert T.front_conf({"order": [1, 2, 3], "top3_conf": 0.3}) == 0.3
    assert T.front_conf({"order": [1, 2, 3], "units": [{"saddle_no": 2, "conf": 0.4}]}) == 0.4
    assert T.front_conf({"order": [1, None, 3]}) == 0.0 and T.front_conf({"order": [1, 2]}) == 0.0
    assert T.front_conf({"order": [1, 2, 3], "stub": "oracle"}) == 1.0


def test_deterministic():
    feeds = [[row(9.0, [3, 1, 2])], [], [], [row(16.0, [1, 3, 2], top3_conf=0.1)], []]
    a = [[ln.to_dict() for ln in r.lines] for r in run_steps(T.System(), feeds)]
    b = [[ln.to_dict() for ln in r.lines] for r in run_steps(T.System(), feeds)]
    assert a == b
