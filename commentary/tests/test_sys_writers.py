"""B3 writer_ungated / B4 verifier_gated / fallback inventory (systems/): template rendering, colour policies with
seeds, verifier pass / retry / fallback, no result leakage. Offline: FakeCtx with a scripted writer."""

import ast
import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prompt  # noqa: E402
from systems import fallback as F
from systems import verifier_gated as V
from systems import writer_ungated as W

ROOT = Path(__file__).resolve().parents[2]
RACE = "1-20261101-01"
NAMES = {1: "BOSTON HARBOR", 2: "RISING STORM", 3: "RUSH QUEEN", 4: "NOW DAYS", 5: "WINNER RISING",
         6: "MORNING BELL", 7: "NARU PARK", 8: "COWBOY STAR", 9: "NURI CHAMP", 10: "AWESOME MORNING",
         11: "WAWA SOCKS"}
CARD = {"race_key": RACE, "distance_m": 1000, "going": "Wet", "class": "Class 6", "win_time_s": 61.6,
        "runners": [{"no": n, "name": nm, "age": 2, "weight_kg": "53", "win_odds": "6.7", "cap": "white",
                     "jockey": "(-1)WOO IN CHEOL" if n == 7 else "SONG JAE CHUL", "trainer": "SONG MOON GIL",
                     "origin": "KOR", "gear": "SB+, PB+" if n == 5 else "", "rating": None}
                    for n, nm in NAMES.items()]}


def row(t, order, units=None, finish=False):
    r = {"race_key": RACE, "t_video": t, "order": order, "finish_line": finish}
    if units is not None:
        r["units"] = [{"saddle_no": n, "conf": c} for n, c in units.items()]
    return r


# ---------------------------------------------------------------- fallback inventory
def test_card_lines_cover_card_fields_without_odds_or_results():
    lines = F.card_lines(CARD)
    texts = [x["text"] for x in lines]
    assert texts[:3] == ["11 runners go to post over 1000 metres at Seoul.", "The going is described as wet today.",
                         "This is a Class 6 contest on the dirt."]
    assert "Number 7, Naru Park, ridden by Woo In Cheol." in texts  # apprentice allowance dropped
    assert "Winner Rising races in a special bit and a pacifier with blinkers." in texts
    assert "Winner Rising is Korean-bred, a two-year-old." in texts
    assert "Winner Rising carries 53 kilos." in texts
    assert not any("rating" in t for t in texts)  # rating None -> no line
    assert not any("6.7" in t or "odds" in t.lower() or "61.6" in t or "favour" in t.lower() for t in texts)
    assert len({x["id"] for x in lines}) == len(lines)
    assert F.PROVISIONAL is True and "PROVISIONAL" in F.STATUS
    # runner fact types rotate over the field: all jockey lines come before any trainer line
    kinds = [x["id"].split(":")[2] for x in lines if x["id"].startswith("runner:")]
    assert kinds == sorted(kinds, key=F.RUNNER_FACTS.index)


def test_missing_card_fields_are_skipped():
    card = {"distance_m": 1200, "runners": [{"no": 3, "name": "RUSH QUEEN"}]}
    assert [x["text"] for x in F.card_lines(card)] == ["1 runners go to post over 1200 metres at Seoul.",
                                                        "They race over 1200 metres on the dirt."]


def test_inventory_deterministic_no_repeats_about_and_cap():
    a, b = F.Inventory(CARD), F.Inventory(CARD)
    seq_a = [a.next() for _ in range(len(a.lines) + 2)]
    seq_b = [b.next() for _ in range(len(b.lines) + 2)]
    assert [x and x["id"] for x in seq_a] == [x and x["id"] for x in seq_b]
    got = [x["id"] for x in seq_a if x]
    assert len(got) == len(set(got)) == len(a.lines) and seq_a[-1] is None and a.remaining() == 0
    inv = F.Inventory(CARD)
    assert [inv.next(about=[9])["id"] for _ in range(3)] == ["race:field", "race:going", "race:class"]  # race first
    assert inv.next(about=[9])["about"] == [9]
    assert inv.next(about=[9])["about"] == [9]  # the next unused line about 9
    short = inv.next(max_words=6)
    assert len(short["text"].split()) <= 6
    s1 = [x["id"] for x in F.card_lines(CARD, seed=1)]
    assert s1 == [x["id"] for x in F.card_lines(CARD, seed=1)] and s1 != [x["id"] for x in F.card_lines(CARD)]


def test_user_lines_loader(tmp_path):
    p = tmp_path / "lines.json"
    p.write_text(json.dumps({"lines": ["A fine day at Seoul.", {"text": "Rush Queen loves the wet.", "saddle_no": 3,
                                                                  "race_key": RACE, "kind": "low_confidence"},
                                       {"text": "Other race line.", "race_key": "1-20261101-02"}]}))
    got = F.load_user_lines(p, race_key=RACE)
    assert [x["text"] for x in got] == ["A fine day at Seoul.", "Rush Queen loves the wet."]
    assert got[1]["about"] == [3] and got[1]["kind"] == "low_confidence" and got[0]["source"] == "user"
    inv = F.Inventory(CARD, user_lines=got)
    assert [inv.next(about=[3])["id"] for _ in range(5)] == ["user:0", "race:field", "race:going", "race:class",
                                                             "user:1"]  # general lines, then lines about runner 3
    y = tmp_path / "lines.yaml"
    y.write_text("- a\n")
    try:
        import yaml  # noqa: F401
    except ImportError:
        with pytest.raises(SystemExit):
            F.load_user_lines(y)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"text": " "}]))
    with pytest.raises(ValueError):
        F.load_user_lines(bad)


def test_inventory_lines_make_no_checkable_claims():
    """Colour lines must never carry an order or finish claim under the frozen extractor."""
    for x in F.card_lines(CARD):
        claims = V.extract_line(RACE, NAMES, x["text"], 30.0)
        assert {c["predicate"] for c in claims} <= {"other", "lateral"}, (x["text"], claims)


@pytest.mark.parametrize("front", [[5], [5, 6], [5, 6, 4], [11, 2, 9, 1]])
def test_state_line_passes_the_verifier(front):
    text = F.state_line(front, NAMES)
    order = front + [n for n in NAMES if n not in front]
    claims = V.extract_line(RACE, NAMES, text, 40.0)
    verdicts, reasons = V.verify(claims, vs(order), None, len(NAMES))
    leads = any(v["predicate"] == "leads" and v["subject"] == [front[0]] for v in verdicts)
    assert reasons == [] and leads, (text, verdicts)
    assert F.state_line([], NAMES) is None


# ---------------------------------------------------------------- B3 template and policies
def test_positions_tokens_and_confident_front():
    r = row(10.0, [5, None, None, 4, 5, 6], {5: 0.9, 4: 0.3, 6: 0.99})
    assert W.positions(r) == [5, None, None, 4, None, 6]  # unknown boxes kept, a repeated identity becomes None
    assert W.identified(r) == [5, 4, 6]
    assert W.order_tokens(r) == ["#5", "?", "#4?", "#5", "#6"]
    for rr in (r, row(1.0, [None, 3, None]), row(1.0, [2, 1], {2: 0.5, 1: 0.51}), row(1.0, [7, 8])):
        assert ", ".join(t.lstrip("#") for t in W.order_tokens(rr)) == prompt.order_text(rr)  # our pipeline's string
    assert W.confident_front(r) == [5]  # stops at the unidentified box
    assert W.confident_front(row(10.0, [5, 4, 6], {5: 0.9, 4: 0.3})) == [5]  # stops at the unsure identity
    assert W.confident_front(row(10.0, [None, 5])) == []
    assert W.confident_front(row(10.0, [3, 1, 2])) == [3, 1, 2]  # no units (oracle stub): sure


def test_event_text_mori_template():
    prev = row(20.0, [3, 5, 8, 6, 1])
    cur = row(22.0, [5, 3, 6, 1, 8], finish=True)
    assert W.event_text(cur, prev, 10.0) == (
        "[0:12.0] #5 leads, then #3, #6, #1, #8; #8 down 2 places since the previous reading; "
        "new leader #5 (was #3); finish line in view")
    assert W.event_text(row(9.0, [None]), None, 10.0) == "[-0:01.0] no horse identified"
    assert W.events_text([], None, 10.0) == "(no reading yet)"
    assert W.events_text([], cur, 10.0).startswith("(no new reading) [0:12.0] #5 leads")
    two = W.events_text([cur, row(24.0, [5, 6, 3, 1, 8])], prev, 10.0).splitlines()
    assert len(two) == 2 and two[1] == "[0:14.0] #5 leads, then #6, #3, #1, #8"
    # unknown front box: no "leads", no leader change; unsure identities marked as in prompt.order_text
    unk = row(24.0, [None, None, 5, 3, 6], {3: 0.2})
    assert W.event_text(unk, cur, 10.0) == "[0:14.0] order ?, #5, #3?, #6 (front runner not identified)"
    # flicker: 3 and 6 lose their identification; the identified runners keep their order -> no move reported
    assert W.event_text(row(26.0, [5, None, None, 1, 8]), cur, 10.0) == "[0:16.0] #5 leads, then ?, #1, #8"
    assert W.moves(row(1.0, [1, 2, 3, 4]), row(2.0, [4, 1, 2, 3])) == [(4, 3)]
    assert W.moves(row(1.0, [1, 2, 3, 4]), row(2.0, [None, None, None, 1, 4])) == []  # common order unchanged


def test_top_changed_ignores_identification_flicker():
    assert W.top_changed(None, row(1.0, [1, 2, 3]))
    assert not W.top_changed(row(1.0, [1, 2, 3, 4]), row(2.0, [1, None, 2, 3, 5]))
    assert W.top_changed(row(1.0, [1, 2, 3]), row(2.0, [1, 3, 2]))
    assert not W.top_changed(row(1.0, [1, 2, 3, 4]), row(2.0, [None, 2, 3, 4]))  # 1 unidentified: flicker
    assert not W.top_changed(row(1.0, [None, 2, 3, 4]), row(2.0, [1, 2, 3, 4]))  # 1 identified again
    assert not W.top_changed(row(1.0, [1, 2, 3]), row(2.0, [None, None, 1, 2, 3]))  # unknown boxes in front
    assert W.top_changed(row(1.0, [1, 2, 3, 4]), row(2.0, [None, 4, 1, 2]))  # 4 moved past 1, 2 (and 3 dropped)


def test_bernoulli_seeded_rate_and_independent_of_skips():
    draws = [W.bernoulli(W.SEED, RACE, k, W.COLOUR_P) for k in range(4000)]
    assert draws == [W.bernoulli(W.SEED, RACE, k, W.COLOUR_P) for k in range(4000)]
    assert abs(sum(draws) / len(draws) - W.COLOUR_P) < 0.03
    assert draws != [W.bernoulli(W.SEED, "1-20261101-02", k, W.COLOUR_P) for k in range(4000)]
    assert draws != [W.bernoulli(W.SEED + 1, RACE, k, W.COLOUR_P) for k in range(4000)]


def test_quiet_clock():
    q = W.QuietClock(5.0)
    assert not q.due(0.0) and not q.due(4.9) and q.due(5.0)
    q.colour(5.0)
    assert not q.due(9.0)
    q.event(9.0)
    assert not q.due(13.9) and q.due(14.0)


# ---------------------------------------------------------------- B4 verifier rules
def _judge_funcs():
    """spans / holds_order / holds_trend from src/scoring/judge.py, without importing truth (pandas)."""
    src = (ROOT / "src/scoring/judge.py").read_text()
    tree = ast.parse(src)
    want = ("spans", "holds_order", "holds_trend")
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in want]
    ns = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "judge_subset", "exec"), ns)
    return ns


def C(pred, subj, k=None, obj=None, resolver="number"):
    return {"predicate": pred, "subject": subj, "k": k, "object": obj, "resolver": resolver}


def vs(order, units=None, finish=False):
    return V.vstate(row(0.0, order, units, finish))


def test_checks_match_judge_without_unknown_boxes():
    """Fully identified, sure readings: check_claim == judge.holds_order / holds_trend on singleton groups (the
    finish line in view for wins / finish_rank); an unchanged rank is unsupported here (no margins)."""
    j = _judge_funcs()
    rng = random.Random(7)
    for _ in range(3000):
        runners = list(range(1, rng.randint(3, 10)))
        rng.shuffle(runners)
        pred = rng.choice(["leads", "top_k", "last", "rank", "ahead_of", "wins", "finish_rank"])
        subj = rng.sample(runners, rng.randint(1, 2))
        rest = [r for r in runners if r not in subj]
        obj = rng.sample(rest, 1) if rest else []
        if pred == "ahead_of" and not obj:
            continue
        k = rng.randint(1, len(runners))
        jp, jk = {"wins": ("rank", 1), "finish_rank": ("rank", k)}.get(pred, (pred, k))
        if pred == "wins" and len(subj) > 1:
            continue  # a dead heat needs abreast groups, which a stream reading does not have
        want = j["holds_order"](jp, subj, jk, obj, [[r] for r in runners])
        got = V.check_claim(C(pred, subj, k, obj), vs(runners, finish=True), None, len(runners))
        assert got[0] == ("pass" if want else "contradicted"), (pred, subj, k, obj, runners, got)
        before = list(runners)
        rng.shuffle(before)
        for tp in ("gaining", "fading"):
            got = V.check_claim(C(tp, subj), vs(runners), vs(before), len(runners))
            if all(before.index(s) == runners.index(s) for s in subj):
                assert got[0] == "unsupported"
            elif got[0] != "unsupported":  # mixed directions over two subjects can stay unsupported
                assert got[0] == ("pass" if j["holds_trend"](tp, subj, [[r] for r in before], [[r] for r in runners])
                                  else "contradicted"), (tp, subj, before, runners, got)


def test_check_claim_rules():
    cur, prev = vs([5, 6, 4, 3]), vs([6, 5, 4, 3])
    assert V.check_claim(C("leads", [5]), cur, prev, 11) == ("pass", "state")
    assert V.check_claim(C("leads", [6]), cur, prev, 11) == ("contradicted", "state")
    assert V.check_claim(C("rank", [4], 3), cur, prev, 11) == ("pass", "state")
    assert V.check_claim(C("ahead_of", [5], obj=[9]), cur, prev, 11) == ("unsupported", "not_in_state")
    assert V.check_claim(C("leads", [9]), cur, prev, 11) == ("unsupported", "not_in_state")
    assert V.check_claim(C("last", [3]), cur, prev, 11) == ("unsupported", "state_not_full_field")
    assert V.check_claim(C("last", [3]), cur, prev, 4) == ("pass", "state")
    assert V.check_claim(C("last", [4]), cur, prev, 11) == ("contradicted", "state")  # 3 is behind
    assert V.check_claim(C("gaining", [5]), cur, prev, 11) == ("pass", "state_trend")
    assert V.check_claim(C("fading", [5]), cur, prev, 11) == ("contradicted", "state_trend")
    assert V.check_claim(C("gaining", [4]), cur, prev, 11) == ("unsupported", "no_margin_in_state")  # same rank
    assert V.check_claim(C("fading", [3]), cur, prev, 11) == ("unsupported", "no_margin_in_state")
    assert V.check_claim(C("gaining", [5]), cur, None, 11) == ("unsupported", "no_previous_reading")
    assert V.check_claim(C("other", [5]), cur, prev, 11) == ("skipped", "not_checkable")
    assert V.check_claim(C("leads", [5], resolver="unresolved"), cur, prev, 11)[0] == "skipped"
    assert V.check_claim(C("rank", [5]), cur, prev, 11) == ("skipped", "missing_k")
    assert V.check_claim(C("leads", [5]), None, None, 11) == ("unsupported", "no_reading")


def test_check_claim_unknown_boxes_and_unsure_identities():
    unk = vs([None, 5, 6, None, 4])
    assert V.check_claim(C("leads", [5]), unk, None, 11) == ("unsupported", "depends_on_unknown")  # None ahead
    assert V.check_claim(C("leads", [6]), unk, None, 11) == ("contradicted", "state")  # 5 ahead for sure
    assert V.check_claim(C("top_k", [5], 2), unk, None, 11) == ("pass", "state")  # rank 1-2 either way
    assert V.check_claim(C("top_k", [4], 3), unk, None, 11) == ("unsupported", "depends_on_unknown")  # rank 3-5
    assert V.check_claim(C("top_k", [4], 2), unk, None, 11) == ("contradicted", "state")  # rank >= 3
    assert V.check_claim(C("rank", [5], 2), unk, None, 11) == ("unsupported", "depends_on_unknown")
    assert V.check_claim(C("rank", [4], 2), unk, None, 11) == ("contradicted", "state")
    assert V.check_claim(C("ahead_of", [5], obj=[4]), unk, None, 11) == ("pass", "state")
    assert V.check_claim(C("ahead_of", [4], obj=[6]), unk, None, 11) == ("contradicted", "state")
    sure = vs([5, 6, 4], {5: 0.9, 6: 0.4, 4: 0.95})  # 6 unsure: unknown box, and claims naming it unsupported
    assert sure["order"] == [5, None, 4] and sure["unsure"] == {6}
    assert V.check_claim(C("leads", [6]), sure, None, 11) == ("unsupported", "unsure_identity")
    assert V.check_claim(C("ahead_of", [5], obj=[6]), sure, None, 11) == ("unsupported", "unsure_identity")
    assert V.check_claim(C("rank", [4], 3), sure, None, 11) == ("unsupported", "depends_on_unknown")
    assert V.check_claim(C("leads", [5]), sure, None, 11) == ("pass", "state")
    assert V.check_claim(C("gaining", [5]), vs([5, 6]), vs([5, 6], {5: 0.1}), 11) == ("unsupported", "unsure_identity")
    assert V.check_claim(C("gaining", [4]), vs([4, 1, 2]), vs([None, 4, 2]), 11) == \
        ("unsupported", "depends_on_unknown")  # rank 1-2 before, 1 now
    assert V.check_claim(C("gaining", [4]), vs([4, 1, 2]), vs([1, None, 4]), 11) == ("pass", "state_trend")
    # finish calls: only on a reading with the finish line in view
    assert V.check_claim(C("wins", [5]), vs([5, 6]), None, 11) == ("unsupported", "finish_line_not_in_view")
    assert V.check_claim(C("wins", [5]), vs([5, 6], finish=True), None, 11) == ("pass", "state")
    assert V.check_claim(C("wins", [6]), vs([5, 6], finish=True), None, 11) == ("contradicted", "state")
    assert V.check_claim(C("finish_rank", [6], 2), vs([None, 6], finish=True), None, 11) == \
        ("unsupported", "depends_on_unknown")


def test_vocab_file_is_current_and_leave_one_out():
    fields, texts = V.caption_tokens()
    assert RACE in texts and len(texts) > 10
    X = V.extractor()
    built = V.build_vocab(fields, texts)
    assert set(built["*"]) == X.build_common(X.N.load_fields(), X.N.load_video_ids())  # the scorer's set
    assert built[RACE] == sorted(X.N.common_tokens({k: t for k, t in texts.items() if k != RACE}, fields))
    filed = V.load_vocab()
    assert {k: sorted(v) for k, v in filed.items()} == built  # prompts/systems/verifier_vocab.txt is up to date
    assert V.vocab("X-20990101-01") == filed["*"] and V.vocab(RACE) == filed[RACE]
    assert V.extractor_sha256() == V.EXTRACTOR_SHA256
    frozen = (ROOT / "results/20261120-2143-claims-v3.3/code_sha256.txt").read_text().split("\n")
    pins = {ln.split()[1]: ln.split()[0] for ln in frozen if ln.strip()}
    assert {k: pins[k] for k in V.EXTRACTOR_SHA256} == V.EXTRACTOR_SHA256
    assert "verifier_vocab.txt" in V.System.prompt_files and "verifier_vocab.txt" not in V.System.template_files


# ---------------------------------------------------------------- plugins with FakeCtx
from systems import base  # noqa: E402

START = 10.0


def race_view():
    text = "\n".join(f"{n} | {nm}" for n, nm in NAMES.items())
    card = {k: v for k, v in CARD.items() if k != "win_time_s"}  # the harness card has no result fields
    return base.RaceView(race_key=RACE, card=card, card_text=text, start_offset_s=START, window=(7.5, 100.0),
                         field=tuple(NAMES))


def reply(text):
    return json.dumps({"commentary": text})


class Job:
    """Drives one job: step k covers [7.5 + 2.5 k, 10 + 2.5 k), feed rows by step, scripted replies per step."""

    def __init__(self, system, feed_by_step=None, replies=None):
        self.sys, self.feed, self.replies = system, feed_by_step or {}, replies or {}
        self.history, self.results, self.ctxs = [], [], []

    def run(self, n_steps):
        for k in range(n_steps):
            a, b = 7.5 + 2.5 * k, 10.0 + 2.5 * k
            ctx = base.FakeCtx(race=race_view(), feed=self.feed.get(k, []), history=list(self.history),
                               t_dispatch=b, step=k, n_step=k, window=(a, b), replies=list(self.replies.get(k, [])))
            res = self.sys.step(ctx)
            assert not ctx.replies, f"step {k}: unused scripted replies {ctx.replies}"
            for ln in res.lines:
                ln.to_dict()
                self.history.append((b, ln.text, ln.kind))
            self.results.append(res)
            self.ctxs.append(ctx)
        return self


def test_b3_prior_policy_follows_seeded_draws_and_inventory():
    n = 30
    feed = {k: [row(10.0 + 2.5 * k - 0.5, [5, 6, 4, 3] if k % 2 else [6, 5, 4, 3])] for k in range(2, n)}
    want = [W.bernoulli(W.SEED, RACE, k, W.COLOUR_P) for k in range(n)]
    replies = {k: [reply(f"Number 5, Winner Rising, leads {k}.")] for k in range(n) if not want[k]}
    job = Job(W.System(), feed, replies).run(n)
    actions = [r.meta["action"] for r in job.results]
    assert actions == ["colour" if c else "claim" for c in want]
    colour = [ln for r in job.results for ln in r.lines if ln.kind == "colour"]
    assert len(colour) == sum(want) and len({ln.text for ln in colour}) == len(colour)  # inventory, no repeats
    claims = [r for r in job.results if r.meta["action"] == "claim"]
    assert all(r.lines[0].kind == "claim" for r in claims)
    k = next(k for k in range(3, n) if not want[k])
    turn = job.ctxs[k].requests[0]["messages"][1]["content"][-1]["text"]
    assert turn.startswith("EVENTS, race time ") and "#" in turn and job.results[k].lines[0].state["order"][0] in (5, 6)
    system = job.ctxs[k].requests[0]["messages"][0]["content"]
    assert f"at most {W.word_cap((0, 2.5))} words" in system
    assert job.ctxs[k].requests[0]["schema"] == W.SCHEMA
    again = Job(W.System(), feed, replies).run(n)  # deterministic replay
    assert [[ln.to_dict() for ln in r.lines] for r in again.results] == [[ln.to_dict() for ln in r.lines]
                                                                         for r in job.results]
    assert [r.meta for r in again.results] == [r.meta for r in job.results]
    other = Job(W.System({"seed": 1}), feed, {k: [reply("x")] for k in range(n)
                                               if not W.bernoulli(1, RACE, k, W.COLOUR_P)}).run(n)
    assert [r.meta["action"] for r in other.results] != actions


@pytest.mark.parametrize("policy,quiet", [("quiet5", 5.0), ("quiet25", 25.0)])
def test_b3_quiet_policy_colour_after_no_change(policy, quiet):
    # top-3 changes at steps 0 and 4, unchanged readings (only the tail moves) every step otherwise
    feed = {k: [row(10.0 + 2.5 * k - 0.5, ([5, 6, 4] if k < 4 else [6, 5, 4]) + ([3, 1] if k % 2 else [1, 3]))]
            for k in range(16)}
    replies = {0: [reply("Number 5 leads.")], 4: [reply("Number 6 takes over.")]}
    job = Job(W.System({"policy": policy}), feed, replies)
    with pytest.raises(AssertionError):  # quiet policies never call the writer without an event
        Job(W.System({"policy": policy}), feed, {}).run(1)
    job.run(16)
    acts = [r.meta["action"] for r in job.results]
    assert acts[0] == "claim" and acts[4] == "claim"
    t = [10.0 + 2.5 * k for k in range(16)]
    last_event, want = None, []
    for k in range(16):
        if k in (0, 4):
            last_event, a = t[k], "claim"
        elif t[k] - last_event >= quiet:
            last_event, a = t[k], "colour"
        else:
            a = "silent"
        want.append(a)
    assert acts == want
    assert all(not r.lines for r, a in zip(job.results, acts) if a == "silent")
    assert sum(len(c.requests) for c in job.ctxs) == 2


def test_b3_always_and_options():
    job = Job(W.System({"policy": "always"}), {0: [row(9.5, [3, 1, 2])]},
              {k: [reply("" if k == 1 else f"line {k}")] for k in range(3)}).run(3)
    assert [len(r.lines) for r in job.results] == [1, 0, 1]
    turn0 = job.ctxs[0].requests[0]["messages"][1]["content"][-1]["text"]
    turn1 = job.ctxs[1].requests[0]["messages"][1]["content"][-1]["text"]
    assert "[-0:00.5] #3 leads, then #1, #2" in turn0 and "(no new reading) [-0:00.5] #3 leads" in turn1
    with pytest.raises(ValueError):
        W.System({"policy": "nope"})
    with pytest.raises(ValueError):
        W.System({"temperature": 1})
    with pytest.raises(ValueError):
        V.System({"retries": -1})


def test_b3_unparsed_or_flagged_reply_is_silent():
    job = Job(W.System({"policy": "always"}), {}, {0: ["not json"], 1: [{"text": "", "flagged": True}]}).run(2)
    assert [r.lines for r in job.results] == [[], []]
    assert job.results[0].meta["json_ok"] is False and job.results[1].meta["flagged"] is True


STATE = [5, 6, 4, 3, 10, 8, 7, 11, 2, 1, 9]


def b4_job(replies, units=None, order=STATE, params=None, n=2):
    feed = {0: [row(9.0, [6, 5, 4, 3])], 1: [row(11.5, order, units)]}
    return Job(V.System({"policy": "always", **(params or {})}), feed, {0: [reply("")], **replies}).run(n)


def test_b4_pass():
    job = b4_job({1: [reply("Number 5, Winner Rising, leads from number 6, Morning Bell.")]})
    r = job.results[1]
    v = r.meta["verifier"]
    assert v["outcome"] == "pass" and len(job.ctxs[1].requests) == 1
    assert r.lines[0].kind == "claim" and r.lines[0].state == {"order": STATE}
    assert {c["predicate"] for c in v["attempts"][0]["claims"]} >= {"leads"}
    assert v["counts"] == {"pass": 1, "retried_pass": 0, "fallback": 0, "silent": 1}
    assert v["rates"] == {"pass": 1.0, "retried_pass": 0.0, "fallback": 0.0}
    assert job.results[0].meta["verifier"]["outcome"] == "silent" and job.results[0].meta["verifier"]["rates"] == \
        {"pass": None, "retried_pass": None, "fallback": None}


def test_b4_retry_names_failed_claim_then_passes():
    bad = "Number 6, Morning Bell, is in front."
    job = b4_job({1: [reply(bad), reply("Number 5, Winner Rising, leads.")]})
    v = job.results[1].meta["verifier"]
    assert v["outcome"] == "retried_pass" and [a["ok"] for a in v["attempts"]] == [False, True]
    assert v["attempts"][0]["reasons"] == ["contradicted"]
    reqs = job.ctxs[1].requests
    assert len(reqs) == 2 and reqs[1]["tag"] == "retry1"
    retry_turn = reqs[1]["messages"][1]["content"][-1]["text"]
    first_turn = reqs[0]["messages"][1]["content"][-1]["text"]
    assert retry_turn.startswith(first_turn) and f'You said: "{bad}"' in retry_turn
    assert ('The running order in the events above does not support: "Number 6, Morning Bell, is in front." '
            '(the order shows otherwise).') in retry_turn
    assert "state at least one position the events show and none they contradict." in retry_turn
    assert job.results[1].lines[0].text == "Number 5, Winner Rising, leads."
    assert v["attempts"][0]["claims"][0]["verdict"] == "contradicted"


def test_b4_two_retries_then_pass_and_retries_option():
    bad = reply("Number 6, Morning Bell, is in front.")
    good = reply("Number 5, Winner Rising, leads.")
    job = b4_job({1: [bad, bad, good]})  # default retries = 2 (Pitwall)
    v = job.results[1].meta["verifier"]
    assert V.RETRIES == 2 and v["outcome"] == "retried_pass" and len(v["attempts"]) == 3
    assert [r["tag"] for r in job.ctxs[1].requests] == ["writer", "retry1", "retry2"]
    job = b4_job({1: [bad, bad]}, params={"retries": 1})  # sensitivity: one retry, then the fallback
    v = job.results[1].meta["verifier"]
    assert v["outcome"] == "fallback" and len(v["attempts"]) == 2 and len(job.ctxs[1].requests) == 2
    assert V.System().est_per_step["calls"] == 3 and V.System({"retries": 1}).est_per_step["calls"] == 2
    assert V.System.est_per_step["calls"] == 3
    for bad_opt in ({"retries": "2"}, {"retries": -1}, {"require_checkable": "yes"}, {"fail_unsupported": 1}):
        with pytest.raises(ValueError):
            V.System(bad_opt)


def test_b4_requires_a_checkable_claim():
    off = reply("And they are away at Seoul.")
    job = b4_job({1: [off, reply(""), reply("Number 5, Winner Rising, leads.")]})
    v = job.results[1].meta["verifier"]
    assert [a["reasons"] for a in v["attempts"]] == [["no_checkable"], ["empty"], []]
    assert v["outcome"] == "retried_pass"
    retry1 = job.ctxs[1].requests[1]["messages"][1]["content"][-1]["text"]
    assert "It states no running position that the events above confirm." in retry1
    retry2 = job.ctxs[1].requests[2]["messages"][1]["content"][-1]["text"]
    assert 'You said: ""\nIt was empty.' in retry2
    job = b4_job({1: [off]}, params={"require_checkable": False})  # option off: a line without positions passes
    assert job.results[1].meta["verifier"]["outcome"] == "pass" and job.results[1].lines[0].text == \
        "And they are away at Seoul."


def test_b4_unsupported_claims_fail_only_with_the_flag():
    claims_line = "Number 5, Winner Rising, leads. Number 9 Nuri Champ is third."
    job = b4_job({1: [reply(claims_line)]}, order=[5, 6, 4])  # 9 not in the state: unsupported, not failing
    v = job.results[1].meta["verifier"]
    assert sorted(c["verdict"] for c in v["attempts"][0]["claims"]) == ["pass", "unsupported"]
    assert v["outcome"] == "pass"
    good = reply("Number 5, Winner Rising, leads.")
    job = b4_job({1: [reply(claims_line), good]}, order=[5, 6, 4], params={"fail_unsupported": True})
    v = job.results[1].meta["verifier"]
    assert v["attempts"][0]["reasons"] == ["unsupported"] and v["outcome"] == "retried_pass"
    retry = job.ctxs[1].requests[1]["messages"][1]["content"][-1]["text"]
    assert '"Number 9 Nuri Champ is third." (not shown in the order)' in retry
    only = reply("Number 9, Nuri Champ, is in front.")  # only unsupported: no checkable claim
    job = b4_job({1: [only, good]}, order=[5, 6, 4])
    v = job.results[1].meta["verifier"]
    assert v["attempts"][0]["reasons"] == ["no_checkable"]
    retry = job.ctxs[1].requests[1]["messages"][1]["content"][-1]["text"]
    assert ("It states no running position that the events above confirm; not shown: "
            '"Number 9, Nuri Champ, is in front." (not shown in the order).') in retry


def test_b4_fallback_template_then_inventory():
    bad = [reply("Number 6, Morning Bell, is in front."), reply("Number 4, Now Days, leads."),
           reply("Number 3, Rush Queen, leads.")]
    feed = {0: [row(9.0, STATE)], 1: [row(11.5, STATE)], 2: [row(14.0, STATE)], 3: [row(16.5, [None] + STATE)]}
    job = Job(V.System(), feed, {k: list(bad) for k in range(4)}).run(4)
    v = [r.meta["verifier"] for r in job.results]
    assert [x["outcome"] for x in v] == ["fallback"] * 4 and all(len(x["attempts"]) == 3 for x in v)
    texts = [r.lines[0].text for r in job.results]
    assert texts[0] == texts[2] == "Number 5, Winner Rising, leads from number 6, Morning Bell."
    assert texts[1] == "Number 5, Winner Rising, is in front."  # not the last emitted line again
    assert [x["fallback_source"] for x in v[:3]] == ["state_template"] * 3
    assert v[3]["fallback_source"].startswith("inventory:")  # front box unknown: no safe template
    assert all(r.lines[0].kind == "fallback" for r in job.results)
    assert v[3]["counts"]["fallback"] == 4 and v[3]["rates"]["fallback"] == 1.0
    for t in texts[:3]:  # the templates pass the verifier (checkable, none contradicted) on their state
        assert V.verify(V.extract_line(RACE, NAMES, t, 50.0), vs(STATE), None, 11)[1] == []


def test_b4_inventory_exhausted_is_silence():
    bad = [reply("Number 6, Morning Bell, is in front.")] * 3
    feed = {k: [row(9.0 + 2.5 * k, [None] + STATE)] for k in range(20)}  # no confident front: inventory only
    job = Job(V.System(), feed, {k: list(bad) for k in range(20)}).run(20)
    n_inv = len(F.card_lines(race_view().card))
    srcs = [r.meta["verifier"]["fallback_source"] for r in job.results]
    assert all(s.startswith("inventory:") for s in srcs[:n_inv]) and srcs[n_inv:] == ["none"] * (20 - n_inv)
    assert all(not r.lines for r in job.results[n_inv:])


def test_b4_fallback_uses_only_the_confident_front():
    units = {5: 0.9, 6: 0.2, 4: 0.99}
    job = b4_job({1: [reply("Number 6, Morning Bell, is in front."), reply("Number 3, Rush Queen, leads."),
                      reply("Number 4, Now Days, leads.")]}, units=units)
    assert job.results[1].lines[0].text == "Number 5, Winner Rising, is in front."  # 6 is unsure: not named
    w = job.ctxs[1].requests[0]["messages"][1]["content"][-1]["text"]
    assert "#5 leads, then #6?, #4, #3" in w  # the writer sees prompt.order_text's marks, as our pipeline does
    v = job.results[1].meta["verifier"]
    assert v["unsure"] == [6] and v["attempts"][0]["claims"][0]["reason"] == "unsure_identity"


def test_b4_trend_claims_use_previous_reading():
    job = b4_job({1: [reply("Number 5 Winner Rising is closing fast.")]})  # 6,5,... -> 5,6,...
    v = job.results[1].meta["verifier"]
    assert v["outcome"] == "pass" and v["attempts"][0]["claims"][0]["predicate"] == "gaining"
    job = b4_job({1: [reply("Number 6 Morning Bell is closing fast."), reply(""), reply("")]})
    c = job.results[1].meta["verifier"]["attempts"][0]["claims"][0]
    assert (c["predicate"], c["verdict"], c["reason"]) == ("gaining", "contradicted", "state_trend")
    job = b4_job({1: [reply("Number 4 Now Days is closing fast."), reply(""), reply("")]})  # rank 3 -> 3
    c = job.results[1].meta["verifier"]["attempts"][0]
    assert c["claims"][0]["reason"] == "no_margin_in_state" and c["reasons"] == ["no_checkable"]


def test_plugins_read_no_files_during_steps(monkeypatch):
    """No result leakage: after construction (prompts, extractor vocabulary) a step opens no file at all, so the order
    a plugin states can only come from ctx.feed and the card only from ctx."""
    import builtins
    import io
    import os

    opened = []

    def spy(real):
        def f(file, *a, **k):
            opened.append(str(file))
            return real(file, *a, **k)
        return f

    for mod in (builtins, io, os):
        monkeypatch.setattr(mod, "open", spy(mod.open))
    V.load_vocab.cache_clear()
    systems = [W.System({"policy": "always"}), W.System({"policy": "prior"}), W.System({"policy": "quiet5"}),
               V.System()]
    allowed = (str(ROOT / "commentary/prompts/systems") + "/", str(V.claims_dir()) + "/")
    assert opened and all(f.startswith(allowed) for f in opened), opened  # construction: prompts, extractor code
    opened.clear()
    feed = {0: [row(9.0, [6, 5])], 1: [row(11.5, STATE)], 3: [row(16.5, [None] + STATE)]}
    bad = reply("Number 6, Morning Bell, is in front.")
    for s in systems:
        job = Job(s, feed, {k: [bad] * 3 for k in range(5)} if s.params["policy"] == "always" else {})
        for k in range(5):  # writer replies on demand (policies differ in how many calls they make)
            a, b = 7.5 + 2.5 * k, 10.0 + 2.5 * k
            ctx = base.FakeCtx(race=race_view(), feed=feed.get(k, []), history=list(job.history), t_dispatch=b,
                               step=k, n_step=k, window=(a, b), replies=[bad] * 3)
            res = s.step(ctx)
            for ln in res.lines:
                job.history.append((b, ln.text, ln.kind))
            sent = json.dumps([ln.to_dict() for ln in res.lines]) + json.dumps(ctx.requests, default=str)
            assert "61.6" not in sent and "win_time" not in sent
    assert opened == []
    for f in ("writer_ungated.py", "verifier_gated.py", "fallback.py"):
        src = (ROOT / "commentary/systems" / f).read_text()
        bad = ("processed/records", "checkpoint_timeline", "races.csv", "kra_api", "import truth")
        assert not any(x in src for x in bad)


def test_b3_writer_sees_readings_that_arrived_on_colour_steps():
    k_col = next(k for k in range(1, 50) if W.bernoulli(W.SEED, RACE, k, W.COLOUR_P)
                 and not W.bernoulli(W.SEED, RACE, k + 1, W.COLOUR_P) and not W.bernoulli(W.SEED, RACE, k - 1,
                                                                                           W.COLOUR_P))
    feed = {k_col - 1: [row(5.0, [1, 2, 3])], k_col: [row(6.0, [3, 1, 2])], k_col + 1: []}
    sys_ = W.System()
    hist = []
    for k in range(k_col - 1, k_col + 2):
        a, b = 7.5 + 2.5 * k, 10.0 + 2.5 * k
        ctx = base.FakeCtx(race=race_view(), feed=feed[k], history=hist, t_dispatch=b, step=k,
                           n_step=k - (k_col - 1), window=(a, b), replies=[reply("ok")])
        res = sys_.step(ctx)
        if k == k_col + 1:
            assert res.meta["action"] == "claim" and res.meta["n_new_rows"] == 0
            assert res.meta["events"] == ("[-0:04.0] #3 leads, then #1, #2; #3 up 2 places since the previous "
                                          "reading; new leader #3 (was #1)")
        if k == k_col:
            assert res.meta["action"] == "colour" and res.meta["n_unseen_rows"] == 1
