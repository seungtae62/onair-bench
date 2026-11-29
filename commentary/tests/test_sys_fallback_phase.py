"""User low-confidence lines with race-phase tags (systems/fallback.py): phase bands, loader validation, tiered
selection, phase=None identity, B3 / B4 / B5 use of the user file, and snapshot replay from the run's own copy of it.
Offline: FakeCtx and the mock backend; the real prompts/systems/fallback_user_lines.txt is never created."""

import fnmatch
import io
import json
import shutil
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run  # noqa: E402
from systems import agentic_vlm as ag  # noqa: E402
from systems import base  # noqa: E402
from systems import fallback as F  # noqa: E402
from systems import verifier_gated as V  # noqa: E402
from systems import writer_ungated as W  # noqa: E402

HERE = Path(__file__).resolve().parent
FIXTURE = HERE / "fixtures" / "fallback_user_lines.txt"  # JSON content, as the harness file
LIVE = Path(F.__file__).resolve().parents[1] / "prompts" / "systems" / F.USER_LINES_NAME  # the user's file (if any)
RACE = "1-20261107-04"
START = 10.0
NAMES = {1: "GLOBAL HANAM", 2: "RISING STORM", 3: "RUSH QUEEN", 4: "NOW DAYS"}
CARD = {"race_key": RACE, "distance_m": 1400, "going": "Wet", "class": "Class 6",
        "runners": [{"no": n, "name": nm, "weight_kg": "54", "cap": "white"} for n, nm in NAMES.items()]}
OR = ["--backend", "openrouter", "--model", "openai/gpt-6.1-terra", "--provider-only", "openai",
      "--price-in", "2.5", "--price-out", "10"]


def race_view(card=CARD):
    return base.RaceView(race_key=RACE, card=card, card_text="\n".join(f"{n} | {nm}" for n, nm in NAMES.items()),
                         start_offset_s=START, window=(7.5, None), field=tuple(NAMES))


def user(race_key=RACE):
    return F.user_lines_for(F.load_user_file(FIXTURE), race_key)


@pytest.fixture
def user_file(monkeypatch):
    """Plugins built in this test load the fixture as their user file."""
    monkeypatch.setattr(F, "USER_LINES_FILE", FIXTURE)
    return FIXTURE


@pytest.fixture
def no_user_file(monkeypatch, tmp_path):
    monkeypatch.setattr(F, "USER_LINES_FILE", tmp_path / "absent.txt")


# ---------------------------------------------------------------- phase estimate
def bounds(d):
    """e (s) at which each band starts for distance d under the speed prior."""
    v = F.speed_prior(d)
    return {"start": 0.0, "early": F.START_S, "mid": d * F.EARLY_FRACTION / v, "turn": (d - F.TURN_M) / v,
            "straight": (d - F.STRAIGHT_M) / v, "finish": d / v, "post": F.POST_FACTOR * d / v}


def test_speed_prior_table():
    assert [F.speed_prior(d) for d in (800, 1000, 1001, 1200, 1300, 1400, 1700, 1800, 1900, 2000, 2300)] == \
        [16.4, 16.4, 16.2, 16.2, 16.0, 16.0, 15.8, 15.6, 15.6, 15.4, 15.4]
    assert F.PHASES[-1] == "any" and "not fitted" in F.PHASE_ASSUMPTION and F.PHASE_CLOCK == "t_dispatch"
    assert F.PRE == "pre" and F.PRE not in F.PHASES  # an estimate, never a user tag
    assert F.FINISH == "finish" and F.FINISH not in F.PHASES and "'finish'" in F.PHASE_ASSUMPTION
    assert F.POST_FACTOR == 1.08 and "POST_FACTOR" in F.PHASE_ASSUMPTION and "not fitted per race" in F.PHASE_ASSUMPTION


@pytest.mark.parametrize("d", [1000, 1200, 1300, 1700, 1800, 2000])
def test_phase_bands_at_boundaries(d):
    b, eps = bounds(d), 1e-6
    order = ["pre", "start", "early", "mid", "turn", "straight", "finish", "post"]
    for prev, nxt in zip(order, order[1:]):
        assert F.race_phase(b[nxt] - eps, d) == prev, (d, nxt)
        assert F.race_phase(b[nxt] + eps, d) == nxt, (d, nxt)
    assert F.race_phase(-2.5, d) == "pre" and F.race_phase(0.0, d) == "start" and F.race_phase(1e4, d) == "post"


def test_phase_bands_exact_edges_1400():
    # 1400 m at 16.0 m/s: covered is exact in binary at these e, so the inclusive edges are tested as written
    assert F.race_phase(-0.001, 1400) == "pre" and F.race_phase(0.0, 1400) == "start"
    assert F.race_phase(7.999, 1400) == "start" and F.race_phase(8.0, 1400) == "early"
    assert F.race_phase(49.999, 1400) == "mid" and F.race_phase(50.0, 1400) == "turn"  # remaining 600
    assert F.race_phase(59.375, 1400) == "straight"  # remaining 450
    assert F.race_phase(87.4999, 1400) == "straight" and F.race_phase(87.5, 1400) == "finish"  # remaining 0
    assert F.race_phase(90.0, 1400) == "finish" and F.race_phase(94.49, 1400) == "finish"
    assert F.race_phase(94.51, 1400) == "post"  # covered 1.08 x 1400 m
    assert F.race_phase(29.1, 1400) == "early" and F.race_phase(29.2, 1400) == "mid"  # covered 466.7 = D / 3


def test_short_race_turn_takes_precedence_over_early():
    # 800 m: D / 3 = 266.7 m covered, but remaining <= 600 from 200 m covered on: no mid band
    assert F.race_phase(12.0, 800) == "early" and F.race_phase(12.5, 800) == "turn"
    assert [F.race_phase(e, 800) for e in (8, 12.3, 22, 48.7, 48.8, 52.6, 52.8)] == \
        ["early", "turn", "straight", "straight", "finish", "finish", "post"]  # finish 48.78 s, post 52.68 s


def test_missing_distance_is_any_only():
    for d in (None, 0, "", "n/a", -100):
        assert F.race_phase(30.0, d) == "any"
    card = {k: v for k, v in CARD.items() if k != "distance_m"}
    info = F.phase_info(race_view(card), START + 30.0)
    assert info["phase"] == "any" and info["distance_m"] is None and "no distance_m" in info["note"]
    inv = F.Inventory(card, user_lines=user())
    got = [inv.next(phase="any")["id"] for _ in range(3)]
    assert got == ["user:a01", "user:a02", "race:going"]  # any-tagged user lines, then card lines
    assert all(x["source"] == "card" for x in iter(lambda: inv.next(phase="any"), None))


def test_phase_info_uses_the_dispatch_clock():
    info = F.phase_info(race_view(), START + 55.0)
    assert info == {"phase": "turn", "e_s": 55.0, "clock": "t_dispatch", "distance_m": 1400}


# ---------------------------------------------------------------- loader
def test_loader_formats_defaults_and_existing_fields(tmp_path):
    p = tmp_path / "u.txt"
    p.write_text(json.dumps([
        "Plain string line.",
        {"id": "a", "text": " Early line. ", "phase": "Early", "kind": "colour"},
        {"id": "b", "text": "Two phases.", "phase": ["turn", "straight", "turn"], "saddle_no": 3},
        {"id": "c", "text": "About two runners.", "about": [1, "2"], "race_key": RACE},
        {"id": "d", "text": "Other race.", "race_key": "1-20261101-01"}]))
    got = F.load_user_lines(p, race_key=RACE)
    assert [x["id"] for x in got] == ["user:0", "user:a", "user:b", "user:c"]
    assert got[0]["phase"] == ["any"] and got[1]["phase"] == ["early"] and got[1]["text"] == "Early line."
    assert got[2]["phase"] == ["turn", "straight"] and got[2]["about"] == [3] and got[3]["about"] == [1, 2]
    assert got[1]["kind"] == "colour" and "kind" not in got[0] and got[3]["race_key"] == RACE
    assert len(F.load_user_lines(p)) == 5
    u = F.load_user_file(p)
    assert u["file"] == "u.txt" and len(u["sha256"]) == 64 and len(F.user_lines_for(u, RACE)) == 4
    assert F.load_user_file(tmp_path / "absent.txt") is None


@pytest.mark.parametrize("entries,msg", [
    ([{"text": "x", "phase": "backstretch"}], "phase must be one of"),
    ([{"text": "x", "phase": "pre"}], "phase must be one of"),  # pre is an estimate, not a user tag
    ([{"text": "x", "phase": ["straight", "finish"]}], "phase must be one of"),  # finish neither
    ([{"text": "x", "phase": []}], "phase must be one of"),
    ([{"text": "x", "phase": ["early", 3]}], "phase must be one of"),
    ([{"text": "x", "phase": 5}], "phase must be one of"),
    ([{"text": "  "}], "has no text"),
    ([{"id": "p1", "text": "x"}, {"id": "p1", "text": "y"}], "repeats id"),
    ([{"id": 1, "text": "x"}, "y"], "repeats id"),  # an explicit id equal to another entry's index
    ([{"id": "p1", "text": "x", "race_key": "A"}, {"id": "p1", "text": "y", "race_key": "B"}], "repeats id"),
])
def test_loader_rejects(tmp_path, entries, msg):
    p = tmp_path / "u.txt"
    p.write_text(json.dumps({"lines": entries}))
    with pytest.raises(ValueError, match=msg):
        F.load_user_lines(p)
    with pytest.raises(ValueError, match=msg):
        F.load_user_file(p)


def test_user_file_is_json_in_a_snapshotted_txt(tmp_path):
    assert F.USER_LINES_NAME == "fallback_user_lines.txt" and LIVE.parent == Path(F.__file__).resolve().parents[1] / \
        "prompts" / "systems"
    assert F.USER_LINES_FILE != LIVE  # conftest: tests never read the user's live file
    assert any(fnmatch.fnmatch(f"prompts/systems/{F.USER_LINES_NAME}", g) for g in run.repro.SNAPSHOT_GLOBS)
    body = json.dumps({"lines": [{"id": "a", "phase": "turn", "text": "On the bend."}]})
    for name in ("u.txt", "u.json", "u"):  # JSON whatever the suffix (YAML only for .yaml / .yml)
        (tmp_path / name).write_text(body)
        assert [x["phase"] for x in F.load_user_lines(tmp_path / name)] == [["turn"]]
        assert F.load_user_file(tmp_path / name)["lines"][0]["text"] == "On the bend."


def test_loader_rejects_bad_json_and_shape(tmp_path):
    p = tmp_path / "u.txt"
    p.write_text("{not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        F.load_user_file(p)
    p.write_text(json.dumps({"lines": "one line"}))
    with pytest.raises(ValueError, match="expected a list"):
        F.load_user_file(p)


def checkable(path):
    """[(id, text, claims)] of a user file's lines that make an order / trend / finish claim under the frozen
    extractor: the entry's race card names for race-specific lines, numbered placeholders otherwise."""
    out = []
    for x in F.load_user_lines(path):
        field = F.CHECK_FIELD
        if x.get("race_key"):
            try:
                field = {r["no"]: r["name"] for r in run.racecard.load_race(x["race_key"])["runners"]}
            except (ValueError, KeyError, OSError):  # a race_key with no card: placeholders
                pass
        claims = V.extract_line(x.get("race_key") or "*", field, x["text"], 30.0)
        bad = [c for c in claims if c["predicate"] not in F.UNCHECKABLE]
        if bad:
            out.append((x["id"], x["text"], bad))
    return out


def test_fixture_lines_make_no_checkable_claims():
    """The fixture stands for low-confidence lines: no order or finish claim under the frozen extractor."""
    for x in F.load_user_file(FIXTURE)["lines"]:
        claims = V.extract_line(RACE, NAMES, x["text"], 30.0)
        assert {c["predicate"] for c in claims} <= {"other", "lateral"}, (x["text"], claims)
    assert F.checkable_lines(F.load_user_lines(FIXTURE)) == []


@pytest.mark.skipif(not LIVE.is_file(), reason="no user file prompts/systems/fallback_user_lines.txt yet")
def test_real_user_file_lines_make_no_checkable_claims():
    """The user's low-confidence lines must not make a claim the scorer would check (else they are claims, not
    fallback lines)."""
    assert checkable(LIVE) == []


def test_claim_check_failure_never_stops_loading(tmp_path, caplog, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("extractor broke")
    monkeypatch.setattr(V, "extract_line", boom)
    p = tmp_path / "u.txt"
    p.write_text(json.dumps({"lines": [{"id": "only", "text": "A unique line for the failing check."}]}))
    with caplog.at_level("WARNING", logger=F.__name__):
        u = F.load_user_file(p)
    assert [x["id"] for x in u["lines"]] == ["user:only"]
    assert any("claim check skipped: RuntimeError: extractor broke" in r.getMessage() for r in caplog.records)


def test_load_warns_on_lines_with_checkable_claims(tmp_path, caplog):
    p = tmp_path / "u.txt"
    p.write_text(json.dumps({"lines": [{"id": "ok", "text": "What a day at Seoul."},
                                       {"id": "bad", "phase": "post", "text": "Number 5 wins it."}]}))
    with caplog.at_level("WARNING", logger=F.__name__):
        u = F.load_user_file(p)
    assert len(u["lines"]) == 2  # still loaded: the warning flags the line for the user
    warn = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warn) == 1 and "user:bad" in warn[0] and "wins" in warn[0] and "user:ok" not in warn[0]
    assert [(i, preds) for i, _, preds in F.checkable_lines(u["lines"])] == [("user:bad", ["wins"])]
    assert [i for i, _, _ in checkable(p)] == ["user:bad"]
    caplog.clear()
    with caplog.at_level("WARNING", logger=F.__name__):
        F.load_user_file(FIXTURE)
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def test_inventory_status_per_race():
    assert F.inventory_status(None) == {"provisional": True, "status": F.STATUS, "user_lines_sha256": None,
                                        "user_lines_n": 0, "sheet_sha256": None, "sheet_n": 0}
    u = F.load_user_file(FIXTURE)
    st = F.inventory_status(u, F.user_lines_for(u, RACE))
    assert st["provisional"] is False and st["user_lines_sha256"] == u["sha256"] and "PROVISIONAL" not in st["status"]
    assert st["user_lines_n"] == 13
    only_other = {**u, "lines": [x for x in u["lines"] if x.get("race_key")]}  # the file has lines, none for RACE
    st = F.inventory_status(only_other, F.user_lines_for(only_other, RACE))
    assert st["provisional"] is True and st["status"] == F.STATUS and st["user_lines_sha256"] == u["sha256"]
    assert F.PROVISIONAL is True and "PROVISIONAL" in F.STATUS  # module default = card-only inventory


# ---------------------------------------------------------------- selection
def test_tier_preference_exact_then_any_then_card():
    inv = F.Inventory(CARD, user_lines=user())
    assert [inv.next(phase="turn")["id"] for _ in range(5)] == \
        ["user:t01", "user:t02", "user:a01", "user:a02", "race:field"]
    assert inv.next(phase="straight")["id"] == "user:h01"  # t02 (turn + straight) already used
    assert inv.next(phase="mid")["id"] == "user:m01"  # the other race's mid line is not in this race's inventory
    allowed = {x["id"] for x in user() if "post" in x["phase"] or "any" in x["phase"]}
    rest = list(iter(lambda: inv.next(phase="post"), None))
    assert [x["id"] for x in rest if x["source"] == "user"] == ["user:p01"]
    assert all(x["source"] == "card" or x["id"] in allowed for x in rest)
    assert inv.next(phase="early")["id"] == "user:e01"  # lines of other phases stay for their phase


@pytest.mark.parametrize("phase", [F.PRE, F.FINISH])
def test_pre_and_finish_allow_any_and_card_lines_only(phase):
    inv = F.Inventory(CARD, user_lines=user())
    got = [x["id"] for x in iter(lambda: inv.next(phase=phase), None)]
    assert got[:2] == ["user:a01", "user:a02"] and all(x.startswith(("race:", "runner:")) for x in got[2:])
    assert len(got) == 2 + len(F.card_lines(CARD))  # no phase-tagged line (straight, start, ...) in these bands
    assert F.Inventory(CARD, user_lines=user()).next(phase="start")["id"] == "user:s01"


def test_tier_keeps_about_and_max_words_rules():
    lines = [{"id": "user:r3", "text": "Rush Queen on the turn.", "source": "user", "about": [3], "phase": ["turn"]},
             {"id": "user:r4", "text": "Now Days on the turn.", "source": "user", "about": [4], "phase": ["turn"]},
             {"id": "user:g", "text": "A very long general line about the final turn here.", "source": "user",
              "about": [], "phase": ["turn"]},
             {"id": "user:any", "text": "General any.", "source": "user", "about": [], "phase": ["any"]}]
    inv = F.Inventory(CARD, user_lines=lines)
    assert inv.next(about=[4], phase="turn")["id"] == "user:g"  # a line about no runner first, inside the tier
    assert inv.next(about=[4, 3], phase="turn")["id"] == "user:r4"  # then about a runner, in `about` order
    assert inv.next(about=[], phase="turn")["id"] == "user:r3"  # else the first of the tier
    assert inv.next(about=[3], phase="turn")["id"] == "user:any"  # turn tier used up: any tier
    inv = F.Inventory(CARD, user_lines=lines)
    assert inv.next(phase="turn", max_words=5)["id"] == "user:r3"  # the long general line does not fit
    assert inv.next(phase="early", max_words=5)["id"] == "user:any"  # turn lines are not allowed in early


def test_no_repeat_within_a_race_across_phases():
    inv = F.Inventory(CARD, user_lines=user())
    got = [x["id"] for p in F.PHASES * 5 for x in [inv.next(phase=p)] if x is not None]
    assert len(got) == len(set(got)) == len(inv.lines) and inv.remaining() == 0
    assert all(inv.next(phase=p) is None for p in F.PHASES) and inv.next() is None


def old_next(inv, about=(), max_words=None):
    """Inventory.next before phases (copied from the previous fallback.py)."""
    fits = [x for x in inv.lines if x["id"] not in inv.used
            and (max_words is None or len(x["text"].split()) <= max_words)]
    pick = next((x for x in fits if not x["about"]), None) or \
        next((x for a in about for x in fits if a in x["about"]), fits[0] if fits else None)
    if pick is not None:
        inv.used.append(pick["id"])
    return pick


def test_phase_none_is_the_previous_behaviour():
    lines = user() + [{"id": "user:r3", "text": "Rush Queen again.", "source": "user", "about": [3], "phase": ["mid"]}]
    calls = [((), None), ((3,), None), ((), 4), ((1, 3), None), ((), 6), ((2,), None)] * 6
    a, b = F.Inventory(CARD, user_lines=lines), F.Inventory(CARD, user_lines=lines)
    assert [x and x["id"] for x in (a.next(about=ab, max_words=mw) for ab, mw in calls)] == \
        [x and x["id"] for x in (old_next(b, ab, mw) for ab, mw in calls)]
    for p in F.PHASES:  # card-only inventory: any phase gives the same picks as no phase
        a, b = F.Inventory(CARD), F.Inventory(CARD)
        assert [x and x["id"] for x in (a.next(about=ab, max_words=mw, phase=p) for ab, mw in calls)] == \
            [x and x["id"] for x in (b.next(about=ab, max_words=mw) for ab, mw in calls)]


# ---------------------------------------------------------------- plugins
def tags_any(item_id):
    """The fixture line is tagged any."""
    return "any" in {x["id"]: x["phase"] for x in user()}[item_id]


def b3_job(system, n, card=CARD):
    """B3 with colour_p 1: every step a colour line; step k dispatched at START + 2.5 (k - 1) (e = 2.5 (k - 1))."""
    out, hist = [], []
    for k in range(n):
        a, b = START - 5.0 + 2.5 * k, START - 2.5 + 2.5 * k
        ctx = base.FakeCtx(race=race_view(card), history=list(hist), t_dispatch=b, step=k, n_step=k, window=(a, b))
        res = system.step(ctx)
        hist += [(b, ln.text, ln.kind) for ln in res.lines]
        out.append(res)
    return out


def test_b3_user_file_changes_colour_lines_by_phase(user_file):
    s = W.System({"policy": "prior", "colour_p": 1.0})
    assert s.prompt_files == W.WRITER_FILES + (F.USER_LINES_NAME,) and W.System.prompt_files == W.WRITER_FILES
    res = b3_job(s, 41)
    phases = [r.meta["fallback"]["phase"] for r in res]
    assert phases == [F.race_phase(2.5 * (k - 1), 1400) for k in range(41)] and phases[:2] == ["pre", "start"]
    assert phases.index("post") == 39  # e = 95 s: covered 1520 m >= 1.08 x 1400 m
    assert [k for k, p in enumerate(phases) if p == "finish"] == [36, 37, 38]  # e 87.5-92.5 s: past the prior's finish
    ids = [r.meta["colour_id"] for r in res]
    # pre (k 0): an any line; start (k 1-4): both start lines, the other any line, a card line; early (k 5-12): both
    # early lines, then card lines
    assert ids[:8] == ["user:a01", "user:s01", "user:s02", "user:a02", "race:field", "user:e01", "user:e02",
                       "race:going"]
    k_turn = phases.index("turn")
    assert ids[k_turn:k_turn + 2] == ["user:t01", "user:t02"]
    k_str = phases.index("straight")
    assert ids[k_str:k_str + 2] == ["user:h01", "user:h02"] and ids[phases.index("post")] == "user:p01"
    assert all(i is None or not i.startswith("user:") or tags_any(i) for i in ids[36:39])  # finish: no straight line
    tags = {x["id"]: x["phase"] for x in user()}
    assert all(i not in tags or p in tags[i] or "any" in tags[i] for i, p in zip(ids, phases))
    m = res[0].meta["fallback"]
    assert m["provisional"] is False and m["user_lines_sha256"] == F.load_user_file(FIXTURE)["sha256"]
    assert m["user_lines_n"] == 13 and m["clock"] == "t_dispatch"
    base_ids = [r.meta["colour_id"] for r in b3_job(W.System({"policy": "prior", "colour_p": 1.0}), 41)]
    assert base_ids == ids  # deterministic


def test_b3_without_user_file_is_card_only(no_user_file):
    s = W.System({"policy": "prior", "colour_p": 1.0})
    assert s.prompt_files == W.WRITER_FILES
    res = b3_job(s, 12)
    assert all(r.meta["colour_id"] is None or r.meta["colour_id"].startswith(("race:", "runner:")) for r in res)
    assert res[0].meta["fallback"]["provisional"] is True and res[0].meta["fallback"]["user_lines_sha256"] is None
    # the same picks as an inventory without phases
    inv = F.Inventory(CARD)
    assert [r.meta["colour_id"] for r in res] == \
        [x and x["id"] for x in (inv.next(max_words=W.word_cap((0, 2.5))) for _ in range(12))]


def b4_step(system, t, feed=(), history=()):
    bad = json.dumps({"commentary": "What a day for racing."})  # no checkable claim: fails 3 times
    ctx = base.FakeCtx(race=race_view(), feed=list(feed), history=list(history), t_dispatch=t, step=0, n_step=0,
                       window=(t - 2.5, t), replies=[bad] * 3)
    return system.step(ctx)


def test_b4_fallback_state_line_first_then_phase_line(user_file):
    s = V.System()
    assert s.prompt_files == V.System.prompt_files + (F.USER_LINES_NAME,)
    res = b4_step(s, START + 55.0)  # no reading: no state template; turn phase -> the turn line
    assert res.meta["verifier"]["fallback_source"] == "inventory:user:t01" and res.meta["fallback"]["phase"] == "turn"
    assert [(x.text, x.kind) for x in res.lines] == [("Now they swing round the final bend.", "fallback")]
    row = {"race_key": RACE, "t_video": START + 64.0, "order": [3, 1, 2, 4], "finish_line": False}
    res = b4_step(V.System(), START + 65.0, feed=[row])  # a confident front: the state template stays first
    assert res.meta["verifier"]["fallback_source"] == "state_template" and res.meta["fallback"]["phase"] == "straight"


def test_b4_without_user_file_falls_back_to_card(no_user_file):
    res = b4_step(V.System(), START + 55.0)
    assert res.meta["verifier"]["fallback_source"] == "inventory:race:field"


def b5_ctx(t, history=()):
    fr = [base.fake_frame(round(t - 2.5 + 0.5 * i, 3), tag=str(i)) for i in range(1, 6)]
    answer = '{"commentary": "Number 3 leads.", "confidence": 0.8}'
    return base.FakeCtx(race=race_view(), frames=fr, replies=[answer], t_dispatch=t, window=(t - 2.5, t),
                        history=list(history))


def test_b5_deadline_precommits_the_phase_line(user_file):
    s = ag.System({"variant": "deadline"})
    assert s.prompt_files == ag.PROMPT_FILES + (F.USER_LINES_NAME,)
    for t, phase, want in ((START + 12.5, "early", "They settle into their stride."),
                           (START + 70.0, "straight", "Here comes the business end."),
                           (START + 90.0, "finish", "What a spectacle on the dirt today."),  # any line, not straight
                           (START + 95.0, "post", "And that is the race run at Seoul.")):
        ctx = b5_ctx(t)
        out = s.step(ctx)
        assert ctx.precommitted == [{"text": want, "kind": "fallback"}], (t, phase)
        assert out.meta["fallback"]["phase"] == phase and out.meta["fallback"]["provisional"] is False
    ctx = b5_ctx(START + 70.0, history=[(START + 60.0, "Here comes the business end.", "fallback")])
    s.step(ctx)
    assert ctx.precommitted[0]["text"] == "Into the home stretch they come."  # already said: next straight line
    assert ag.fallback_pick(CARD, [], 10, "straight", user())[1] == "inventory:user:t02"


def test_b5_without_user_file_precommits_card_lines(no_user_file):
    ctx = b5_ctx(START + 70.0)
    out = ag.System({"variant": "deadline"}).step(ctx)
    assert out.meta["fallback_source"] == "inventory:race:field" and out.meta["fallback"]["provisional"] is True


def test_steps_open_no_file_with_a_user_file(user_file, monkeypatch):
    import builtins
    import os
    systems = [W.System({"policy": "prior", "colour_p": 1.0}), V.System(), ag.System({"variant": "deadline"})]
    opened = []
    for mod in (builtins, io, os):
        real = mod.open
        monkeypatch.setattr(mod, "open", lambda f, *a, _r=real, **k: opened.append(str(f)) or _r(f, *a, **k))
    monkeypatch.setattr(F, "USER_LINES_FILE", Path("/nonexistent/fallback_user_lines.txt"))  # read at init only
    b3_job(systems[0], 6)
    assert b4_step(systems[1], START + 55.0).meta["verifier"]["fallback_source"] == "inventory:user:t01"
    systems[2].step(b5_ctx(START + 55.0))
    assert opened == []


# ---------------------------------------------------------------- snapshot / replay
def _verify(rd):
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = run.main(["verify", str(rd), "--max-recut", "0"])
    rep = json.loads(buf.getvalue())
    return rc, rep, {c["check"]: c["status"] for c in rep["checks"]}


def code_copy(dest):
    """A runnable copy of commentary/ (the snapshot file set; src/ linked so the copy's snapshots carry the claims
    extractor). run.py exports ONAIR_ROOT, so the data resolve from the copy."""
    run.repro.snapshot_code(dest / "commentary")
    (dest / "src").symlink_to(Path(run.__file__).resolve().parents[1] / "src")
    return dest / "commentary"


def test_mock_run_keeps_and_replays_its_own_user_file(tmp_path):
    code = code_copy(tmp_path / "tree")
    live = code / "prompts" / "systems" / F.USER_LINES_NAME
    shutil.copy(FIXTURE, live)
    rd = tmp_path / "run"
    jobs = "sys:writer_ungated:ticker,sys:verifier_gated:ticker"
    p = subprocess.run([sys.executable, "-I", "-B", str(code / "run.py"), "run", str(rd), "--race", RACE, "--mock",
                        *OR, "--oracle-stream", "--jobs", jobs], capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stderr[-2000:]
    snap = rd / "code" / "prompts" / "systems" / F.USER_LINES_NAME
    assert snap.read_bytes() == FIXTURE.read_bytes()
    sha = F.load_user_file(FIXTURE)["sha256"]
    cfg = json.loads((rd / "config.json").read_text())
    for m in ("sys:writer_ungated", "sys:verifier_gated"):
        assert cfg["systems"][m]["prompt_sha256"][F.USER_LINES_NAME] == sha
    lines = [json.loads(x) for x in (rd / f"{RACE}.sys-writer_ungated.ticker.jsonl").read_text().splitlines()]
    texts = {x["text"] for x in F.load_user_file(FIXTURE)["lines"]}
    assert any(x["text"] in texts for x in lines if x["kind"] == "colour")
    calls = [json.loads(x) for x in (rd / "calls" / f"{RACE}.sys-writer_ungated.ticker.jsonl").read_text().splitlines()]
    assert all(c["meta"]["fallback"]["user_lines_sha256"] == sha for c in calls)
    rc, rep, st = _verify(rd)
    assert rc == 0, [c for c in rep["checks"] if c["status"] not in ("pass", "skipped")]
    replay = {k: v for k, v in st.items() if "replayed from the code snapshot" in k}
    assert len(replay) == 2 and set(replay.values()) == {"pass"}
    snap.write_text(json.dumps({"lines": [{"id": "z", "phase": "any", "text": "A changed line."}]}))
    rc, rep, st = _verify(rd)  # tampering with the snapshot copy breaks the replay: replay reads that copy
    name = f"{RACE}.sys-writer_ungated.ticker: steps replayed from the code snapshot give the logged requests, crops " \
           "and lines"
    assert rc == 1 and st[name] == "fail" and st["code snapshot matches its SHA256SUMS"] == "fail"
