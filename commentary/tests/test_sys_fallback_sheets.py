"""Confirmed-information sheets in the fallback inventory (systems/fallback.py; notes/confirmed_info_spec.md 3-5, 7):
builder and loader, card duplicates, sheet tier rules (confirmed runners, race-level lines, start-window order, once
per key), B3 / B4 / B5 use, and snapshot replay of a mock run from its own copy of the sheets file. Offline; the tests
build their own sheets file from data/interim/sheets (the live prompts/systems/confirmed_sheets.txt is not read)."""

import functools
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
USER_FIXTURE = HERE / "fixtures" / "fallback_user_lines.txt"
LIVE = Path(F.__file__).resolve().parents[1] / "prompts" / "systems" / F.SHEETS_NAME
RACE = "1-20261107-04"  # 1400 m, 9 runners
START = 10.0
OR = ["--backend", "openrouter", "--model", "openai/gpt-6.1-terra", "--provider-only", "openai",
      "--price-in", "2.5", "--price-out", "10"]


def real_card(race_key=RACE):
    return json.loads(json.dumps(_card(race_key)))  # a fresh copy


@functools.cache
def _card(race_key):
    r = run.racecard.load_race(race_key)
    return {"race_key": race_key, **{k: r[k] for k in ("distance_m", "going", "class")}, "runners": r["runners"]}


def race_view(card=None):
    card = card or real_card()
    names = {r["no"]: r["name"] for r in card["runners"]}
    return base.RaceView(race_key=RACE, card=card, card_text="\n".join(f"{n} | {nm}" for n, nm in names.items()),
                         start_offset_s=START, window=(7.5, None), field=tuple(names))


@pytest.fixture(scope="module")
def sheets_file(tmp_path_factory):
    """confirmed_sheets.txt built from the real sheets of RACE and one other race."""
    d = tmp_path_factory.mktemp("sheets")
    for rk in (RACE, "1-20261101-01"):
        shutil.copy(F.SHEETS_DIR / f"{rk}.json", d / f"{rk}.json")
    out = d / F.SHEETS_NAME
    F.build_sheets(d, out)
    return out


@pytest.fixture
def with_sheets(monkeypatch, sheets_file):
    monkeypatch.setattr(F, "SHEETS_FILE", sheets_file)
    return sheets_file


def sheet(sheets_file, race_key=RACE):
    return F.sheet_for(F.load_sheets(sheets_file), race_key)


def raw_sheet(race_key=RACE):
    return json.loads((F.SHEETS_DIR / f"{race_key}.json").read_text())


# ---------------------------------------------------------------- builder and loader
def test_build_keeps_usable_facts_with_the_sheet_sha256(tmp_path, sheets_file):
    s = F.load_sheets(sheets_file)
    assert sorted(s["races"]) == ["1-20261101-01", RACE] and s["file"] == F.SHEETS_NAME
    for rk, r in s["races"].items():
        raw = (F.SHEETS_DIR / f"{rk}.json").read_bytes()
        facts = [f for f in json.loads(raw)["facts"] if f["usable"]]
        assert r["sheet_sha256"] == F.hashlib.sha256(raw).hexdigest() and r["n_facts"] == len(json.loads(raw)["facts"])
        assert [(f["key"], f["text"]) for f in r["facts"]] == [(f["key"], f["text"]) for f in facts]
    again = tmp_path / "again.txt"
    F.build_sheets(sheets_file.parent, again)
    assert again.read_bytes() == sheets_file.read_bytes()  # deterministic bytes


def test_all_sheets_build_and_the_live_file_is_current(tmp_path):
    out = tmp_path / F.SHEETS_NAME
    n = F.build_sheets(F.SHEETS_DIR, out)
    assert len(n) == 52 and sum(n.values()) == 3283  # notes/confirmed_info_spec.md section 7
    if LIVE.is_file():  # prompts/systems/confirmed_sheets.txt matches data/interim/sheets
        assert LIVE.read_bytes() == out.read_bytes()


@pytest.mark.parametrize("bad,msg", [
    ({"type": "owner"}, "bad or repeated"), ({"text": " "}, "bad or repeated"), ({"type": "horse", "number": None},
                                                                                   "bad or repeated"),
    ({"key": "race:runners"}, "bad or repeated"),  # repeats the first fact's key
])
def test_loader_rejects_bad_facts(tmp_path, sheets_file, bad, msg):
    data = json.loads(sheets_file.read_text())
    data["races"][RACE]["facts"][3].update(bad)
    p = tmp_path / "s.txt"
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=msg):
        F.load_sheets(p)


def test_builder_rejects_a_misnamed_sheet(tmp_path):
    shutil.copy(F.SHEETS_DIR / f"{RACE}.json", tmp_path / "1-20261107-05.json")
    with pytest.raises(ValueError, match="does not match"):
        F.build_sheets(tmp_path, tmp_path / "out.txt")
    assert F.load_sheets(tmp_path / "absent.txt") is None and F.sheet_for(None, RACE) is None


# ---------------------------------------------------------------- inventory
def test_card_lines_that_duplicate_a_sheet_fact_are_dropped(sheets_file):
    card = {**real_card(), "runners": [{**r, "jockey": "X", "gear": "B+"} for r in real_card()["runners"]]}
    plain = F.Inventory(card)
    inv = F.Inventory(card, sheet=sheet(sheets_file))
    cards = [x["id"] for x in inv.lines if x["source"] == "card"]
    unusable = {f["id"] for f in raw_sheet()["facts"] if not f["usable"]}  # over the 3.0 s cap: not in the file
    kept_jockey = sorted(f"runner:{i.split('.')[1]}:jockey" for i in unusable if i.endswith(".jockey"))
    assert kept_jockey and sorted(x for x in cards if not x.endswith(":gear")) == kept_jockey
    assert [x for x in cards if x.endswith(":gear")] == [x["id"] for x in plain.lines if x["id"].endswith(":gear")]
    one = {"sheet_sha256": "x", "facts": [f for f in sheet(sheets_file)["facts"] if f["id"] == "race.track"]}
    left = [x["id"] for x in F.Inventory(real_card(), sheet=one).lines if x["source"] == "card"]
    assert "race:going" not in left and "race:field" in left and "race:class" in left


def test_tier_order_user_then_sheet_then_card(sheets_file):
    user = F.user_lines_for(F.load_user_file(USER_FIXTURE), RACE)
    card = {**real_card(), "runners": [{**r, "gear": "B+"} for r in real_card()["runners"]]}
    inv = F.Inventory(card, user_lines=user, sheet=sheet(sheets_file))
    got = [x["source"] + ":" + x["id"].split(":", 1)[1] for x in iter(lambda: inv.next(phase="turn"), None)]
    n_sheet = len(F.sheet_lines(sheet(sheets_file)))
    assert got[:4] == ["user:t01", "user:t02", "user:a01", "user:a02"]
    sources = [g.split(":")[0] for g in got]
    n_race = len([x for x in F.sheet_lines(sheet(sheets_file)) if x["level"] == "race"])
    assert n_race == 6 and sources[4:4 + n_race] == ["sheet"] * n_race  # race-level lines (no runner confirmed)
    assert len(got) == 4 + n_race  # participant lines (sheet and card gear lines) need a confirmed runner
    inv = F.Inventory(card, user_lines=user, sheet=sheet(sheets_file))
    got = [x["id"] for x in iter(lambda: inv.next(phase="turn", confirmed=[5]), None)]
    assert got[-1] == "runner:5:gear" and not any(x.startswith("runner:") for x in got[:-1])  # card after sheet


def test_with_a_sheet_card_runner_lines_need_a_confirmed_runner(sheets_file):
    unusable = sorted(f["id"] for f in raw_sheet()["facts"] if not f["usable"] and f["id"].endswith(".jockey"))
    n = int(unusable[0].split(".")[1])  # this runner's jockey line is too long for the sheet: the card line stays
    card = {**real_card(), "runners": [{**r, "jockey": "Kim"} for r in real_card()["runners"]]}
    inv = F.Inventory(card, sheet=sheet(sheets_file))
    assert f"runner:{n}:jockey" in [x["id"] for x in inv.lines]
    assert f"runner:{n}:jockey" not in [x["id"] for x in iter(lambda: inv.next(phase="mid"), None)]
    inv = F.Inventory(card, sheet=sheet(sheets_file))
    got = [x["id"] for x in iter(lambda: inv.next(phase="mid", confirmed=[n]), None)]
    assert got[-1] == f"runner:{n}:jockey" and all(x.startswith("sheet:") for x in got[:-1])
    plain = F.Inventory(real_card())  # without a sheet nothing changes: card runner lines need no confirmation
    assert any(x["about"] for x in iter(lambda: plain.next(phase="mid"), None))


def test_start_window_order_and_once_per_key(sheets_file):
    inv = F.Inventory(real_card(), sheet=sheet(sheets_file))
    got = [inv.next(phase="start", confirmed=[3])["key"] for _ in range(8)]
    assert got[:6] == ["race:runners", "race:distance", "race:class", "race:weather", "race:track", "race:meeting"]
    assert all(k.startswith("horse:") or k.startswith("trainer:") for k in got[6:])  # then runner 3's lines
    keys = [x["key"] for x in iter(lambda: inv.next(phase="start", confirmed=[3]), None)]
    assert len(set(got + keys)) == len(got + keys)  # never twice


def test_participant_lines_only_for_confirmed_runners(sheets_file):
    sh = sheet(sheets_file)
    inv = F.Inventory(real_card(), sheet=sh)
    about = {x["key"]: x["about"] for x in F.sheet_lines(sh)}
    got = [inv.next(phase="mid", confirmed=[5, 2])["key"] for _ in range(4)]
    assert [about[k] for k in got] == [[5]] * 4  # front first, all of 5's lines before 2's
    rest = list(iter(lambda: inv.next(phase="mid", confirmed=[5, 2]), None))
    part = [x for x in rest if x["level"] == "participant"]
    assert part and {tuple(x["about"]) for x in part} <= {(5,), (2,)}  # never another runner
    assert [x["level"] for x in rest] == ["participant"] * len(part) + ["race"] * (len(rest) - len(part))
    assert len(rest) - len(part) == 6  # rule 7.4 step 3: then the unspent race-level lines
    inv = F.Inventory(real_card(), sheet=sh)
    assert inv.next(phase="mid", confirmed=[])["level"] == "race"  # nobody confirmed: race-level lines
    for phase in (F.PRE, F.FINISH, "post", "any"):  # sheet lines count as any
        assert F.Inventory(real_card(), sheet=sh).next(phase=phase)["source"] == "sheet"


def test_word_cap_and_missing_phase_with_a_sheet(sheets_file):
    inv = F.Inventory(real_card(), sheet=sheet(sheets_file))
    x = inv.next(max_words=4)  # phase None with a sheet = any
    assert x["key"] == "race:weather" and len(x["text"].split()) <= 4


def test_sheet_lines_make_no_checkable_claims(sheets_file):
    names = {r["no"]: r["name"] for r in real_card()["runners"]}
    for x in F.sheet_lines(sheet(sheets_file)):
        claims = V.extract_line(RACE, names, x["text"], 30.0)
        assert {c["predicate"] for c in claims} <= set(F.UNCHECKABLE), (x["text"], claims)


# ---------------------------------------------------------------- plugins
def row(t, order):
    return {"race_key": RACE, "t_video": t, "order": order, "finish_line": False}


def b3_job(system, n, feed=None):
    out, hist = [], []
    for k in range(n):
        a, b = START - 5.0 + 2.5 * k, START - 2.5 + 2.5 * k
        ctx = base.FakeCtx(race=race_view(), feed=(feed or {}).get(k, []), history=list(hist), t_dispatch=b, step=k,
                           n_step=k, window=(a, b))
        res = system.step(ctx)
        hist += [(b, ln.text, ln.kind) for ln in res.lines]
        out.append(res)
    return out


def test_confirmed_runners_are_a_fresh_confident_front_capped_at_three():
    rs = W.RaceState(real_card(), None)
    rs.advance([row(START + 12.0, [7, 3, 5, 1, None, 2])])
    assert rs.confirmed() == [7, 3, 5]  # the first CONFIRMED_TOP of the confident front
    rs.advance([])
    assert rs.confirmed() == []  # no reading in this step's feed: an older reading is not carried over
    rs.advance([row(START + 14.0, [None, 4, 2])])
    assert rs.confirmed() == []  # front box unidentified: nobody confirmed
    rs.advance([{**row(START + 16.0, [6, 9]), "units": [{"saddle_no": 6, "conf": 0.9}, {"saddle_no": 9, "conf": 0.3}]}])
    assert rs.confirmed() == [6]  # an unsure identity ends the confident front


def test_b3_sheet_lines_follow_a_fresh_confident_front(with_sheets):
    s = W.System({"policy": "prior", "colour_p": 1.0})
    assert s.prompt_files == W.WRITER_FILES + (F.SHEETS_NAME,)
    feed = {6: [row(START + 12.0, [7, 3, None, 1])], 7: [row(START + 14.5, [3, 7, 5, 1, 2])],
            10: [row(START + 21.0, [None, 4, 2])]}
    res = b3_job(s, 12, feed)
    sh = F.sheet_lines(sheet(with_sheets))
    about = {x["key"]: x["about"] for x in sh}
    keys = [r.meta.get("sheet_key") for r in res]
    assert all(r.meta["colour_id"] == (f"sheet:{k}" if k else r.meta["colour_id"]) for r, k in zip(res, keys))
    assert keys[:5] == ["race:runners", "race:distance", "race:class", "race:weather", "race:track"]  # pre / start
    assert keys[5] == "race:meeting"  # no reading yet: race-level
    assert about[keys[6]] == [7]  # fresh reading [7, 3, ?, 1]: front 7, 3
    assert about[keys[7]] == [3]  # fresh reading [3, 7, 5, 1, 2]: front capped at 3, 7, 5; 3 first
    assert keys[8] is None and keys[9] is None  # no fresh reading, race-level lines used up, card lines duplicates
    assert keys[10] is None  # fresh reading without a confident front
    m = res[0].meta["fallback"]
    assert m["sheet_sha256"] == sheet(with_sheets)["sheet_sha256"] and m["sheet_n"] == len(sh)
    assert m["provisional"] is False and "confirmed-information sheet" in m["status"]


def test_b3_user_lines_before_sheet_lines(with_sheets, monkeypatch):
    monkeypatch.setattr(F, "USER_LINES_FILE", USER_FIXTURE)
    s = W.System({"policy": "prior", "colour_p": 1.0})
    assert s.prompt_files == W.WRITER_FILES + (F.USER_LINES_NAME, F.SHEETS_NAME)
    ids = [r.meta["colour_id"] for r in b3_job(s, 6)]
    assert ids == ["user:a01", "user:s01", "user:s02", "user:a02", "sheet:race:runners", "user:e01"]


def b4_step(system, t, feed=()):
    bad = json.dumps({"commentary": "What a day for racing."})
    ctx = base.FakeCtx(race=race_view(), feed=list(feed), t_dispatch=t, step=0, n_step=0, window=(t - 2.5, t),
                       replies=[bad] * 3)
    return system.step(ctx)


def test_b4_state_template_first_then_sheet(with_sheets):
    res = b4_step(V.System(), START + 30.0)  # no reading: no template, nobody confirmed -> race-level sheet line
    assert res.meta["verifier"]["fallback_source"] == "inventory:sheet:race:runners"
    assert res.meta["sheet_key"] == "race:runners"
    res = b4_step(V.System(), START + 30.0, [row(START + 29.0, [3, 1, 2])])
    assert res.meta["verifier"]["fallback_source"] == "state_template" and "sheet_key" not in res.meta


class SlowCtx(base.FakeCtx):
    """FakeCtx whose calls report a latency (FakeCtx rounds report 0)."""

    def __init__(self, *a, latency_s=0.0, **k):
        super().__init__(*a, **k)
        self.latency_s = latency_s

    def call(self, *a, **k):
        res = super().call(*a, **k)
        res.latency_s = self.latency_s
        return res


def b5_step(system, t, history=(), latency_s=0.0):
    fr = [base.fake_frame(round(t - 2.5 + 0.5 * i, 3), tag=str(i)) for i in range(1, 6)]
    ctx = SlowCtx(race=race_view(), frames=fr, replies=['{"commentary": "x.", "confidence": 0.5}'], t_dispatch=t,
                  window=(t - 2.5, t), history=list(history), latency_s=latency_s)
    return ctx, system.step(ctx)


def test_b5_precommit_uses_race_level_sheet_lines_only(with_sheets):
    s = ag.System({"variant": "deadline"})
    assert s.prompt_files == ag.PROMPT_FILES + (F.SHEETS_NAME,)
    hist, pre = [], []
    for k in range(10):
        t = START + 20.0 + 2.5 * k
        ctx, out = b5_step(s, t, hist)
        if ctx.precommitted:
            hist.append((t, ctx.precommitted[0]["text"], "fallback"))  # as if spoken
            pre.append(out.meta.get("precommit_sheet_key"))
        assert "sheet_key" not in out.meta  # in time: the model line went out, not the precommitted one
    race_keys = [x["key"] for x in F.sheet_lines(sheet(with_sheets)) if x["level"] == "race"]
    assert pre[:len(race_keys)] == race_keys and all(k is None for k in pre[len(race_keys):])
    ctx, out = b5_step(ag.System({"variant": "deadline"}), START + 20.0, latency_s=5.0)  # deadline hit
    assert out.meta["deadline_hit"] and [x.kind for x in out.lines] == ["fallback"]
    assert out.meta["sheet_key"] == out.meta["precommit_sheet_key"] == "race:runners"  # spoken: sheet_key logged


def test_steps_open_no_file_with_sheets(with_sheets, monkeypatch):
    import builtins
    import os
    systems = [W.System({"policy": "prior", "colour_p": 1.0}), V.System(), ag.System({"variant": "deadline"})]
    real_card()  # the test's own card read happens before the spy
    opened = []
    for mod in (builtins, io, os):
        real = mod.open
        monkeypatch.setattr(mod, "open", lambda f, *a, _r=real, **k: opened.append(str(f)) or _r(f, *a, **k))
    monkeypatch.setattr(F, "SHEETS_FILE", Path("/nonexistent/confirmed_sheets.txt"))  # read at init only
    assert b3_job(systems[0], 3)[0].meta["sheet_key"] == "race:runners"
    assert b4_step(systems[1], START + 30.0).meta["sheet_key"] == "race:runners"
    ctx, out = b5_step(systems[2], START + 20.0, latency_s=5.0)
    assert out.meta["precommit_sheet_key"] == out.meta["sheet_key"] == "race:runners"
    assert opened == []


# ---------------------------------------------------------------- snapshot / replay
def _verify(rd):
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = run.main(["verify", str(rd), "--max-recut", "0"])
    rep = json.loads(buf.getvalue())
    return rc, rep, {c["check"]: c["status"] for c in rep["checks"]}


def test_mock_run_keeps_and_replays_its_own_sheets_file(tmp_path, sheets_file):
    run.repro.snapshot_code(tmp_path / "tree" / "commentary")
    (tmp_path / "tree" / "src").symlink_to(Path(run.__file__).resolve().parents[1] / "src")
    code = tmp_path / "tree" / "commentary"
    (code / "prompts" / "systems" / F.USER_LINES_NAME).unlink(missing_ok=True)
    shutil.copy(sheets_file, code / "prompts" / "systems" / F.SHEETS_NAME)
    rd = tmp_path / "run"
    p = subprocess.run([sys.executable, "-I", "-B", str(code / "run.py"), "run", str(rd), "--race", RACE, "--mock",
                        *OR, "--oracle-stream", "--jobs", "sys:writer_ungated:ticker,sys:verifier_gated:ticker"],
                       capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stderr[-2000:]
    snap = rd / "code" / "prompts" / "systems" / F.SHEETS_NAME
    assert snap.read_bytes() == sheets_file.read_bytes()
    cfg = json.loads((rd / "config.json").read_text())
    assert cfg["systems"]["sys:writer_ungated"]["prompt_sha256"][F.SHEETS_NAME] == F.load_sheets(sheets_file)["sha256"]
    calls = [json.loads(x) for x in (rd / "calls" / f"{RACE}.sys-writer_ungated.ticker.jsonl").read_text().splitlines()]
    keys = [c["meta"]["sheet_key"] for c in calls if "sheet_key" in c["meta"]]
    assert keys and len(keys) == len(set(keys))
    rc, rep, st = _verify(rd)
    assert rc == 0, [c for c in rep["checks"] if c["status"] not in ("pass", "skipped")]
    data = json.loads(snap.read_text())
    data["races"][RACE]["facts"] = data["races"][RACE]["facts"][1:]  # tampering with the snapshot copy
    snap.write_text(json.dumps(data))
    rc, rep, st = _verify(rd)
    name = f"{RACE}.sys-writer_ungated.ticker: steps replayed from the code snapshot give the logged requests, crops " \
           "and lines"
    assert rc == 1 and st[name] == "fail"


# ---------------------------------------------------------------- request max_tokens and finish_reason "length"
class LengthCtx(base.FakeCtx):
    """FakeCtx whose replies stop at max_tokens (finish_reason length)."""

    def call(self, *a, **k):
        res = super().call(*a, **k)
        for r in res.rounds:
            r["finish_reason"] = "length"
        return res


def test_b3_b4_b5_send_request_max_tokens_and_count_length_stops():
    bad = json.dumps({"commentary": "What a day for racing."})
    feed = [row(START + 29.0, [3, 1, 2])]
    b3 = W.System({"policy": "always"})
    ctx = LengthCtx(race=race_view(), feed=feed, t_dispatch=START + 30.0, window=(START + 27.5, START + 30.0),
                    replies=[bad])
    out = b3.step(ctx)
    assert [r["max_tokens"] for r in ctx.requests] == [1024] and out.meta["request_max_tokens"] == 1024
    assert out.meta["length_rounds"] == 1 and out.meta["length_rounds_total"] == 1
    ctx = LengthCtx(race=race_view(), t_dispatch=START + 32.5, window=(START + 30.0, START + 32.5), step=1,
                    n_step=1, replies=[bad])
    assert b3.step(ctx).meta["length_rounds_total"] == 2  # running count over the job
    b4 = V.System()
    ctx = LengthCtx(race=race_view(), feed=feed, t_dispatch=START + 30.0, window=(START + 27.5, START + 30.0),
                    replies=[bad] * 3)
    out = b4.step(ctx)
    assert [r["max_tokens"] for r in ctx.requests] == [1024] * 3 and out.meta["length_rounds"] == 3  # writer + retries
    b5 = ag.System({"variant": "deadline"})
    fr = [base.fake_frame(START + 29.0 + 0.2 * i, tag=str(i)) for i in range(5)]
    ctx = LengthCtx(race=race_view(), frames=fr, t_dispatch=START + 30.0, window=(START + 27.5, START + 30.0),
                    replies=['{"commentary": "x.", "confidence": 0.5}'])
    out = b5.step(ctx)
    assert [r["max_tokens"] for r in ctx.requests] == [1024] and out.meta["length_rounds"] == 1
    assert out.meta["request_max_tokens"] == 1024 and out.meta["length_rounds_total"] == 1


def test_request_max_tokens_option():
    for cls in (W.System, V.System, ag.System):
        assert cls().params["request_max_tokens"] == 1024 and cls({"request_max_tokens": None})
        with pytest.raises(ValueError):
            cls({"request_max_tokens": 0})
    ctx = base.FakeCtx(race=race_view(), t_dispatch=START + 30.0, window=(START + 27.5, START + 30.0),
                       replies=[json.dumps({"commentary": "x"})])
    W.System({"policy": "always", "request_max_tokens": None}).step(ctx)
    assert ctx.requests[0]["max_tokens"] is None  # null: the backend default, as before 2026-11-28
