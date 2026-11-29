"""team_model/identifier: race cards, the masking launcher and the race loop, tested with a fake live_run.py (never the
teammate's code) on synthetic frames and videos.
Run: uv run python -I -B team_model/tests/test_identifier_runner.py"""

import contextlib
import csv
import fcntl
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
IDENT = ROOT / "team_model" / "identifier"
sys.path.insert(0, str(IDENT))
import make_cards as MC  # noqa: E402
import masked_live_run as ML  # noqa: E402
import run_races as RR  # noqa: E402

BAND = ML.ticker_band()
X0, Y0, X1, Y1 = BAND
TIMER = (70, 930, 360, 1055)  # the race clock live_run.py reads (identify_l1.py TIMER)
RACES = ("1-20261101-01", "1-20261101-02")

FAKE_LIVE = '''"""Fake live_run.py: decodes like the real one (read() warm-up, set(0), then a loop) and writes live.json.
Odd race numbers: a clock and one event per frame plus the finish; even ones: no clock, no events.
Markers in the out dir: SLEEP (hang), FAIL (exit 5), FAIL_ONCE (exit 5 once). RT/identifier/LEAK names a field that
changes when the ticker band is visible (a model that reads the band)."""
import argparse, json, os, sys, time
from pathlib import Path
import cv2

HERE = Path(__file__).resolve().parent
X0, Y0, X1, Y1 = {band}
ap = argparse.ArgumentParser()
for f in ("--video", "--racecard", "--out-dir"):
    ap.add_argument(f, required=True)
ap.add_argument("--no-wait", action="store_true")
ap.add_argument("--no-video", action="store_true")
a = ap.parse_args()
card = json.loads(Path(a.racecard).read_text())
out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
if (out / "SLEEP").exists():
    time.sleep(60)
if (out / "FAIL").exists():
    sys.exit(5)
if (out / "FAIL_ONCE").exists():
    (out / "FAIL_ONCE").unlink()
    sys.exit(5)
leak = (HERE / "LEAK").read_text().strip() if (HERE / "LEAK").exists() else ""
has_clock = card["race"] % 2 == 1
cap = cv2.VideoCapture(a.video)
assert (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) == (1920, 1080)
ok, first = cap.read()
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
events, band, above, frames = [], [], [], 0
while True:
    if frames == 0:
        ok = cap.grab()
        ok, bgr = cap.retrieve() if ok else (False, None)
    else:
        ok, bgr = cap.read()
    if not ok:
        break
    frames += 1
    b = int(bgr[Y0:Y1, X0:X1].max())
    band.append(b)
    above.append(int(bgr[Y0 - 20:Y0, X0:X1].min()))
    if not has_clock:
        continue
    e = {{"kind": "point", "video_time": round(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000, 3), "said_order": [[3], [5]],
         "statements": [3, 5], "leader": 3, "group5": [{{"number": 3, "gap_m": 0.0}}, {{"number": 5, "gap_m": 1.0}}],
         "line": "선두는 3번."}}
    if b and leak == "statements":
        e["statements"] = [3, 5, 7]
    if b and leak == "group5":
        e["group5"] = e["group5"] + [{{"number": 7, "gap_m": 2.0}}]
    if b and leak == "line":
        e["line"] = "선두는 7번."
    events.append(e)
cap.release()
if has_clock:
    events.append({{"kind": "finish", "video_time": 0.5, "winner": 7 if leak == "winner" and band[-1] else 3,
                   "line": "결승선 통과!"}})
clock = {{"start": 0.1, "finish": 0.4}} if has_clock else {{"start": None, "finish": None}}
(out / "live.json").write_text(json.dumps({{"racecard": card, "clock": clock, "frames_read": frames, "events": events,
    "probe": {{"band_max": band, "above_band_min": above, "first_band_max": int(first[Y0:Y1, X0:X1].max()),
              "torch_home": os.environ.get("TORCH_HOME"), "rt_on_path": str(HERE) in sys.path}}}}, ensure_ascii=False))
print("fake live_run read", frames, "frames")
'''.format(band=BAND)


def call(fn, argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        rc = fn(argv)
    return rc, out.getvalue()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frame(value=200):
    return np.full((1080, 1920, 3), value, np.uint8)


def write_video(path, shift=0, n=5):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (1920, 1080))
    assert w.isOpened(), "OpenCV cannot write MJPG"
    for i in range(n):
        f = frame(120)
        f[Y0:Y1, X0:X1] = 255
        f[100:200, 100 * (i + shift):100 * (i + shift) + 50] = 30
        w.write(f)
    w.release()


def fake_runtime(d, leak=""):
    rt = Path(d)
    (rt / "identifier").mkdir(parents=True)
    (rt / "model_cache" / "hub").mkdir(parents=True)
    (rt / "identifier" / "live_run.py").write_text(FAKE_LIVE, encoding="utf-8")
    (rt / "model_cache" / "hub" / "w.pth").write_bytes(b"weights")
    names = ["identifier/live_run.py", "model_cache/hub/w.pth"]
    (rt / "SHA256SUMS").write_text("".join(f"{sha(rt / n)}  {n}\n" for n in names))
    if leak:
        (rt / "identifier" / "LEAK").write_text(leak)
    return rt


def read_tsv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_tsv(path, rows):
    path.write_text("race_key\tmp4\tmp4_sha256\n" + "".join(f"{k}\t{m}\t{h}\n" for k, m, h in rows))


class FakeCapture:
    """Stands in for cv2.VideoCapture: read, grab/retrieve, get, set, release over a list of frames."""

    def __init__(self, frames):
        self.frames, self.i, self.pending, self.props, self.released = list(frames), 0, None, {}, False

    def read(self, image=None):
        if self.i >= len(self.frames):
            return False, None
        self.i += 1
        return True, self.frames[self.i - 1]

    def grab(self):
        self.pending = self.i if self.i < len(self.frames) else None
        self.i += self.pending is not None
        return self.pending is not None

    def retrieve(self, image=None, flag=0):
        return (True, self.frames[self.pending]) if self.pending is not None else (False, None)

    def get(self, prop):
        return {cv2.CAP_PROP_FRAME_WIDTH: 1920.0, cv2.CAP_PROP_FRAME_HEIGHT: 1080.0}.get(prop, 0.0)

    def set(self, prop, value):
        self.props[prop] = value
        return True

    def release(self):
        self.released = True


class TestCards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name) / "cards"
        rc, cls.log = call(MC.main, ["--out", str(cls.out)])
        assert rc == 0, cls.log
        cls.races = {r.race_key: r for r in MC.load_races("eval")}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_one_card_per_eval_race_in_the_teammate_format(self):
        self.assertEqual(len(self.races), 52)
        self.assertEqual(sorted(p.stem for p in self.out.glob("*.json")), sorted(self.races))
        for k, race in self.races.items():
            raw = (self.out / f"{k}.json").read_bytes()
            raw.decode("ascii")  # escapes only: any locale reads it
            c = json.loads(raw)
            self.assertEqual(list(c), ["date", "place", "race", "distance", "runners"], k)
            self.assertEqual(c["place"], "서울")
            self.assertEqual((c["date"], c["race"], c["distance"]),
                             (f"{k[2:6]}-{k[6:8]}-{k[8:10]}", int(k.split("-")[2]), race.distance_m))
            want = [(r.chulNo, MC.title(r.hrNameEn)) for r in race.card(odds=False).runners]
            self.assertEqual([(r["number"], r["name"]) for r in c["runners"]], want)
            self.assertTrue(all(list(r) == ["number", "name"] for r in c["runners"]))
            nums = [r["number"] for r in c["runners"]]
            self.assertEqual(nums, sorted(set(nums)))
            self.assertIsNone(RR.card_problem(self.out / f"{k}.json", k))

    def test_saddle_order_not_finish_order(self):
        with open(ROOT / "data/release/onair-v1/labels/runners.csv", newline="", encoding="utf-8") as f:
            file_order = {}
            for r in csv.DictReader(f):
                file_order.setdefault(r["race_key"], []).append(int(r["chulNo"]))
        differs = [k for k in self.races if file_order[k] != sorted(file_order[k])]
        self.assertGreater(len(differs), 40)  # runners.csv rows are in finish order
        for k in differs:
            nums = [r["number"] for r in json.loads((self.out / f"{k}.json").read_text())["runners"]]
            self.assertEqual(nums, sorted(file_order[k]))

    def test_races_tsv_and_sums(self):
        man = {m["race_key"]: m for m in MC.load_manifest()["races"]}
        rows = RR.read_races(self.out / "races.tsv")
        self.assertEqual([r["race_key"] for r in rows], [r.race_key for r in MC.load_races("eval")])
        for r in rows:
            self.assertEqual(r["mp4"], Path(man[r["race_key"]]["mp4"]).name)
            self.assertEqual(r["mp4_sha256"], man[r["race_key"]]["mp4_sha256"])
        sums = [line.split("  ") for line in (self.out / "SHA256SUMS").read_text().splitlines()]
        self.assertEqual(len(sums), 53)
        self.assertTrue(all(sha(self.out / n) == h for h, n in sums))

    def test_title_case(self):
        self.assertEqual([MC.title(n) for n in ("BOSTON HARBOR", "K-QUEEN", "MR.CARA", "STAR A.I", "DON'T  STOP")],
                         ["Boston Harbor", "K-Queen", "Mr.Cara", "Star A.I", "Don't Stop"])

    def test_refuses_excluded_and_unknown_races(self):
        for keys, needle in (("1-20261108-03", "excluded"), ("1-20991231-01", "not an eval race"),
                             (f"{RACES[0]},{RACES[0]}", "duplicate")):
            with tempfile.TemporaryDirectory() as d:
                rc, log = call(MC.main, ["--out", f"{d}/o", "--races", keys])
                self.assertEqual(rc, 1, log)
                self.assertIn(needle, log)
                self.assertFalse(Path(d, "o").exists())

    def test_subset_and_check_videos(self):
        race = self.races[RACES[0]]
        if not race.video_path.is_file():
            self.skipTest(f"no {race.video_path} (set ONAIR_VIDEO_DIR)")
        with tempfile.TemporaryDirectory() as d:
            rc, log = call(MC.main, ["--out", d, "--races", RACES[0], "--check-videos"])
            self.assertEqual(rc, 0, log)
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), ["1-20261101-01.json", "SHA256SUMS", "races.tsv"])


class TestBand(unittest.TestCase):
    def test_single_source(self):
        spec = importlib.util.spec_from_file_location("onair_video", ROOT / "commentary" / "video.py")
        video = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(video)
        self.assertEqual(BAND, tuple(video.TICKER_BAND))
        literal = re.compile(r"\b{}\s*,\s*{}\s*,\s*{}\s*,\s*{}\b".format(*BAND))
        for p in IDENT.glob("*.py"):
            self.assertNotRegex(p.read_text(encoding="utf-8"), literal, p)  # read from commentary/video.py, not copied

    def test_bad_band_source_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            for text in ("X = 1\n", "TICKER_BAND = (0, 0, 5000, 10)\n", "TICKER_BAND = (5, 5, 1.5, 9)\n"):
                Path(d, "video.py").write_text(text)
                with self.assertRaises(ValueError):
                    ML.ticker_band(Path(d, "video.py"))

    def test_band_misses_the_race_clock(self):
        self.assertLess(TIMER[2], X0)  # the clock live_run.py reads lies left of the band
        self.assertGreaterEqual(Y0, 930)  # inside the identifier's own bottom mask (identify.py MASKS sep06)


class TestCapturePatch(unittest.TestCase):
    def setUp(self):
        self.stats = {"frames_decoded": 0, "frames_masked": 0}

    def check_masked(self, f):
        self.assertEqual(int(f[Y0:Y1, X0:X1].max()), 0)
        outside = f.copy()
        outside[Y0:Y1, X0:X1] = 200
        self.assertTrue((outside == 200).all())  # nothing else touched, [x0, x1) x [y0, y1) half-open
        self.assertTrue((f[TIMER[1]:TIMER[3], TIMER[0]:TIMER[2]] == 200).all())

    def test_read_and_retrieve_are_masked(self):
        frames = [frame(), frame(), frame()]
        cap = ML.masked_capture(FakeCapture, BAND, self.stats)(frames)
        ok, f = cap.read()
        self.assertTrue(ok)
        self.check_masked(f)
        self.assertTrue(cap.grab())  # grab returns no pixels
        ok, f = cap.retrieve()
        self.check_masked(f)
        ok, f = cap.read()
        self.check_masked(f)
        self.assertEqual(cap.read(), (False, None))
        self.assertEqual(self.stats, {"frames_decoded": 3, "frames_masked": 3})

    def test_read_only_frame_is_copied(self):
        src = frame()
        src.setflags(write=False)
        ok, f = ML.masked_capture(FakeCapture, BAND, self.stats)([src]).read()
        self.check_masked(f)
        self.assertTrue((src == 200).all())

    def test_other_methods_pass_through(self):
        cap = ML.masked_capture(FakeCapture, BAND, self.stats)([frame()])
        self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), 1920)
        self.assertTrue(cap.set(cv2.CAP_PROP_POS_FRAMES, 0))
        self.assertEqual(cap._cap.props, {cv2.CAP_PROP_POS_FRAMES: 0})
        cap.release()
        self.assertTrue(cap._cap.released)

    def test_wrong_size_is_refused(self):
        cap = ML.masked_capture(FakeCapture, BAND, self.stats)([np.zeros((720, 1280, 3), np.uint8)])
        with self.assertRaises(ValueError):
            cap.read()

    def test_ticker_condition_leaves_frames_alone(self):
        ok, f = ML.masked_capture(FakeCapture, BAND, self.stats, apply=False)([frame()]).read()
        self.assertTrue((f == 200).all())
        self.assertEqual(self.stats, {"frames_decoded": 1, "frames_masked": 0})

    def test_launcher_patches_cv2_before_running_live_run(self):
        script = ("import json, os, sys\nfrom pathlib import Path\nimport cv2\n"
                  "out = Path(sys.argv[sys.argv.index('--out-dir') + 1])\nout.mkdir()\n"
                  "ok, f = cv2.VideoCapture('race.mp4').read()\n"
                  f"(out / 'probe.json').write_text(json.dumps({{'band_max': int(f[{Y0}:{Y1}, {X0}:{X1}].max()), "
                  "'argv0': sys.argv[0], 'torch_home': os.environ['TORCH_HOME'], 'path0': sys.path[0]}))\n")
        fake_cv2 = types.ModuleType("cv2")
        fake_cv2.VideoCapture = lambda path: FakeCapture([frame()])
        saved = sys.modules.get("cv2"), list(sys.argv), list(sys.path), os.environ.get("TORCH_HOME")
        with tempfile.TemporaryDirectory() as d:
            rt, out = Path(d).resolve() / "rt", Path(d).resolve() / "out"
            (rt / "identifier").mkdir(parents=True)
            (rt / "identifier" / "live_run.py").write_text(script)
            sys.modules["cv2"] = fake_cv2
            try:
                rc = ML.main(["--runtime", str(rt), "--condition", "masked", "--", "--out-dir", str(out), "--no-video"])
            finally:
                sys.modules["cv2"], sys.argv[:], sys.path[:] = saved[0], saved[1], saved[2]
                os.environ.pop("TORCH_HOME", None) if saved[3] is None else os.environ.update(TORCH_HOME=saved[3])
            self.assertEqual(rc, 0)
            probe = json.loads((out / "probe.json").read_text())
            self.assertEqual(probe, {"band_max": 0, "argv0": str(rt / "identifier" / "live_run.py"),
                                     "torch_home": str(rt / "model_cache"), "path0": str(rt / "identifier")})
            mask = json.loads((out / "mask.json").read_text())
            self.assertEqual((mask["condition"], mask["band_xyxy"], mask["frames_decoded"], mask["frames_masked"]),
                             ("masked", list(BAND), 1, 1))
            self.assertEqual(sorted(p.name for p in rt.rglob("*")), ["identifier", "live_run.py"])  # RT untouched


class TestRunRaces(unittest.TestCase):
    """run_races.py end to end: real OpenCV decoding of synthetic 1080p videos, the fake live_run.py in subprocesses."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name).resolve()
        cls.rt = fake_runtime(d / "rt")
        cls.videos, cls.cards = d / "videos", d / "cards"
        cls.videos.mkdir()
        rc, log = call(MC.main, ["--out", str(cls.cards), "--races", ",".join(RACES)])
        assert rc == 0, log
        for i, k in enumerate(RACES):
            write_video(cls.videos / f"v{i}.avi", shift=i)
        cls.tsv = d / "races.tsv"
        write_tsv(cls.tsv, [(k, f"v{i}.avi", sha(cls.videos / f"v{i}.avi")) for i, k in enumerate(RACES)])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def args(self, out, *more, rt=None, cards=None, tsv=None, videos=None):
        return ["--runtime", str(rt or self.rt), "--videos", str(videos or self.videos), "--cards",
                str(cards or self.cards), "--races-file", str(tsv or self.tsv), "--out", str(out), "--no-wait", *more]

    def one_race_tsv(self, d, i, videos=None):
        p = Path(d) / f"race{i}.tsv"
        write_tsv(p, [(RACES[i], f"v{i}.avi", sha((videos or self.videos) / f"v{i}.avi"))])
        return p

    def test_masked_loop_outputs_and_resume(self):
        before = sorted(self.rt.rglob("*"))
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "run"
            rc, log = call(RR.main, self.args(out))
            self.assertEqual(rc, 0, log)
            for i, k in enumerate(RACES):
                rd = out / k
                self.assertEqual(sorted(p.name for p in rd.iterdir()),
                                 ["DONE", "command.txt", "live.json", "mask.json", "run.log"])
                live, mask = json.loads((rd / "live.json").read_text()), json.loads((rd / "mask.json").read_text())
                probe = live["probe"]
                self.assertEqual(live["frames_read"], 5)
                self.assertEqual(probe["band_max"], [0] * 5)
                self.assertEqual(probe["first_band_max"], 0)  # the warm-up read is masked too
                self.assertTrue(all(v > 60 for v in probe["above_band_min"]))
                self.assertEqual((probe["torch_home"], probe["rt_on_path"]), (str(self.rt / "model_cache"), True))
                self.assertEqual((mask["condition"], mask["frames_decoded"], mask["frames_masked"]), ("masked", 6, 6))
                cmd = (rd / "command.txt").read_text()
                for s in ("masked_live_run.py", "--condition masked", "--no-video", "--no-wait", f"v{i}.avi",
                          f"{k}.json", "repo git commit:", "attempt: 1"):
                    self.assertIn(s, cmd)
                self.assertIn("fake live_run read 5 frames", (rd / "run.log").read_text())
            # a race without a clock stays DONE and is flagged
            status = read_tsv(out / "status.tsv")
            self.assertEqual(list(status[0]), ["race_key", "exit_code", "seconds", "attempts", "flags", "note"])
            self.assertEqual([(r["race_key"], r["exit_code"], r["attempts"], r["flags"], r["note"]) for r in status], [
                (RACES[0], "0", "1", "", "6 events, clock start 0.1 finish 0.4"),
                (RACES[1], "0", "1", "no_clock,no_finish,0_events", "0 events, clock start None finish None")])
            self.assertIn(f"flags over 2 DONE races: no_clock 1 ({RACES[1]}); no_finish 1 ({RACES[1]}); "
                          f"0_events 1 ({RACES[1]})", log)
            env = (out / "env.txt").read_text()
            for s in ("python (--python", "torch:", "repo git commit:", f"RT/SHA256SUMS sha256: {sha(self.rt / 'SHA256SUMS')}",
                      "--- nvidia-smi ---", "--- pip freeze ---", "numpy=="):
                self.assertIn(s, env)
            man = json.loads((out / "run_manifest.json").read_text())
            self.assertEqual((man["condition"], man["no_wait"], man["races"]), ("masked", True, list(RACES)))
            self.assertEqual(man["cards_sha256"], {k: sha(self.cards / f"{k}.json") for k in RACES})
            self.assertEqual(man["videos_sha256"], {f"v{i}.avi": sha(self.videos / f"v{i}.avi") for i in range(2)})
            self.assertEqual(set(man["runtime_sha256"]), {"SHA256SUMS", "identifier/live_run.py", "model_cache/hub/w.pth"})
            self.assertEqual(set(man["launcher_sha256"]), {"team_model/identifier/masked_live_run.py", "commentary/video.py"})
            self.assertEqual(man["ticker_band_xyxy"], list(BAND))
            self.assertEqual(man["python"], sys.executable)
            self.assertRegex(man["python_env_sha256"], r"^[0-9a-f]{64}$")
            stamp = (out / RACES[0] / "run.log").stat().st_mtime_ns
            rc, log = call(RR.main, self.args(out))  # resume: both DONE
            self.assertEqual(rc, 0, log)
            self.assertEqual(log.count("DONE, skipped"), 2)
            self.assertEqual((out / RACES[0] / "run.log").stat().st_mtime_ns, stamp)
            self.assertEqual(len(json.loads((out / "run_manifest.json").read_text())["invocations"]), 2)
            self.assertEqual(env.count("=== run_races.py"), 1)
            self.assertEqual((out / "env.txt").read_text().count("=== run_races.py"), 2)
            for more, needle in ((["--condition", "ticker"], "condition differs"),
                                 (["--python", sys.executable + "-other"], "python differs")):
                rc, log = call(RR.main, self.args(out, *more))
                self.assertEqual(rc, 2, log)
                self.assertIn(needle, log)
            self.assertEqual((out / "env.txt").read_text().count("=== run_races.py"), 2)  # refused: no env section
        self.assertEqual(sorted(self.rt.rglob("*")), before)  # no file written into RT (no __pycache__ either)

    def test_one_race_per_call_into_one_out(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "run"
            for i in (0, 1, 0):
                rc, log = call(RR.main, self.args(out, tsv=self.one_race_tsv(d, i)))
                self.assertEqual(rc, 0, log)
            self.assertIn("DONE, skipped", log)
            man = json.loads((out / "run_manifest.json").read_text())
            self.assertEqual(man["races"], list(RACES))
            self.assertEqual(set(man["cards_sha256"]), set(RACES))
            self.assertEqual(set(man["videos_sha256"]), {"v0.avi", "v1.avi"})
            self.assertEqual(len(man["invocations"]), 3)
            self.assertEqual([(r["race_key"], r["exit_code"]) for r in read_tsv(out / "status.tsv")],
                             [(RACES[0], "0"), (RACES[1], "0")])
            self.assertTrue(all((out / k / "DONE").exists() for k in RACES))

    def test_resume_with_a_changed_card_or_video_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            cards, videos = d / "cards", d / "videos"
            shutil.copytree(self.cards, cards)
            shutil.copytree(self.videos, videos)
            out = d / "run"
            rc, log = call(RR.main, self.args(out, cards=cards, videos=videos))
            self.assertEqual(rc, 0, log)
            c = json.loads((cards / f"{RACES[0]}.json").read_text())
            c["runners"][0]["name"] = "Another Name"
            (cards / f"{RACES[0]}.json").write_text(json.dumps(c))
            rc, log = call(RR.main, self.args(out, cards=cards, videos=videos, tsv=self.one_race_tsv(d, 0, videos)))
            self.assertEqual(rc, 2, log)
            self.assertIn(f"cards_sha256 {RACES[0]} differs from the existing run", log)
            write_video(videos / "v1.avi", shift=3)
            rc, log = call(RR.main, self.args(out, cards=cards, videos=videos, tsv=self.one_race_tsv(d, 1, videos)))
            self.assertEqual(rc, 2, log)
            self.assertIn("videos_sha256 v1.avi differs from the existing run", log)
            self.assertEqual((out / "env.txt").read_text().count("=== run_races.py"), 1)

    def test_lock_refuses_a_second_runner(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "run"
            out.mkdir()
            with open(out / ".run_races.lock", "a") as held:
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
                rc, log = call(RR.main, self.args(out, "--limit", "1"))
                self.assertEqual(rc, 2, log)
                self.assertIn("another run_races.py holds", log)
                self.assertEqual(os.listdir(out), [".run_races.lock"])
            rc, log = call(RR.main, self.args(out, "--limit", "1"))  # released
            self.assertEqual(rc, 0, log)

    def test_ticker_condition_and_limit(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "run"
            rc, log = call(RR.main, self.args(out, "--condition", "ticker", "--limit", "1"))
            self.assertEqual(rc, 0, log)
            self.assertEqual(sorted(p.name for p in out.iterdir() if p.is_dir()), [RACES[0]])
            probe = json.loads((out / RACES[0] / "live.json").read_text())["probe"]
            self.assertTrue(all(v > 200 for v in probe["band_max"]))
            mask = json.loads((out / RACES[0] / "mask.json").read_text())
            self.assertEqual((mask["condition"], mask["frames_masked"]), ("ticker", 0))

    def test_failed_and_timed_out_races_exit_nonzero(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "run"
            for k, marker in zip(RACES, ("FAIL", "SLEEP")):
                (out / k).mkdir(parents=True)
                (out / k / marker).write_text("")
            rc, log = call(RR.main, self.args(out, "--timeout-s", "3"))
            self.assertEqual(rc, 1, log)
            status = {r["race_key"]: r for r in read_tsv(out / "status.tsv")}
            self.assertEqual([(status[k]["exit_code"], status[k]["attempts"]) for k in RACES], [("5", "1"), ("124", "1")])
            self.assertIn("timeout after 3 s", status[RACES[1]]["note"])
            self.assertFalse(any((out / k / "DONE").exists() for k in RACES))
            self.assertIn("[run_races] live_run exited 5", (out / RACES[0] / "run.log").read_text())

    def test_rerun_of_a_failed_race_keeps_the_earlier_attempt(self):
        with tempfile.TemporaryDirectory() as d:
            out, rd = Path(d) / "run", Path(d) / "run" / RACES[0]
            rd.mkdir(parents=True)
            (rd / "FAIL_ONCE").write_text("")
            rc, log = call(RR.main, self.args(out, "--limit", "1"))
            self.assertEqual(rc, 1, log)
            rc, log = call(RR.main, self.args(out, "--limit", "1"))
            self.assertEqual(rc, 0, log)
            self.assertEqual(sorted(p.name for p in rd.iterdir()), ["DONE", "command.1.txt", "command.txt", "live.json",
                                                                    "mask.1.json", "mask.json", "run.1.log", "run.log"])
            self.assertIn("[run_races] live_run exited 5", (rd / "run.1.log").read_text())
            self.assertIn("attempt: 1", (rd / "command.1.txt").read_text())
            self.assertIn("attempt: 2", (rd / "command.txt").read_text())
            self.assertEqual([(r["exit_code"], r["attempts"]) for r in read_tsv(out / "status.tsv")], [("0", "2")])
            self.assertEqual(json.loads((rd / "DONE").read_text())["attempts"], 2)

    def test_refusals_before_any_run(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            bad_tsv = d / "bad.tsv"
            write_tsv(bad_tsv, [(RACES[0], "v0.avi", "0" * 64)])
            cards, cards2 = d / "cards", d / "cards2"
            shutil.copytree(self.cards, cards)
            shutil.copytree(self.cards, cards2)
            c = json.loads((cards / f"{RACES[0]}.json").read_text())
            (cards / f"{RACES[0]}.json").write_text(json.dumps({**c, "note": "from a result sheet"}))
            (cards2 / f"{RACES[0]}.json").write_text(json.dumps({**c, "race": 7}))
            c1 = json.loads((cards / f"{RACES[1]}.json").read_text())
            (cards / f"{RACES[1]}.json").write_text(json.dumps({**c1, "runners": c1["runners"][::-1]}))
            rt = fake_runtime(d / "rt")
            (rt / "identifier" / "live_run.py").write_text(FAKE_LIVE + "\n# edited\n")
            for kw, needle in ((dict(tsv=bad_tsv), "sha256"), (dict(cards=cards), "keys"),
                               (dict(cards=cards), "not in saddle order"),
                               (dict(cards=cards2), f"do not match the race key {RACES[0]}"),
                               (dict(rt=rt), "identifier/live_run.py: sha256 differs from RT/SHA256SUMS")):
                out = d / "run"
                rc, log = call(RR.main, self.args(out, **kw))
                self.assertEqual(rc, 2, log)
                self.assertIn(needle, log)
                self.assertEqual(os.listdir(out), [".run_races.lock"])

    def test_mask_check_identical(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "mc"
            rc, log = call(RR.main, self.args(out, "--mask-check", RACES[0]))
            self.assertEqual(rc, 0, log)
            res = json.loads((out / "mask_check.json").read_text())
            self.assertTrue(res["identical"] and res["lines_identical"])
            self.assertEqual((res["events"], res["n_diffs"]), ({"masked": 6, "ticker": 6}, 0))
            self.assertIn("group5", res["compared_fields"])
            self.assertIn("winner", res["compared_fields"])
            self.assertEqual((res["mask"]["masked"]["frames_masked"], res["mask"]["ticker"]["frames_masked"]), (6, 0))
            self.assertEqual(res["races"], [RACES[0]])
            self.assertFalse((out / "run_manifest.json").exists())

    def test_mask_check_detects_a_band_reader(self):
        for leak in ("statements", "group5", "winner", "line"):
            with self.subTest(leak=leak), tempfile.TemporaryDirectory() as d:
                rt = fake_runtime(Path(d) / "rt", leak=leak)
                out = Path(d) / "mc"
                rc, log = call(RR.main, self.args(out, "--mask-check", RACES[0], rt=rt))
                self.assertEqual(rc, 1, log)
                res = json.loads((out / "mask_check.json").read_text())
                self.assertFalse(res["identical"])
                self.assertEqual(res["lines_identical"], leak != "line")
                self.assertEqual({x["field"] for x in res["diffs"]}, set() if leak == "line" else {leak})
        self.assertEqual(res["n_diffs"], 0)


if __name__ == "__main__":
    unittest.main()
