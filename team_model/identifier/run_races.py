"""On-instance loop: the team identifier (v12 live_run.py) on the eval races, one race at a time, masked by default.

usage (on the GPU instance, from the repository root; stdlib only):
  $PY -I -B team_model/identifier/run_races.py --runtime RT --videos DIR --cards DIR --races-file CARDS/races.tsv \
      --out results/<YYYYMMDD-HHMM>-team-v12 [--condition masked] [--no-wait] [--limit N] [--python PY] \
      [--timeout-s 1800] [--mask-check RACE]

Races run strictly one after another: live_run.py's wait_gpu() blocks while any other process uses the GPU.
Before any race, RT/SHA256SUMS must verify, every card must be a pre-race card in the teammate format (keys
date, place, race, distance, runners; saddle order) and every video must match its races.tsv sha256; otherwise exit 2
and nothing runs.
Per race, OUT/<race_key>/: live.json and live.srt (live_run.py), mask.json (masked_live_run.py), run.log (stdout and
stderr), command.txt, and DONE only when the run exited 0, live.json parses and every decoded frame went through the
patched capture (and, masked, was masked). Races already DONE are skipped.
OUT/status.tsv (race_key, exit_code, seconds, note) is rewritten after every race; OUT/env.txt gets one section per
invocation; OUT/run_manifest.json holds the args and the sha256 of every card, video, runtime and launcher file. A
resume with another condition, wait mode, runtime, launcher or a changed card or video is refused. Exit 1 if any race
failed.

--mask-check RACE: runs RACE masked and with the ticker (both --no-wait) into OUT/mask_check/{masked,ticker}/ and
compares kind, video_time, said_order, statements and leader per event. Identical output is expected: the band lies
inside the identifier's own bottom mask (y >= 930, identify.py MASKS["sep06"]) and away from the race clock it reads
(identify_l1.py TIMER, x 70-360). Writes OUT/mask_check.json; exit 0 only when identical.
"""

import argparse
import csv
import datetime
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LAUNCHER = HERE / "masked_live_run.py"
sys.path.insert(0, str(HERE))
from masked_live_run import CONDITIONS, VIDEO_PY, ticker_band  # noqa: E402

CARD_KEYS, RUNNER_KEYS = ("date", "place", "race", "distance", "runners"), ("number", "name")
TSV_COLS = ["race_key", "mp4", "mp4_sha256"]
STATUS_COLS = ("race_key", "exit_code", "seconds", "note")
COMPARE = ("kind", "video_time", "said_order", "statements", "leader")
LIVE_FLAGS = ["--no-video"]
FIXED = ("condition", "no_wait", "live_run_flags", "ticker_band_xyxy", "runtime_sha256", "launcher_sha256")


def utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_races(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f, delimiter="\t")
        rows = list(r)
    if r.fieldnames != TSV_COLS or not rows:
        raise SystemExit(f"{path}: expected a header {TSV_COLS} and at least one race (make_cards.py writes it)")
    keys = [x["race_key"] for x in rows]
    if len(keys) != len(set(keys)):
        raise SystemExit(f"{path}: duplicate race keys")
    return rows


def card_problem(path: Path) -> str | None:
    try:
        c = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return f"unreadable ({e})"
    if not isinstance(c, dict) or tuple(c) != CARD_KEYS:
        return f"keys {list(c) if isinstance(c, dict) else type(c).__name__} != {list(CARD_KEYS)}"
    rs = c["runners"]
    if not isinstance(rs, list) or not rs or any(not isinstance(x, dict) or tuple(x) != RUNNER_KEYS for x in rs):
        return f"runners must be a non-empty list of {list(RUNNER_KEYS)}"
    nums = [x["number"] for x in rs]
    if nums != sorted(set(nums)):
        return f"runners not in saddle order: {nums}"
    return None


def runtime_sha256(rt: Path) -> dict[str, str]:
    return {p.relative_to(rt).as_posix(): sha256(p) for p in sorted(rt.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts}


def sums_problems(rt: Path, hashes: dict[str, str]) -> list[str]:
    f = rt / "SHA256SUMS"
    if not f.is_file():
        return [f"no {f}"]
    out = []
    for line in f.read_text(encoding="utf-8").splitlines():
        if line.strip():
            want, name = line.split(maxsplit=1)
            name = name.lstrip("*")
            if hashes.get(name) != want:
                out.append(f"runtime {name}: {'missing' if name not in hashes else 'sha256 differs from RT/SHA256SUMS'}")
    return out


def run_text(cmd: list[str], timeout: int = 300) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                           stdin=subprocess.DEVNULL)
        return p.returncode, (p.stdout + p.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return -1, f"not available: {e}"


def git_commit() -> str:
    rc, head = run_text(["git", "-C", str(ROOT), "rev-parse", "HEAD"], 30)
    if rc == 0:
        _, dirty = run_text(["git", "-C", str(ROOT), "status", "--short", "--", "team_model/identifier",
                             "commentary/video.py"], 30)
        return head + (" (uncommitted changes in team_model/identifier or commentary/video.py)" if dirty else "")
    env = os.environ.get("ONAIR_GIT_COMMIT")
    return f"{env} (ONAIR_GIT_COMMIT; not a git checkout)" if env else "unknown (not a git checkout; set ONAIR_GIT_COMMIT)"


def env_section(py: str, rt: Path, argv: list[str], commit: str) -> str:
    _, ver = run_text([py, "-I", "-c", "import sys; print(sys.version)"])
    _, torch = run_text([py, "-I", "-c", "import torch; c = torch.cuda.is_available(); "
                         "print(torch.__version__, 'cuda', torch.version.cuda, 'available', c, "
                         "torch.cuda.get_device_name(0) if c else '')"])
    rc, freeze = run_text([py, "-I", "-m", "pip", "freeze"])
    if rc != 0:  # e.g. a uv venv without pip
        _, freeze = run_text([py, "-I", "-c", "import importlib.metadata as m; print('\\n'.join(sorted("
                              "f\"{d.metadata['Name']}=={d.version}\" for d in m.distributions())))"])
        freeze = "(pip unavailable; importlib.metadata)\n" + freeze
    _, gpu = run_text(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu",
                       "--format=csv"])
    _, apps = run_text(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv"])
    sums = rt / "SHA256SUMS"
    return "\n".join([
        f"=== run_races.py {utc()} ===", f"argv: {shlex.join(argv)}", f"platform: {platform.platform()}",
        f"python (--python {py}): {ver}", f"torch: {torch}", f"repo git commit: {commit}",
        f"RT/SHA256SUMS sha256: {sha256(sums) if sums.is_file() else 'missing'}",
        "--- nvidia-smi ---", gpu, apps, "--- pip freeze ---", freeze, "", ""])


def live_cmd(py, rt, video, card, out_dir, condition, no_wait) -> list[str]:
    return [py, "-I", "-B", "-X", "utf8", str(LAUNCHER), "--runtime", str(rt), "--condition", condition, "--",
            "--video", str(video), "--racecard", str(card), "--out-dir", str(out_dir), *LIVE_FLAGS,
            *(["--no-wait"] if no_wait else [])]


def check_outputs(out_dir: Path, condition: str) -> tuple[str | None, str]:
    """(problem or None, summary): live.json parses and every decoded frame went through the patched capture."""
    try:
        live = json.loads((out_dir / "live.json").read_text(encoding="utf-8"))
        mask = json.loads((out_dir / "mask.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return f"live.json or mask.json missing or unreadable ({e.__class__.__name__})", ""
    if not isinstance(live.get("events"), list):
        return "live.json has no events list", ""
    n, read = mask.get("frames_decoded", 0), live.get("frames_read", 0)
    if mask.get("condition") != condition:
        return f"mask.json condition {mask.get('condition')} != {condition}", ""
    if n == 0 or n < read:
        return f"{n} frames went through the patched capture but live_run read {read}", ""
    if condition == "masked" and mask.get("frames_masked") != n:
        return f"{mask.get('frames_masked')} of {n} decoded frames masked", ""
    clock = live.get("clock") or {}
    return None, f"{len(live['events'])} events, clock start {clock.get('start')} finish {clock.get('finish')}"


def run_one(cmd: list[str], out_dir: Path, condition: str, timeout_s: float, commit: str) -> tuple[int, float, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("DONE", "live.json", "live.srt", "mask.json"):
        (out_dir / name).unlink(missing_ok=True)
    (out_dir / "command.txt").write_text(f"{shlex.join(cmd)}\ncwd: {ROOT}\nrepo git commit: {commit}\n"
                                         f"started_utc: {utc()}\n", encoding="utf-8")
    log_path = out_dir / "run.log"
    log_path.write_bytes(b"")
    t0 = time.monotonic()
    with open(log_path, "ab") as log:
        try:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=ROOT,
                                timeout=timeout_s).returncode
            note = "" if rc == 0 else f"live_run exited {rc}"
        except subprocess.TimeoutExpired:
            rc, note = 124, f"timeout after {timeout_s:g} s"
        secs = round(time.monotonic() - t0, 1)
        if rc == 0:
            problem, note = check_outputs(out_dir, condition)
            if problem:
                rc, note = 3, problem
        if rc:
            log.write(f"\n[run_races] {note}\n".encode())
    if rc == 0:
        (out_dir / "DONE").write_text(json.dumps({"exit_code": 0, "seconds": secs, "finished_utc": utc()}) + "\n",
                                      encoding="utf-8")
    return rc, secs, note


def read_status(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r["race_key"]: r for r in csv.DictReader(f, delimiter="\t")}


def write_status(path: Path, rows: dict[str, dict], order: list[str]) -> None:
    keys = [k for k in order if k in rows] + [k for k in rows if k not in order]
    lines = ["\t".join(STATUS_COLS)] + ["\t".join(" ".join(str(rows[k][c]).split()) for c in STATUS_COLS) for k in keys]
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(path)


def merge_manifest(old: dict, new: dict) -> tuple[dict | None, list[str]]:
    problems = [f"{k} differs from the existing run" for k in FIXED if old.get(k) != new.get(k)]
    for field in ("cards_sha256", "videos_sha256"):
        problems += [f"{field} {k} differs from the existing run" for k, v in new[field].items()
                     if old.get(field, {}).get(k, v) != v]
    if problems:
        return None, problems
    merged = {**new, "races": old["races"] + [k for k in new["races"] if k not in old["races"]],
              "invocations": old.get("invocations", []) + new["invocations"]}
    for field in ("cards_sha256", "videos_sha256"):
        merged[field] = {**old[field], **new[field]}
    return merged, []


def event_diffs(a: list[dict], b: list[dict]) -> list[dict]:
    out = [] if len(a) == len(b) else [{"event": None, "field": "count", "masked": len(a), "ticker": len(b)}]
    for i, (x, y) in enumerate(zip(a, b)):
        out += [{"event": i, "field": f, "masked": x.get(f), "ticker": y.get(f)} for f in COMPARE if x.get(f) != y.get(f)]
    return out


def mask_check(a, race, py, rt, videos, cards, out, commit, record) -> int:
    k, runs, live, masks = race["race_key"], {}, {}, {}
    for cond in ("masked", "ticker"):
        d = out / "mask_check" / cond
        rc, secs, note = run_one(live_cmd(py, rt, videos / race["mp4"], cards / f"{k}.json", d, cond, True), d, cond,
                                 a.timeout_s, commit)
        runs[cond] = {"exit_code": rc, "seconds": secs, "note": note, "dir": f"mask_check/{cond}"}
        print(f"mask check {k} {cond}: exit {rc} in {secs} s {note}".rstrip(), flush=True)
        if rc == 0:
            live[cond] = json.loads((d / "live.json").read_text(encoding="utf-8"))
            masks[cond] = json.loads((d / "mask.json").read_text(encoding="utf-8"))
    ok = len(live) == 2
    diffs = event_diffs(live["masked"]["events"], live["ticker"]["events"]) if ok else []
    lines_same = ok and [e.get("line") for e in live["masked"]["events"]] == [e.get("line") for e in live["ticker"]["events"]]
    res = {"race_key": k, "identical": ok and not diffs, "compared_fields": list(COMPARE), "lines_identical": lines_same,
           "events": {c: len(v["events"]) for c, v in live.items()}, "n_diffs": len(diffs), "diffs": diffs[:50],
           "runs": runs, "mask": masks, **record}
    (out / "mask_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"mask check {k}: {'identical' if res['identical'] else 'NOT identical'} "
          f"({res['events']} events, {len(diffs)} differences) -> {out / 'mask_check.json'}", flush=True)
    return 0 if res["identical"] else 1


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runtime", required=True, help="the teammate's runtime/ directory (never modified)")
    ap.add_argument("--videos", required=True, help="directory with the release mp4s named as in races.tsv")
    ap.add_argument("--cards", required=True, help="make_cards.py output directory")
    ap.add_argument("--races-file", required=True, help="races.tsv from make_cards.py (race order)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--condition", default="masked", choices=CONDITIONS)
    ap.add_argument("--no-wait", action="store_true", help="live_run.py --no-wait (a code test, not a live run)")
    ap.add_argument("--limit", type=int, help="only the first N races of the races file")
    ap.add_argument("--python", default=sys.executable, help="interpreter of the GPU env (default: this one)")
    ap.add_argument("--timeout-s", type=float, default=1800.0, help="per race-run limit (exit code 124)")
    ap.add_argument("--mask-check", metavar="RACE", help="run RACE masked and with the ticker (--no-wait) and compare")
    a = ap.parse_args(argv)
    rt, videos, cards, out = (Path(p).resolve() for p in (a.runtime, a.videos, a.cards, a.out))
    py = a.python
    if not (rt / "identifier" / "live_run.py").is_file():
        raise SystemExit(f"no {rt / 'identifier' / 'live_run.py'}")
    races = read_races(Path(a.races_file))
    if a.mask_check:
        races = [r for r in races if r["race_key"] == a.mask_check]
        if not races:
            raise SystemExit(f"{a.mask_check} is not in {a.races_file}")
    elif a.limit is not None:
        races = races[:max(a.limit, 0)]

    runtime = runtime_sha256(rt)
    problems, cards_sha, videos_sha = sums_problems(rt, runtime), {}, {}
    for r in races:
        k, card, video = r["race_key"], cards / f"{r['race_key']}.json", videos / r["mp4"]
        p = card_problem(card)
        if p:
            problems.append(f"{k}: card {card}: {p}")
        else:
            cards_sha[k] = sha256(card)
        if not video.is_file():
            problems.append(f"{k}: missing {video}")
        elif (h := sha256(video)) != r["mp4_sha256"]:
            problems.append(f"{k}: {video} sha256 {h} != races.tsv {r['mp4_sha256']}")
        else:
            videos_sha[r["mp4"]] = h
    if problems:
        print("refused, nothing run:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2

    out.mkdir(parents=True, exist_ok=True)
    commit = git_commit()
    with open(out / "env.txt", "a", encoding="utf-8") as f:
        f.write(env_section(py, rt, [sys.argv[0], *argv], commit))
    record = {
        "condition": "masked+ticker" if a.mask_check else a.condition, "no_wait": bool(a.no_wait or a.mask_check),
        "live_run_flags": LIVE_FLAGS, "ticker_band_xyxy": list(ticker_band()), "runtime": str(rt),
        "runtime_sha256": runtime,
        "launcher_sha256": {p.relative_to(ROOT).as_posix(): sha256(p) for p in (LAUNCHER, VIDEO_PY)},
        "races": [r["race_key"] for r in races], "cards_sha256": cards_sha, "videos_sha256": videos_sha,
        "invocations": [{"utc": utc(), "argv": [sys.argv[0], *argv], "args": vars(a), "python": py,
                         "repo_git_commit": commit, "races_file_sha256": sha256(Path(a.races_file)),
                         "run_races_sha256": sha256(Path(__file__))}]}
    if a.mask_check:
        return mask_check(a, races[0], py, rt, videos, cards, out, commit, record)

    mpath = out / "run_manifest.json"
    if mpath.is_file():
        record, problems = merge_manifest(json.loads(mpath.read_text(encoding="utf-8")), record)
        if problems:
            print(f"refused to resume {out}:\n  " + "\n  ".join(problems), file=sys.stderr)
            return 2
    mpath.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")

    spath, order = out / "status.tsv", [r["race_key"] for r in races]
    status, failed = read_status(spath), []
    for i, r in enumerate(races, 1):
        k, d = r["race_key"], out / r["race_key"]
        if (d / "DONE").is_file():
            if k not in status:
                done = json.loads((d / "DONE").read_text(encoding="utf-8"))
                status[k] = {"race_key": k, "exit_code": 0, "seconds": done.get("seconds", ""), "note": "done earlier"}
            print(f"[{i}/{len(races)}] {k}: DONE, skipped", flush=True)
            continue
        print(f"[{i}/{len(races)}] {k}: running ({a.condition}{', no-wait' if a.no_wait else ''})", flush=True)
        cmd = live_cmd(py, rt, videos / r["mp4"], cards / f"{k}.json", d, a.condition, a.no_wait)
        rc, secs, note = run_one(cmd, d, a.condition, a.timeout_s, commit)
        status[k] = {"race_key": k, "exit_code": rc, "seconds": secs, "note": note}
        write_status(spath, status, order)
        if rc:
            failed.append(k)
        print(f"[{i}/{len(races)}] {k}: exit {rc} in {secs} s {note}".rstrip(), flush=True)
    write_status(spath, status, order)
    print(f"{len(races) - len(failed)}/{len(races)} races done; failed: {', '.join(failed) or 'none'} -> {out}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
