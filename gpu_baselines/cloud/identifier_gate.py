"""Real-time gate for the team identifier (v12) run on a GPU instance, from the live.json files of a fetched run.
Stdlib only: it reads JSON and never imports or runs the team code.

Per file: point delay p50 / max (events[].delay of kind "point"; p50 = sorted[n // 2] as the team's live_run.py writes
delay_seconds, so a file's p50 / max equal its delay_seconds),
dense pictures skipped share (dense_pictures.skipped_when_behind / (run + skipped_when_behind)), finish found (a
"finish" event), waited_for_the_wall_clock. The gate pools all files: PASS when point delay p50 <= 0.5 s,
max <= 2.0 s, skipped share <= 20%, every file ran on the wall clock and every file was readable; with --expect N
also exactly N files; with --require-finish also a finish in every file (otherwise a missing finish is only listed).
One-race smoke: --expect 1 --require-finish --max-skip 0.30 (single races of the team's own 3090 runs reach 25%
skipped; --smoke is the same); the pooled full-run limit stays --max-skip 0.20 (the default).

Usage: python3 -I gpu_baselines/cloud/identifier_gate.py PATH... [--expect N] [--require-finish] [--max-skip 0.20]
           [--p50-max 0.5] [--max-max 2.0] [--smoke] [--json OUT]
PATH: a live.json, or a directory searched recursively for live.json (symlinks and other non-regular files are
skipped, never opened or followed).
Exit: 0 pass, 1 fail, 2 no live.json found.
"""

import argparse
import json
import os
import sys
from pathlib import Path


def find(paths):
    """live.json files under PATHs (no symlinks), as (label, path); and the symlinks that were skipped."""
    out, skipped = [], []
    for arg in paths:
        p = Path(arg)
        if p.is_symlink() or (p.exists() and not p.is_file() and not p.is_dir()):
            skipped.append(str(p))
        elif p.is_file():
            out.append((p.parent.name or str(p), p))
        elif p.is_dir():
            for d, dirs, files in os.walk(p):  # followlinks=False: symlinked dirs are not entered
                for name in sorted(dirs):
                    if (Path(d) / name).is_symlink():
                        skipped.append(str(Path(d) / name))
                dirs.sort()
                if "live.json" in files:
                    f = Path(d) / "live.json"
                    if f.is_symlink() or not f.is_file():  # symlinks, fifos, devices: never opened
                        skipped.append(str(f))
                    else:
                        rel = f.parent.relative_to(p)
                        out.append((p.resolve().name if rel == Path(".") else str(rel), f))
    return out, skipped


def p50(xs):  # upper median, as runtime/identifier/live_run.py (delay_seconds.median)
    return sorted(xs)[len(xs) // 2] if xs else None


def num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def race(label, path):
    """One live.json: the per-race numbers, or an error string."""
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        ev = d.get("events") or []
        pts = [float(e["delay"]) for e in ev if isinstance(e, dict) and e.get("kind") == "point" and num(e.get("delay"))]
        dp = d.get("dense_pictures") or {}
        run, sk = dp.get("run", 0), dp.get("skipped_when_behind", 0)
        if not (num(run) and num(sk)) or run < 0 or sk < 0:
            raise ValueError(f"bad dense_pictures {dp}")
        fb = d.get("furthest_behind_seconds")
        return {"race": label, "file": str(path), "points": len(pts),
                "p50": p50(pts), "max": max(pts) if pts else None,
                "dense_run": run, "dense_skipped": sk, "skip_share": round(sk / (run + sk), 4) if run + sk else None,
                "finish": any(isinstance(e, dict) and e.get("kind") == "finish" for e in ev),
                "waited": d.get("waited_for_the_wall_clock") is True,
                "furthest_behind": fb if num(fb) else None, "delays": pts}
    except (OSError, ValueError, TypeError, AttributeError, KeyError) as e:
        return {"race": label, "file": str(path), "error": f"{type(e).__name__}: {e}"[:200]}


def gate(races, expect=None, require_finish=False, p50_max=0.5, max_max=2.0, skip_max=0.2):
    ok = [r for r in races if "error" not in r]
    delays = [x for r in ok for x in r["delays"]]
    run = sum(r["dense_run"] for r in ok)
    sk = sum(r["dense_skipped"] for r in ok)
    pooled = {"files": len(races), "point_lines": len(delays),
              "p50": p50(delays), "max": max(delays) if delays else None,
              "skip_share": round(sk / (run + sk), 4) if run + sk else None,
              "finish_found": sum(r["finish"] for r in ok),
              "worst_race_skip": max((r["skip_share"] for r in ok if r["skip_share"] is not None), default=None)}
    fails, notes = [], []
    if expect is not None and len(races) != expect:
        fails.append(f"{len(races)} live.json files, expected {expect}")
    for r in races:
        if "error" in r:
            fails.append(f"{r['race']}: unreadable ({r['error']})")
    for r in ok:
        if not r["waited"]:
            fails.append(f"{r['race']}: did not wait for the wall clock (not a real-time run)")
        if not r["points"]:
            fails.append(f"{r['race']}: no point lines")
        if not r["finish"]:
            (fails if require_finish else notes).append(f"{r['race']}: no finish found")
    if pooled["p50"] is None or pooled["p50"] > p50_max:
        fails.append(f"point delay p50 {pooled['p50']} s > {p50_max} s")
    if pooled["max"] is None or pooled["max"] > max_max:
        fails.append(f"point delay max {pooled['max']} s > {max_max} s")
    if pooled["skip_share"] is None or pooled["skip_share"] > skip_max:
        fails.append(f"dense pictures skipped {pooled['skip_share']} > {skip_max}")
    thresholds = {"p50_max": p50_max, "max_max": max_max, "skip_max": skip_max, "expect": expect,
                  "require_finish": require_finish}
    return {"pass": not fails, "fails": fails, "notes": notes, "pooled": pooled, "thresholds": thresholds,
            "races": [{k: v for k, v in r.items() if k != "delays"} for r in races]}


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def fmt(x):
    return "-" if x is None else f"{x:.3f}"


def report(res, skipped):
    w = max([4] + [len(r["race"]) for r in res["races"]])
    lines = [f"{'race':<{w}}  points  p50 s  max s  skipped  finish  wall"]
    for r in res["races"]:
        if "error" in r:
            lines.append(f"{r['race']:<{w}}  unreadable: {r['error']}")
        else:
            lines.append(f"{r['race']:<{w}}  {r['points']:>6}  {fmt(r['p50']):>5}  {fmt(r['max']):>5}  {pct(r['skip_share']):>7}  "
                         f"{'yes' if r['finish'] else 'NO':>6}  {'yes' if r['waited'] else 'NO':>4}")
    p, t = res["pooled"], res["thresholds"]
    lines.append(f"pooled over {p['files']} files, {p['point_lines']} point lines: delay p50 {fmt(p['p50'])} s (<= {t['p50_max']}), "
                 f"max {fmt(p['max'])} s (<= {t['max_max']}); dense pictures skipped {pct(p['skip_share'])} (<= {pct(t['skip_max'])}; "
                 f"worst race {pct(p['worst_race_skip'])}); finish found {p['finish_found']}/{p['files']}")
    lines += [f"skipped (symlink or not a regular file): {s}" for s in skipped]
    lines += [f"note: {n}" for n in res["notes"]]
    lines += [f"FAIL: {f}" for f in res["fails"]]
    lines.append("PASS" if res["pass"] else "FAIL")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--smoke", action="store_true", help="= --expect 1 --require-finish --max-skip 0.30 (one race)")
    ap.add_argument("--expect", type=int, help="number of live.json files the run must have (e.g. 1 smoke, 52 full)")
    ap.add_argument("--require-finish", action="store_true", help="fail when a file has no finish event")
    ap.add_argument("--p50-max", type=float, default=0.5)
    ap.add_argument("--max-max", type=float, default=2.0)
    ap.add_argument("--max-skip", "--skip-max", dest="skip_max", type=float,
                    help="highest dense-pictures skipped share: 0.20 pooled full run (default), 0.30 one-race smoke")
    ap.add_argument("--json", help="also write the result as JSON here")
    a = ap.parse_args(argv)
    if a.smoke:
        a.expect = 1 if a.expect is None else a.expect
        a.require_finish = True
    if a.skip_max is None:
        a.skip_max = 0.3 if a.smoke else 0.2
    found, skipped = find(a.paths)
    if not found:
        print(f"no live.json under {' '.join(a.paths)}" + "".join(f"\nskipped (symlink or not a regular file): {s}" for s in skipped),
              file=sys.stderr)
        return 2
    res = gate([race(lbl, p) for lbl, p in found], a.expect, a.require_finish, a.p50_max, a.max_max, a.skip_max)
    res["skipped_symlinks"] = skipped
    res["thresholds"]["profile"] = "smoke" if a.expect == 1 else "full"
    print(report(res, skipped))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
