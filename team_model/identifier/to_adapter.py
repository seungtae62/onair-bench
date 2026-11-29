"""Team identifier live.json -> adapter JSONL (team_model/README.md, path B), one step per event, English text.

Usage (from the repository root; RUN = run_races.py's --out, one dir per race):
    uv run python -I -B team_model/identifier/to_adapter.py --race RACE_KEY RUN/RACE_KEY/live.json CARD.json \
        [--race ...] --out OUT.jsonl [--condition masked] [--force]
    uv run python -I -B team_model/convert.py convert OUT.jsonl --out results/<ts>-team-lines --name team_v12 \
        --model identifier-v12 --condition masked --gated

Per event: step = event index, t_content = video_time (newest frame used), t_emit = ready (when the line was ready on
the live loop's wall clock), text = render_en.py's English line, order_abstain = start | time filler | finish without
a winner call, kind = fallback on abstain steps else claim, state = the running order the line states (render_en
state_of; omitted on abstain steps, so the scorer keeps the last stated order), meta = the Korean line and the
identifier fields behind it.
Refused before anything is written (exit 1, every problem listed):
- not a benchmark run: live.json not waited for the wall clock; the sibling mask.json (masked_live_run.py) missing, of
  another condition than --condition, with no decoded frames, fewer decoded frames than live_run read, or (masked) not
  every decoded frame masked; the sibling DONE (run_races.py) missing or not exit 0;
- a Korean line not rebuilt from its fields (render_en.read_korean), a card that is not the one the run was given;
- the video file not the race's video (data/processed/video_index.csv), or the live clock start more than CLOCK_TOL_S
  from the release's start_offset_s when the video path does not carry the race's YouTube id (video_time must be on
  the release video's clock; with the id present the offset is the model's own start detection and only a warning);
- malformed input.
--not-benchmark NOTE (validation on other runs only) turns the run checks and the card-runner check into warnings and
stamps the manifest (benchmark_run false). Races with no events or no finish event are converted (no rows = a silent
race) and listed as warnings. Writes OUT.jsonl and OUT.manifest.json (render_en.py / to_adapter.py sha256, input and
output sha256, run checks, warnings), so the phrasing and the run behind a scored file are pinned.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "src")]

import dataset  # noqa: E402
import render_en as R  # noqa: E402

ADAPTER_VERSION = "team-identifier-adapter-v2"
CONDITIONS = ("masked", "ticker")
RACE_KEY_RE = re.compile(r"(\d)-(\d{8})-(\d{2})")
CLOCK_TOL_S = 1.5  # live clock start vs release start_offset_s (11-01: within 0.82 s)
VIDEO_INDEX = ROOT / "data/processed/video_index.csv"
EVENT_META = {"start": ("late_at_start",),
              "point": ("said_order", "leader", "leader_source", "statements", "order", "finish_stretch",
                        "work_seconds"),
              "finish": ("winner", "finish_video_time", "seconds_after_the_finish", "work_seconds")}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def video_ids():
    with open(VIDEO_INDEX, encoding="utf-8") as f:
        return {r["race_key"]: r["video_id"] for r in csv.DictReader(f)}


def release_offsets():
    return {r.race_key: r.start_offset_s for r in dataset.load_races("all", include_excluded=True)}


def read_json(path):
    """(object, None) or (None, problem)."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")), None
    except (OSError, ValueError) as e:
        return None, f"{Path(path).name} missing or unreadable ({type(e).__name__})"


def run_checks(live_p, live, condition):
    """(problems, record) of the benchmark-run evidence next to live.json: wall-clock wait, mask.json, DONE."""
    bad, d = [], Path(live_p).parent
    waited = live.get("waited_for_the_wall_clock")
    if waited is not True:
        bad.append(f"waited_for_the_wall_clock is {waited!r}: a --no-wait test, not a live run")
    mask, err = read_json(d / "mask.json")
    if err:
        bad.append(err)
    else:
        n, m, read = mask.get("frames_decoded"), mask.get("frames_masked"), live.get("frames_read")
        if mask.get("condition") != condition:
            bad.append(f"mask.json condition {mask.get('condition')!r} is not --condition {condition}")
        if not isinstance(n, int) or n <= 0:
            bad.append(f"mask.json frames_decoded {n!r}: the masking capture saw no frames")
        elif isinstance(read, int) and n < read:
            bad.append(f"mask.json frames_decoded {n} < live.json frames_read {read}: frames bypassed the capture")
        elif condition == "masked" and m != n:
            bad.append(f"mask.json frames_masked {m!r} != frames_decoded {n}")
        elif condition == "ticker" and m != 0:
            bad.append(f"mask.json frames_masked {m!r} on a ticker run")
    done, err = read_json(d / "DONE")
    if err:
        bad.append(err + ": run_races.py did not accept the run")
    elif not isinstance(done, dict) or done.get("exit_code") != 0:
        bad.append(f"DONE exit_code {done.get('exit_code') if isinstance(done, dict) else done!r} != 0")
    return bad, {"waited_for_the_wall_clock": waited, "mask": mask, "done": done, "frames_read": live.get("frames_read")}


def race_checks(rk, live, card, vids, offsets):
    """(problems, info) for one race: key vs card, video file vs index, live clock vs release start."""
    bad, info = [], {}
    m = RACE_KEY_RE.fullmatch(rk)
    if not m:
        return [f"race key {rk!r} is not <meet>-<YYYYMMDD>-<NN>"], info
    if str(card.get("date", "")).replace("-", "") != m.group(2) or card.get("race") != int(m.group(3)):
        bad.append(f"card {card.get('date')} race {card.get('race')} is not race {rk}")
    video = str(live.get("video", ""))
    vid = vids.get(rk)
    if vid and vid in video:
        info["video_check"] = "match"
    elif any(v in video for k, v in vids.items() if k != rk and len(v) >= 8):
        bad.append(f"live.json video {video!r} is another race's video (expected {vid})")
    else:
        info["video_check"] = "unverified" if vid else "race not in video_index"
    start = (live.get("clock") or {}).get("start")
    off = offsets.get(rk)
    if off is not None and isinstance(start, (int, float)):
        info["clock_start_minus_release_s"] = round(start - off, 3)
        if abs(start - off) > CLOCK_TOL_S:
            msg = f"live clock start {start} is {start - off:+.2f} s from the release start_offset_s {off}"
            if info.get("video_check") == "match":
                # The video is the release video (its YouTube id; run_races.py also checked its sha256 against the
                # release manifest), so video_time is on the release clock and the offset is the model's own clock
                # (start) detection: scored as is, reported as a warning.
                info["clock_start_warning"] = f"{msg}: the model's start detection, on the release video"
            else:
                bad.append(f"{msg}: not the release video's clock")
    else:
        info["clock_start_minus_release_s"] = None
    return bad, info


def rows_for(rk, live, rendered, render_tag):
    out = []
    for st, ev in zip(rendered["steps"], live["events"], strict=True):
        meta = {"ko": st["ko"], "event": ev["kind"], "race_time": ev.get("race_time"), "config": rendered["config"],
                "render": render_tag,
                **{k: ev[k] for k in EVENT_META.get(ev["kind"], ()) if k in ev},
                "en_claims": [c for s in st["sentences"] for c in s["claims"]],
                "en_facts": [f for s in st["sentences"] for f in s["facts"]]}
        row = {"race_key": rk, "step": st["step"], "t_content": ev["video_time"], "t_emit": ev["ready"],
               "text": st["text"], "kind": "fallback" if st["order_abstain"] else "claim",
               "order_abstain": st["order_abstain"]}
        if st["state"] is not None:
            row["state"] = st["state"]
        out.append({**row, "meta": meta})
    return out


def one_race(rk, live_p, card_p, a, ctx, render_tag):
    """(rows, race record, problems, warnings) for one --race triple."""
    live, err = read_json(live_p)
    card, err2 = read_json(card_p)
    if err or err2:
        return [], None, [e for e in (err, err2) if e], []
    if not isinstance(live, dict) or not isinstance(card, dict):
        return [], None, ["live.json and the card must be JSON objects"], []
    bad, warn = [], []
    run_bad, run_rec = run_checks(live_p, live, a.condition)
    errs, info = race_checks(rk, live, card, ctx["vids"], ctx["offsets"])
    ko = live.get("racecard") if isinstance(live.get("racecard"), dict) else {}
    card_bad = R.card_problems(card, ko, same_runners=False)
    if not card_bad and R.runner_list(card) != R.runner_list(ko):
        run_bad = run_bad + ["card runners (number, name) differ from live.json's racecard: not the card the run "
                             "was given"]
    loose = a.not_benchmark is not None
    if loose:
        warn += [f"not a benchmark run: {p}" for p in run_bad]
    else:
        bad += run_bad
    bad += errs + card_bad
    if bad:
        return [], None, bad, warn
    field = ctx["fields"].get(rk) or R.card_field(card)
    if info.get("clock_start_warning"):
        warn.append(info["clock_start_warning"])
    rendered = R.render_live(live, card, field=field, same_runners=not loose)
    steps = rendered["steps"]
    if not steps:
        warn.append("no events: no rows, scored as a silent race")
    elif steps[-1]["event"] != "finish":
        warn.append(f"no finish event (last event: {steps[-1]['event']} at video {live['events'][-1]['video_time']})")
    rec = {"race_key": rk, "live_json": str(live_p), "live_sha256": sha256(live_p), "card": str(card_p),
           "card_sha256": sha256(card_p), "configuration": live.get("configuration"), "config": rendered["config"],
           "names": rendered["names"], "steps": len(steps), "abstain_steps": sum(s["order_abstain"] for s in steps),
           "place_said": rendered["place_said"],
           "card_runners": {"live_json": len(live["racecard"].get("runners", [])),
                            "english_card": len(card["runners"])},
           "run_check": {"condition": a.condition, "problems": run_bad, **run_rec}, **info, "warnings": warn}
    return rows_for(rk, live, rendered, render_tag), rec, [], warn


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--race", nargs=3, action="append", required=True, metavar=("RACE_KEY", "LIVE_JSON", "CARD_JSON"))
    ap.add_argument("--out", required=True, help="adapter JSONL (OUT.manifest.json is written next to it)")
    ap.add_argument("--condition", default="masked", choices=CONDITIONS, help="the run's condition (mask.json)")
    ap.add_argument("--not-benchmark", metavar="NOTE", default=None,
                    help="validation on a non-benchmark run only: run and card-runner checks become warnings; the "
                         "manifest says benchmark_run false and keeps NOTE")
    ap.add_argument("--force", action="store_true", help="overwrite OUT and its manifest")
    a = ap.parse_args(argv)
    out = Path(a.out)
    man_path = out.with_suffix(".manifest.json")
    if (out.exists() or man_path.exists()) and not a.force:
        raise SystemExit(f"{out} or {man_path} exists (--force to overwrite)")
    keys = [rk for rk, _, _ in a.race]
    if len(keys) != len(set(keys)):
        raise SystemExit(f"a race key is given twice: {keys}")
    render_sha = sha256(R.__file__)
    render_tag = f"{R.RENDER_VERSION}:{render_sha[:12]}"
    ctx = {"vids": video_ids(), "offsets": release_offsets(), "fields": R.extractor()["fields"]}
    rows, races, bad, warnings = [], [], [], []
    for rk, live_p, card_p in a.race:
        try:
            r_rows, rec, errs, warn = one_race(rk, live_p, card_p, a, ctx, render_tag)
        except (R.RenderError, KeyError, TypeError, ValueError, AttributeError, IndexError) as e:
            r_rows, rec, errs, warn = [], None, [f"malformed input: {type(e).__name__}: {e}"], []
        bad += [f"{rk} ({live_p}): {e}" for e in errs]
        warnings += [f"{rk}: {w}" for w in warn]
        if rec is not None:
            rows += r_rows
            races.append(rec)
    if bad:
        print(f"REFUSED: {len(bad)} problem(s)", file=sys.stderr)
        for b in bad[:200]:
            print("  " + b, file=sys.stderr)
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    man = {"adapter": ADAPTER_VERSION, "render_version": R.RENDER_VERSION, "render_en_sha256": render_sha,
           "to_adapter_sha256": sha256(__file__), "condition": a.condition,
           "benchmark_run": a.not_benchmark is None, **({"not_benchmark": a.not_benchmark} if a.not_benchmark else {}),
           "out": str(out), "out_sha256": sha256(out), "rows": len(rows), "warnings": warnings, "races": races,
           "convert": f"uv run python -I -B team_model/convert.py convert {out} --out OUT_DIR --name NAME --model MODEL "
                      f"--condition {a.condition} --gated"}
    man_path.write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    unverified = [r["race_key"] for r in races if r.get("video_check") != "match"]
    for w in warnings:
        print(f"WARNING {w}")
    print(f"wrote {len(rows)} rows for {len(races)} races to {out} (render {render_tag}, {a.condition}"
          + (", NOT a benchmark run" if a.not_benchmark is not None else "") + ")"
          + (f"; video not verified for {unverified}" if unverified else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
