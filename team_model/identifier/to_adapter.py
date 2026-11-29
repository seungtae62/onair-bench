"""Team identifier live.json -> adapter JSONL (team_model/README.md, path B), one step per event, English text.

Usage (from the repository root):
    uv run python -I -B team_model/identifier/to_adapter.py --race RACE_KEY LIVE.json CARD.json [--race ...] \
        --out OUT.jsonl [--force]
    uv run python -I -B team_model/convert.py convert OUT.jsonl --out results/<ts>-team-lines --name team_v12 \
        --model identifier-v12 --condition masked --gated

Per event: step = event index, t_content = video_time (newest frame used), t_emit = ready (when the line was ready on
the live loop's wall clock), text = render_en.py's English line, order_abstain = start | time filler | finish without
a winner call, kind = fallback on abstain steps else claim, state = the running order the line states (render_en
state_of, [] on abstain steps), meta = the Korean line and the identifier fields behind it.
Checks before anything is written: every Korean line is rebuilt from its fields (render_en.read_korean); the card is
the same race; the video file is the race's video (data/processed/video_index.csv) and the live clock's start is within
CLOCK_TOL_S of the release's start_offset_s, so video_time is on the release video's clock. Any problem refuses the
whole input (exit 1, nothing written).
Writes OUT.jsonl and OUT.manifest.json (render_en.py / to_adapter.py sha256, input and output sha256), so the phrasing
that produced a scored file is pinned.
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

ADAPTER_VERSION = "team-identifier-adapter-v1"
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
    if off is not None and start is not None:
        info["clock_start_minus_release_s"] = round(start - off, 3)
        if abs(start - off) > CLOCK_TOL_S:
            bad.append(f"live clock start {start} is {start - off:+.2f} s from the release start_offset_s {off}: "
                       "not the release video's clock")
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
        out.append({"race_key": rk, "step": st["step"], "t_content": ev["video_time"], "t_emit": ev["ready"],
                    "text": st["text"], "kind": "fallback" if st["order_abstain"] else "claim",
                    "order_abstain": st["order_abstain"], "state": st["state"], "meta": meta})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--race", nargs=3, action="append", required=True, metavar=("RACE_KEY", "LIVE_JSON", "CARD_JSON"))
    ap.add_argument("--out", required=True, help="adapter JSONL (OUT.manifest.json is written next to it)")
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
    vids, offsets = video_ids(), release_offsets()
    rows, races, bad = [], [], []
    for rk, live_p, card_p in a.race:
        try:
            live = json.loads(Path(live_p).read_text(encoding="utf-8"))
            card = json.loads(Path(card_p).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            bad.append(f"{rk}: cannot read input ({e})")
            continue
        errs, info = race_checks(rk, live, card, vids, offsets)
        try:
            rendered = R.render_live(live, card)
        except (R.RenderError, KeyError, TypeError) as e:
            errs.append(f"render: {type(e).__name__}: {e}")
        if errs:
            bad += [f"{rk} ({live_p}): {e}" for e in errs]
            continue
        rows += rows_for(rk, live, rendered, render_tag)
        steps = rendered["steps"]
        ko_n, en_n = len(live["racecard"]["runners"]), len(card["runners"])
        races.append({"race_key": rk, "live_json": str(live_p), "live_sha256": sha256(live_p), "card": str(card_p),
                      "card_sha256": sha256(card_p), "configuration": live.get("configuration"),
                      "config": rendered["config"], "names": rendered["names"], "steps": len(steps),
                      "abstain_steps": sum(s["order_abstain"] for s in steps),
                      "card_runners": {"live_json": ko_n, "english_card": en_n}, **info})
    if bad:
        print(f"REFUSED: {len(bad)} problem(s)", file=sys.stderr)
        for b in bad[:200]:
            print("  " + b, file=sys.stderr)
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    man = {"adapter": ADAPTER_VERSION, "render_version": R.RENDER_VERSION, "render_en_sha256": render_sha,
           "to_adapter_sha256": sha256(__file__), "out": str(out), "out_sha256": sha256(out), "rows": len(rows),
           "races": races,
           "convert": f"uv run python -I -B team_model/convert.py convert {out} --out OUT_DIR --name NAME --model MODEL "
                      "--condition masked --gated"}
    man_path.write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    unverified = [r["race_key"] for r in races if r.get("video_check") != "match"]
    print(f"wrote {len(rows)} rows for {len(races)} races to {out} (render {render_tag})"
          + (f"; video not verified for {unverified}" if unverified else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
