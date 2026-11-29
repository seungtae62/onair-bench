"""Race facts for the generator: video window from the alignment and a pre-race card (no result fields)."""

import csv
import os
import re
from pathlib import Path

# repository root; run.py exports ONAIR_ROOT so code snapshots replayed from a run dir read the same tables
ROOT = Path(os.environ.get("ONAIR_ROOT") or Path(__file__).resolve().parents[1])
PROCESSED = ROOT / "data/processed"
VIDEO_DIR = Path(os.environ.get("ONAIR_VIDEO_DIR", ROOT / "data/raw/video/mp4"))  # as src/dataset.py

SEX = {"거": "gelding", "수": "colt/horse", "암": "filly/mare"}
WEATHER = {"맑음": "Sunny", "흐림": "Cloudy", "비": "Rain"}
GOING = {"양호": "Good", "다습": "Wet"}


def _rows(path, race_key=None, key="race_key"):
    with open(path, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if race_key is None or r[key] == race_key]


def _one(rows, what):
    if len(rows) != 1:
        raise ValueError(f"expected one {what} row, got {len(rows)}")
    return rows[0]


def class_en(s):
    m = re.fullmatch(r"(?:국|혼)?(\d)등급", s or "")
    if m:
        return f"Class {m.group(1)}"
    return "Open" if (s or "").endswith("OPEN") else ""


def load_race(race_key, processed=PROCESSED, video_dir=VIDEO_DIR):
    """Video id, official start in video time, official winner time and the runners (pre-race fields only)."""
    vi = _one(_rows(processed / "video_index.csv", race_key), "video_index")
    al = _one(_rows(processed / "video_alignment.csv", vi["video_id"], key="video_id"), "video_alignment")
    race = _one(_rows(processed / "records/races.csv", race_key), "races")
    runners = _rows(processed / "records/runners.csv", race_key)
    caps = {int(r["saddle_no"]): r["cap_color"] for r in _rows(processed / "cap_colors.csv")}
    times = [float(r["rcTime"]) for r in runners if r["rcTime"] and r["ord"]]
    if not times:
        raise ValueError(f"{race_key}: no official finish time")
    start = float(al["start_offset_s"])
    win = min(times)
    going = race["track"] or ""
    moist = re.search(r"\((\d+)%\)", going)
    return {
        "race_key": race_key,
        "video_id": vi["video_id"],
        "video_path": video_dir / f"{vi['video_id']}.mp4",
        "start_offset_s": start,
        "win_time_s": win,
        "finish_video_s": round(start + win, 3),
        "alignment": dict(al),
        "video_index_row": dict(vi),
        "date": race["rcDate"],
        "race_no": int(race["rcNo"]),
        "distance_m": int(race["rcDist"]),
        "class": class_en(race["rank"]),
        "weather": WEATHER.get(race["weather"], ""),
        "going": GOING.get(going.split(" ")[0], ""),
        "moisture_pct": int(moist.group(1)) if moist else None,
        "post_time": race["post_time"],
        "runners": sorted(
            ({
                "no": int(r["chulNo"]),
                "name": r["hrNameEn"],
                "sex": SEX.get(r["sex"], ""),
                "age": int(r["age"].rstrip("세")) if r["age"].rstrip("세").isdigit() else None,
                "weight_kg": r["wgBudam"],
                "win_odds": r["winOdds"],
                "cap": caps.get(int(r["chulNo"]), "unknown"),
            } for r in runners),
            key=lambda x: x["no"],
        ),
    }


def race_card(race, odds=True):
    """Plain-text card a caller would have before the off. Never includes finish order, margins or times."""
    d = race["date"]
    head = [
        f"Seoul Racecourse, Korea. Race {race['race_no']}, {d[:4]}-{d[4:6]}-{d[6:]}, post time {race['post_time']}.",
        f"{race['distance_m']} m on dirt, left-handed track. {race['class'] or 'Handicap'}. {len(race['runners'])} runners.",
    ]
    cond = ", ".join(x for x in [race["weather"], race["going"] and f"going {race['going']}",
                                 race["moisture_pct"] is not None and f"moisture {race['moisture_pct']}%"] if x)
    if cond:
        head.append(f"Conditions: {cond}.")
    cols = ["No.", "Horse", "Sex, age", "Weight", "Cap colour"] + (["Win odds"] if odds else [])
    lines = [" | ".join(cols)]
    for r in race["runners"]:
        row = [str(r["no"]), r["name"], f"{r['sex']}, {r['age']}", f"{r['weight_kg']} kg", r["cap"]]
        lines.append(" | ".join(row + ([r["win_odds"]] if odds else [])))
    return "\n".join(head + [""] + lines)
