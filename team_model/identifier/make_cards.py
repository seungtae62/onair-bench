"""Race cards for the team identifier (v12 live_run.py) from the release's pre-race card, one JSON per eval race.

usage (from the repository root):
  uv run python -I -B team_model/identifier/make_cards.py --out results/<YYYYMMDD-HHMM>-team-v12-cards \
      [--races KEY,KEY] [--check-videos]

Writes <out>/<race_key>.json in the teammate format {date, place, race, distance, runners: [{number, name}]},
<out>/races.tsv (race_key, mp4, mp4_sha256 from the release manifest) and <out>/SHA256SUMS (sha256sum -c format).
Source: dataset.Race.card(odds=False), the only race data a system under evaluation receives. Runners are in saddle
order (labels/runners.csv rows are in finish order); names are hrNameEn in title case. live_run.py says `place` only
inside its Korean sentence patterns ("{place} {race}경주 {distance}m"), so the Seoul meet is written as "서울".
--check-videos hashes each race's mp4 (ONAIR_VIDEO_DIR, default data/raw/video/mp4) against the manifest.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from dataset import load_manifest, load_races  # noqa: E402

PLACE = {"1": "서울"}  # race_key meet code -> place as live_run.py's Korean patterns say it
CARD_KEYS = ("date", "place", "race", "distance", "runners")
RUNNER_KEYS = ("number", "name")


def title(name: str) -> str:
    """'MR.CARA' -> 'Mr.Cara', 'K-QUEEN' -> 'K-Queen' (apostrophes stay inside a word)."""
    return re.sub(r"[A-Za-z]+(?:'[A-Za-z]+)*", lambda m: m.group(0).capitalize(), " ".join(name.split()))


def card_json(race) -> dict:
    c = race.card(odds=False)
    meet = race.race_key.split("-")[0]
    if meet not in PLACE:
        raise ValueError(f"{race.race_key}: no place name for meet {meet!r}")
    numbers = [r.chulNo for r in c.runners]
    if numbers != sorted(set(numbers)) or len(numbers) != race.n_runners:
        raise ValueError(f"{race.race_key}: card runners not in saddle order or not {race.n_runners}: {numbers}")
    if any(r.winOdds is not None for r in c.runners) or any(not r.hrNameEn.strip() for r in c.runners):
        raise ValueError(f"{race.race_key}: card carries odds or a runner without an English name")
    out = {"date": f"{c.rcDate[:4]}-{c.rcDate[4:6]}-{c.rcDate[6:]}", "place": PLACE[meet], "race": c.rcNo,
           "distance": c.distance_m, "runners": [{"number": r.chulNo, "name": title(r.hrNameEn)} for r in c.runners]}
    # allowlist: nothing but the pre-race fields above can reach the model
    assert tuple(out) == CARD_KEYS and all(tuple(r) == RUNNER_KEYS for r in out["runners"])
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--races", help="comma-separated eval race keys (default: all eval races)")
    ap.add_argument("--check-videos", action="store_true", help="hash each mp4 against the release manifest")
    a = ap.parse_args(argv)
    races = load_races("eval")
    by_key = {r.race_key: r for r in races}
    if a.races:
        keys = [k.strip() for k in a.races.split(",") if k.strip()]
        excluded = {r.race_key for r in load_races("all", include_excluded=True) if r.excluded}
        bad = [f"{k}: excluded from the release" if k in excluded else f"{k}: not an eval race"
               for k in keys if k not in by_key]
        if bad or len(keys) != len(set(keys)):
            print("refused:", "; ".join(bad) or "duplicate race keys", file=sys.stderr)
            return 1
        races = [by_key[k] for k in keys]
    mp4_of = {m["race_key"]: Path(m["mp4"]).name for m in load_manifest()["races"]}
    problems = []
    for r in races:
        if mp4_of[r.race_key] != f"{r.video_id}.mp4":
            problems.append(f"{r.race_key}: manifest mp4 {mp4_of[r.race_key]} != {r.video_id}.mp4")
        elif a.check_videos:
            p = r.video_path
            if not p.is_file():
                problems.append(f"{r.race_key}: missing {p}")
            elif sha256(p) != r.mp4_sha256:
                problems.append(f"{r.race_key}: {p} differs from the manifest sha256")
    if problems:
        print("refused:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    cards = {r.race_key: card_json(r) for r in races}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sums = []
    for r in races:
        p = out / f"{r.race_key}.json"
        p.write_text(json.dumps(cards[r.race_key], indent=1) + "\n", encoding="ascii")  # ASCII escapes: any locale reads it
        sums.append(f"{sha256(p)}  {p.name}")
    tsv = out / "races.tsv"
    tsv.write_text("race_key\tmp4\tmp4_sha256\n" + "".join(f"{r.race_key}\t{r.video_id}.mp4\t{r.mp4_sha256}\n" for r in races),
                   encoding="utf-8")
    sums.append(f"{sha256(tsv)}  {tsv.name}")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"{len(races)} cards, races.tsv and SHA256SUMS written to {out}" + (" (videos checked)" if a.check_videos else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
