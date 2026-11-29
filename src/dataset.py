"""Typed loader for the frozen ON-AIR release (data/release/<version>/), for baselines and the scorer.

    import sys; sys.path.insert(0, "src")
    from dataset import load_races
    for race in load_races("eval"):           # split from the release's splits.json
        race.card()                           # the ONLY race data a system under evaluation receives
        race.video_path, race.start_offset_s  # video time of official time T = start_offset_s + T
        for cp in race.scored_checkpoints:    # non-duplicate checkpoints, Seoul order S1F .. FIN
            cp.order                          # official order (saddle numbers), first = leader
        race.runners[0].hrNameEn              # race-card fields (pre-race) + result fields
        race.order_string("4C")               # KRA order string with abreast groups (truth.parse_groups)
        race.caption_words()                  # human reference: auto-caption words with video times

Leakage guard: systems under evaluation receive only Race.card() (pre-race card, saddle order, the same
fields as the harness card in commentary/racecard.py) plus the video. Every other Race field (runners,
checkpoints, order strings, furlong splits, win time, race_fields) is an answer-key label for the scorer.

Splits: as listed in splits.json (onair-v1: "eval" = the 52 usable pilot races); "all" = every race in the
release. Excluded races (e.g. 1-20261108-03, timing gap) are dropped unless include_excluded=True. load_races
checks splits.json against its manifest hash and the per-race split/excluded/touched in manifest.json against
splits.json (ValueError on any difference). Labels are read only from the release dir; videos from
data/raw/video/mp4 (override with env ONAIR_VIDEO_DIR).
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "data/release/onair-v1"
CP_SEQ = ("S1F", "1C", "2C", "3C", "G3F", "4C", "G1F", "FIN")


def _f(v: str) -> float | None:
    return float(v) if v not in ("", None) else None


def _i(v: str) -> int | None:
    return int(float(v)) if v not in ("", None) else None


@dataclass(frozen=True)
class CaptionWord:
    t: float  # video time (s) of the word in the YouTube auto captions
    w: str


ORDER_COL = {"S1F": "order_S-1F", "1C": "order_1코너", "2C": "order_2코너", "3C": "order_3코너", "4C": "order_4코너",
             "G1F": "order_G-1F"}


@dataclass(frozen=True)
class Runner:
    chulNo: int  # saddle number
    hrNo: str
    hrName: str
    hrNameEn: str
    # race card (known before the start)
    sex: str
    age: str
    wgBudam: float | None  # weight carried, kg
    wgBudam_mark: str  # prefix the page shows before the weight ("*"), API wgBudamBigo
    rating: int | None
    jkName: str
    jkAllowance: float | None  # apprentice allowance, kg (negative)
    trName: str
    owName: str
    owNo: str
    gear: str
    wgHr: str  # body weight "481(8)"
    winOdds: float | None  # final odds
    # result
    ord: int | None  # finishing position; None = unplaced
    ordBigo: str  # e.g. "unplaced:주행중지"
    diffUnit: str
    rcTime: float | None  # s


@dataclass(frozen=True)
class Checkpoint:
    name: str  # S1F, 1C, 2C, 3C, G3F, 4C, G1F, FIN
    seq: int
    order: tuple[int, ...]  # official order, saddle numbers, leader first
    t_race_first: float  # official cumulative time of the first runner (s)
    t_race_last: float
    t_video_first: float | None  # start_offset_s + t_race_first
    t_video_last: float | None
    duplicate_of: str  # "S1F" when the KRA times repeat S1F (not scored)
    ranks: dict[int, tuple[int | None, float | None]]  # saddle no -> (rank, cumulative time s)


@dataclass(frozen=True)
class CardRunner:
    """Pre-race runner fields of the harness card (commentary/racecard.py; its cap colour is not in the release)."""
    chulNo: int  # saddle number
    hrNameEn: str
    sex: str
    age: str
    wgBudam: float | None  # weight carried, kg
    winOdds: float | None  # final win odds (the harness card shows them); None with card(odds=False)


@dataclass(frozen=True)
class RaceCard:
    race_key: str
    rcDate: str  # YYYYMMDD
    rcNo: int
    post_time: str
    distance_m: int
    grade: str  # KRA class, e.g. "국6등급"
    weather: str
    track: str  # going and moisture, e.g. "다습 (10%)"
    runners: tuple[CardRunner, ...]  # saddle order


@dataclass(frozen=True)
class Race:
    race_key: str  # <meet>-<YYYYMMDD>-<race no>
    split: str | None
    excluded: bool
    excluded_reason: str
    touched: bool  # used repeatedly in model comparisons before the freeze
    video_id: str
    url: str
    mp4_sha256: str
    duration_s: float
    width: int
    height: int
    fps: float
    start_offset_s: float | None  # video time of the official start
    align_ok: bool
    clock_final: float | None
    win_time_s: float | None  # official winner time (FIN rank 1)
    distance_m: int
    grade: str
    weather: str
    track: str
    n_runners: int
    race_fields: dict  # all labels/races.csv columns (order strings, furlong splits, conditions)
    runners: tuple[Runner, ...]
    checkpoints: tuple[Checkpoint, ...]  # all timeline rows, in Seoul order
    human_reference: dict  # manifest entry: caption words/vtt paths + sha256, redistribute False

    def card(self, odds: bool = True) -> RaceCard:
        """The pre-race card: the only race data a system under evaluation receives. No result fields
        (finish order, times, margins, unplaced notes, order strings, furlong splits)."""
        f = self.race_fields
        return RaceCard(self.race_key, f["rcDate"], int(f["rcNo"]), f["post_time"], self.distance_m, self.grade,
                        self.weather, self.track,
                        tuple(CardRunner(r.chulNo, r.hrNameEn, r.sex, r.age, r.wgBudam, r.winOdds if odds else None)
                              for r in sorted(self.runners, key=lambda r: r.chulNo)))

    @property
    def video_path(self) -> Path:
        base = Path(os.environ.get("ONAIR_VIDEO_DIR", ROOT / "data/raw/video/mp4"))
        return base / f"{self.video_id}.mp4"

    @property
    def scored_checkpoints(self) -> tuple[Checkpoint, ...]:
        return tuple(c for c in self.checkpoints if not c.duplicate_of)

    @property
    def finish_order(self) -> tuple[int, ...]:
        return next(c.order for c in self.checkpoints if c.name == "FIN")

    def order_string(self, checkpoint: str) -> str | None:
        """Raw KRA order string with abreast groups (S1F, 1C, 2C, 3C, 4C, G1F); None for G3F/FIN or if absent.
        Parse with src/scoring/truth.parse_groups."""
        v = self.race_fields.get(ORDER_COL.get(checkpoint, ""), "")
        return v or None

    def caption_words(self, check_hash: bool = False) -> tuple[CaptionWord, ...]:
        """Human reference: YouTube auto-caption words with video times (not for redistribution)."""
        p = ROOT / self.human_reference["words_path"]
        data = p.read_bytes()
        if check_hash and hashlib.sha256(data).hexdigest() != self.human_reference["words_sha256"]:
            raise ValueError(f"{self.race_key}: {p} differs from the manifest")
        return tuple(CaptionWord(float(x["t"]), x["w"]) for x in json.loads(data))

    def video_time(self, t_race: float) -> float:
        """Video time of official race time t_race (no clock-graphic lag correction)."""
        if self.start_offset_s is None:
            raise ValueError(f"{self.race_key}: no alignment")
        return self.start_offset_s + t_race


def _rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_manifest(release: Path | str = RELEASE) -> dict:
    return json.loads((Path(release) / "manifest.json").read_text(encoding="utf-8"))


def config_problems(man: dict, cfg: dict) -> list[str]:
    """Differences between manifest.json (top level and per race split/excluded/touched) and the split config."""
    out = []
    excl, touched = cfg.get("excluded", {}), cfg.get("touched", [])
    for f, want in (("version", cfg.get("version")), ("splits", cfg["splits"]), ("excluded", excl),
                    ("touched", touched)):
        if man.get(f) != want:
            out.append(f"manifest {f} differs from splits.json")
    split_of = {k: s for s, keys in cfg["splits"].items() for k in keys}
    keys = [r["race_key"] for r in man["races"]]
    if len(keys) != len(set(keys)) or set(keys) != set(split_of) | set(excl):
        out.append("manifest races differ from the races in splits.json")
    for r in man["races"]:
        k = r["race_key"]
        want = {"split": split_of.get(k), "excluded": k in excl, "excluded_reason": excl.get(k, ""),
                "touched": k in touched}
        got = {f: r.get(f) for f in want}
        if got != want:
            out.append(f"{k}: manifest {got} != splits.json {want}")
    return out


def load_races(split: str = "eval", release: Path | str = RELEASE, include_excluded: bool = False) -> list[Race]:
    release = Path(release)
    man = load_manifest(release)
    cfg_bytes = (release / "splits.json").read_bytes()
    if hashlib.sha256(cfg_bytes).hexdigest() != man["files"].get("splits.json", {}).get("sha256"):
        raise ValueError(f"{release / 'splits.json'} differs from its manifest.json hash")
    bad = config_problems(man, json.loads(cfg_bytes))
    if bad:
        raise ValueError(f"{release}: manifest.json disagrees with splits.json: {bad[:5]}")
    splits = set(man["splits"]) | {"all"}
    if split not in splits:
        raise ValueError(f"unknown split {split!r}; release has {sorted(splits)}")
    lab = release / "labels"
    races = {r["race_key"]: r for r in _rows(lab / "races.csv")}
    runners: dict[str, list[dict]] = {}
    for r in _rows(lab / "runners.csv"):
        runners.setdefault(r["race_key"], []).append(r)
    ranks: dict[tuple[str, str], dict[int, tuple[int | None, float | None]]] = {}
    for r in _rows(lab / "checkpoints.csv"):
        ranks.setdefault((r["race_key"], r["checkpoint"]), {})[int(r["chulNo"])] = (_i(r["rank"]), _f(r["acc_time_s"]))
    timeline: dict[str, list[dict]] = {}
    for r in _rows(lab / "checkpoint_timeline.csv"):
        timeline.setdefault(r["race_key"], []).append(r)

    out = []
    for m in man["races"]:
        if split != "all" and m["split"] != split:
            continue
        if m["excluded"] and not include_excluded:
            continue
        k = m["race_key"]
        rr = races[k]
        cps = tuple(
            Checkpoint(t["checkpoint"], int(t["seq"]), tuple(int(x) for x in t["order"].split()),
                       float(t["t_race_first"]), float(t["t_race_last"]), _f(t["t_video_first"]),
                       _f(t["t_video_last"]), t["duplicate_of"], ranks.get((k, t["checkpoint"]), {}))
            for t in sorted(timeline.get(k, []), key=lambda t: int(t["seq"])))
        run = tuple(
            Runner(int(u["chulNo"]), u["hrNo"], u["hrName"], u["hrNameEn"], u["sex"], u["age"],
                   _f(u["wgBudam"].lstrip("*")), "*" if u["wgBudam"].startswith("*") else "", _i(u["rating"]), u["jkName"], _f(u["jkAllowance"]), u["trName"], u["owName"], u["owNo"],
                   u["gear"], u["wgHr"], _f(u["winOdds"]), _i(u["ord"]), u["ordBigo"], u["diffUnit"],
                   _f(u["rcTime"]))
            for u in sorted(runners.get(k, []), key=lambda u: int(u["chulNo"])))
        out.append(Race(
            k, m["split"], m["excluded"], m["excluded_reason"], m["touched"], m["video_id"], m["url"],
            m["mp4_sha256"], m["duration_s"], m["width"], m["height"], m["fps"], m["start_offset_s"], m["align_ok"],
            m["clock_final"], m["win_time_s"], int(rr["rcDist"]), rr["rank"], rr["weather"], rr["track"], int(rr["n_runners"]),
            dict(rr), run, cps, m.get("human_reference", {})))
    return out
