"""Official truth per race for claim scoring: checkpoint orders with abreast groups, finish order,
and a continuous per-runner progress model.

Truth conventions (see notes/pipeline_design.md section 3):
- Checkpoints: non-duplicate rows of data/processed/checkpoint_timeline.csv. The order at a checkpoint
  is a list of abreast groups (any order inside a group is official). Groups come from the races.csv
  order_* strings for S1F/1C/2C/3C/4C/G1F ('^' = leader of a group, so a singleton), from equal
  cumulative times at G3F (no order string), and are strict singletons at FIN (official result).
- Unplaced runners (runners.csv ordBigo, no rank anywhere) are not part of any official order; the KRA
  strings list them after a '·'. Claims about them at checkpoints are unverifiable.
- Time: official cumulative time T happens at video time start_offset_s + T - label_lag_s.
- Continuous truth: per-runner distance(time) interpolated linearly through (0 m, 0 s) and the
  runner's own checkpoint times at S1F = 200 m, G3F = D - 600, G1F = D - 200, FIN = D, plus corners
  whose distance is estimated from the leader furlong-split curve (races.csv furlong_acc) at the time
  the corner's first runner passed it (corners="est"), or without corners (corners="skip").
  Every runner passes a corner at the same distance, so the corner order is kept whatever that
  distance is. Beyond FIN the last segment speed is extrapolated.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data/processed"
CP_SEQ = ["S1F", "1C", "2C", "3C", "G3F", "4C", "G1F", "FIN"]
CORNERS = {"1C", "2C", "3C", "4C"}
ORDER_COL = {"S1F": "order_S-1F", "1C": "order_1코너", "2C": "order_2코너", "3C": "order_3코너",
             "4C": "order_4코너", "G1F": "order_G-1F"}
EXCLUDED_RACES = {"1-20261108-03": "timing gap vs video (notes/data_inventory.md section 4)"}


def parse_groups(order_str: str) -> list[list[int]]:
    """'(^5,6,10,11),4-(3,7,8),(1,2),9 ·8' -> [[5],[6,10,11],[4],[3,7,8],[1,2],[9]].

    '^' marks the leader of a parenthesised group (a singleton ahead of the rest); gap marks
    (',', '-', '=', '≡') only separate groups; everything after '·' (unplaced runners) is dropped."""
    groups = []
    main = order_str.split("·")[0]
    for grp, single in re.findall(r"\(([^)]*)\)|(\^?\d+)", main):
        toks = re.findall(r"\^?\d+", grp) if grp else [single]
        lead = [int(x[1:]) for x in toks if x.startswith("^")]
        rest = [int(x.lstrip("^")) for x in toks if not x.startswith("^")]
        groups += [g for g in (lead, rest) if g]
    return groups


def time_tie_groups(order: list[int], times: dict[int, float], tie_s: float = 0.0) -> list[list[int]]:
    """Consecutive runners whose time is within tie_s of the group's first runner form one group."""
    groups: list[list[int]] = []
    for r in order:
        if groups and times[r] - times[groups[-1][0]] <= tie_s + 1e-9:
            groups[-1].append(r)
        else:
            groups.append([r])
    return groups


def fmt_groups(groups) -> str:
    return " ".join(str(g[0]) if len(g) == 1 else "(" + " ".join(map(str, g)) + ")" for g in groups)


def _mmss(s: str) -> float:
    m, sec = s.split(":")
    return int(m) * 60 + float(sec)


@dataclass
class Checkpoint:
    name: str
    seq: int
    t_race: float  # official time of the first runner (s)
    groups: list[list[int]]
    group_source: str
    times: dict[int, float]
    order: list[int] = field(default_factory=list)  # strict official rank order


@dataclass
class Curve:
    dists: np.ndarray  # m, strictly increasing, starts at 0
    times: np.ndarray  # s, strictly increasing, starts at 0

    def pos(self, t):
        """Distance at race time t (array ok); linear extrapolation after the last point."""
        d = np.interp(t, self.times, self.dists)
        v = (self.dists[-1] - self.dists[-2]) / (self.times[-1] - self.times[-2])
        return np.where(np.asarray(t) > self.times[-1], self.dists[-1] + v * (np.asarray(t) - self.times[-1]), d)

    def time_at(self, d: float) -> float:
        """Race time at distance d (scalar); linear extrapolation after the last point."""
        if d >= self.dists[-1]:
            v = (self.dists[-1] - self.dists[-2]) / (self.times[-1] - self.times[-2])
            return float(self.times[-1] + (d - self.dists[-1]) / v)
        i = max(1, bisect_right(self.dists.tolist(), d))
        d0, d1, t0, t1 = self.dists[i - 1], self.dists[i], self.times[i - 1], self.times[i]
        return float(t0 + (d - d0) / (d1 - d0) * (t1 - t0))


@dataclass
class RaceTruth:
    race_key: str
    video_id: str | None
    start_offset_s: float | None
    distance: int
    field: set[int]
    ranked: set[int]
    unranked: set[int]
    checkpoints: list[Checkpoint]
    finish_ord: dict[int, int | None]
    unplaced_note: dict[int, str]
    excluded: str | None = None
    align_ok: bool = True  # checkpoint_timeline.csv align_ok (clock_final within 0.5 s of the winner time)
    curves: dict[int, Curve] = field(default_factory=dict)
    corner_dist: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def t_first_cp(self) -> float:
        return self.checkpoints[0].t_race

    @property
    def win_time(self) -> float:
        return next(c.t_race for c in self.checkpoints if c.name == "FIN")

    def next_checkpoint(self, cp: Checkpoint) -> Checkpoint | None:
        later = [c for c in self.checkpoints if c.seq > cp.seq]
        return later[0] if later else None

    def prev_checkpoint(self, cp: Checkpoint) -> Checkpoint | None:
        earlier = [c for c in self.checkpoints if c.seq < cp.seq]
        return earlier[-1] if earlier else None


def _cp_distance(name: str, dist: int) -> float | None:
    return {"S1F": 200.0, "G3F": dist - 600.0, "G1F": dist - 200.0, "FIN": float(dist)}.get(name)


def _build_curves(rt: RaceTruth, race_row, corners: str) -> None:
    # leader furlong-split curve: (0, 0) + furlong_dists / furlong_acc
    ld = [0.0] + [float(x) for x in str(race_row["furlong_dists"]).split()]
    lt = [0.0] + [_mmss(x) for x in str(race_row["furlong_acc"]).split()]
    cp_d = {}
    for c in rt.checkpoints:
        d = _cp_distance(c.name, rt.distance)
        if d is None and corners == "est" and c.name in CORNERS:
            d = float(np.interp(c.t_race, lt, ld))
            rt.corner_dist[c.name] = round(d, 1)
        if d is not None:
            cp_d[c.name] = d
    usable = [c for c in rt.checkpoints if c.name in cp_d]
    for r in sorted(rt.ranked):
        pts = sorted({(cp_d[c.name], c.times[r]) for c in usable if r in c.times})
        dists, times = [0.0], [0.0]
        for d, t in pts:
            if d > dists[-1] and t > times[-1]:
                dists.append(d)
                times.append(t)
            else:
                rt.notes.append(f"runner {r}: dropped non-monotone point d={d} t={t}")
        rt.curves[r] = Curve(np.array(dists), np.array(times))


def load_truth(proc: Path = PROC, corners: str = "est") -> dict[str, RaceTruth]:
    tl = pd.read_csv(proc / "checkpoint_timeline.csv", dtype={"race_key": str, "video_id": str, "duplicate_of": str})
    tl["duplicate_of"] = tl.duplicate_of.fillna("")
    tl["video_id"] = tl.video_id.fillna("")
    races = pd.read_csv(proc / "records/races.csv", dtype={"race_key": str}).set_index("race_key")
    cps = pd.read_csv(proc / "records/checkpoints.csv", dtype={"race_key": str})
    runners = pd.read_csv(proc / "records/runners.csv", dtype={"race_key": str})
    out: dict[str, RaceTruth] = {}
    for key, rr in runners.groupby("race_key"):
        field_ = {int(x) for x in rr.chulNo}
        finish_ord = {int(c): (int(o) if pd.notna(o) else None) for c, o in zip(rr.chulNo, rr.ord)}
        unplaced = {int(c): str(b) for c, b, o in zip(rr.chulNo, rr.ordBigo, rr.ord) if pd.isna(o)}
        rcp = cps[(cps.race_key == key)].dropna(subset=["rank"])
        ranked = {int(x) for x in rcp.chulNo}
        tlr = tl[(tl.race_key == key)]
        tlr = tlr[tlr.duplicate_of.astype(str).str.strip() == ""].sort_values("seq")
        video = tlr.video_id.iloc[0] if len(tlr) and tlr.video_id.iloc[0] else None
        off = float(tlr.start_offset_s.iloc[0]) if len(tlr) and pd.notna(tlr.start_offset_s.iloc[0]) else None
        rt = RaceTruth(key, video, off, int(races.loc[key, "rcDist"]), field_, ranked, field_ - ranked,
                       [], finish_ord, unplaced, EXCLUDED_RACES.get(key),
                       bool(tlr.align_ok.iloc[0]) if len(tlr) else False)
        for _, row in tlr.iterrows():
            c = row.checkpoint
            g = rcp[rcp.checkpoint == c].sort_values("rank")
            order = [int(x) for x in g.chulNo]
            times = {int(a): float(b) for a, b in zip(g.chulNo, g.acc_time_s)}
            if c == "FIN":
                groups, src = [[r] for r in order], "strict"
            elif c in ORDER_COL and isinstance(races.loc[key, ORDER_COL[c]], str):
                groups, src = parse_groups(races.loc[key, ORDER_COL[c]]), "order_string"
                flat = [r for grp in groups for r in grp]
                pos = {r: i for i, grp in enumerate(groups) for r in grp}
                if sorted(flat) != sorted(order) or any(pos[a] > pos[b] for a, b in pairwise(order)):
                    rt.notes.append(f"{c}: order string disagrees with ranks, using time ties")
                    groups, src = time_tie_groups(order, times), "time_ties"
            else:
                groups, src = time_tie_groups(order, times), "time_ties"
            rt.checkpoints.append(Checkpoint(c, int(row.seq), float(row.t_race_first), groups, src, times, order))
        if rt.checkpoints and "FIN" in [c.name for c in rt.checkpoints]:
            _build_curves(rt, races.loc[key], corners)
        out[key] = rt
    return out


class ContinuousOrder:
    """Estimated running order with abreast groups on a fixed time grid for one race."""

    def __init__(self, rt: RaceTruth, tie_s: float = 0.1, step: float = 0.1, horizon_s: float = 5.0):
        self.rt, self.tie_s, self.step = rt, tie_s, step
        self.t0 = rt.t_first_cp
        self.t_valid_end = rt.win_time
        last = max(float(c.times[-1]) for c in rt.curves.values())
        self.grid = np.arange(self.t0, max(last, self.t_valid_end) + horizon_s + step, step)
        self.runners = sorted(rt.curves)
        self.pos = np.stack([rt.curves[r].pos(self.grid) for r in self.runners], axis=1)
        self._groups: dict[int, list[list[int]]] = {}

    def index(self, t: float) -> int | None:
        i = round((t - self.t0) / self.step)
        return i if 0 <= i < len(self.grid) else None

    def groups_at_index(self, i: int) -> list[list[int]]:
        if i not in self._groups:
            tau = self.grid[i]
            p = self.pos[i]
            order = [self.runners[j] for j in np.argsort(-p, kind="stable")]
            groups: list[list[int]] = []
            head_d = None
            for r in order:
                if groups and self.rt.curves[r].time_at(head_d) - tau <= self.tie_s + 1e-9:
                    groups[-1].append(r)
                else:
                    groups.append([r])
                    head_d = float(p[self.runners.index(r)])
            self._groups[i] = groups
        return self._groups[i]

    def strict_order(self, i: int) -> list[int]:
        return [self.runners[j] for j in np.argsort(-self.pos[i], kind="stable")]

    def margins(self, i: int) -> dict[int, float]:
        """Leader: time for the 2nd to reach the leader's position; others: time to reach the runner ahead."""
        tau, order = self.grid[i], self.strict_order(i)
        p = {r: float(self.pos[i][self.runners.index(r)]) for r in order}
        out = {}
        for j, r in enumerate(order):
            if j == 0:
                out[r] = self.rt.curves[order[1]].time_at(p[r]) - tau if len(order) > 1 else 0.0
            else:
                out[r] = self.rt.curves[r].time_at(p[order[j - 1]]) - tau
        return out

    def valid_indices(self, lo: float, hi: float) -> list[int]:
        """Grid indices with lo <= tau <= hi inside [first checkpoint, winner finish]."""
        lo, hi = max(lo, self.t0), min(hi, self.t_valid_end)
        if hi < lo - 1e-9:
            return []
        i0 = int(np.ceil((lo - self.t0) / self.step - 1e-9))
        i1 = int(np.floor((hi - self.t0) / self.step + 1e-9))
        if i0 > i1:  # window narrower than the grid step: nearest grid time
            i0 = i1 = min(max(round(((lo + hi) / 2 - self.t0) / self.step), 0), len(self.grid) - 1)
        return list(range(max(i0, 0), min(i1, len(self.grid) - 1) + 1))
