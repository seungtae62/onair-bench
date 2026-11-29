"""Confirmed-fact lists per race for metrics v1 (notes/metrics_spec.md section 1) and the fact-claim matcher.

Provisional list (until the user's confirmed-information list arrives), built from official records:
  leader@c          every non-duplicate checkpoint c except FIN (FIN is covered by the winner fact)
  position@c k=2,3  at 4C and G1F (k=1 there is leader@c)
  lead_change@c     consecutive checkpoints whose top abreast groups share no runner (FIN included: G1F -> FIN)
  finish k=1,2,3    winner and placings 2-3 at FIN (official result, strict)
a_f = t_video_first of the fact's checkpoint (start_offset_s + official time of the first runner).

User facts file (JSONL, one fact per line; replaces the provisional list race by race):
  {"race_key": "1-20261101-01", "fact_id": "1-20261101-01:leader@S1F", "type": "leader",
   "payload": {...free-form...}, "a_f": 35.12,
   "matcher": {"kind": "position", "k": 1, "runners": [5], "finish": false, "checkpoint": "S1F"}}
  a_f is video time (s). matcher kinds:
    position     the claim states one of `runners` at position k (leads with one subject / top_k k=1 -> 1, rank k,
                 at a finish fact also wins -> 1 and finish_rank k); a multi-subject rank needs every subject in
                 `runners`. `runners` must already be the tie-aware candidates for position k. For k = 1 a
                 multi-subject "X and Y lead" matches when its subjects are exactly `runners` (the abreast top group).
    lead_change  the claim states one of `new` at position 1, or `subject` ahead of `object` with subject within `new`
                 and object within `old`.
    claim        generic: predicate in `predicates`, subject within `subjects`, k equal when given, object within
                 `objects` when given.
  `checkpoint` (optional) is used only by the judge-gated sensitivity column.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from judge import FINISH_PREDS, _ints, spans

MATCHER_KINDS = {"position", "lead_change", "claim"}
POSITION_CPS = ("4C", "G1F")  # top-3 positions (spec 1)


@dataclass(frozen=True)
class Fact:
    race_key: str
    fact_id: str
    type: str
    payload: dict
    a_f: float  # availability time, video clock (s)
    matcher: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, sort_keys=True)


def candidates(groups, k) -> list[int]:
    """Runners that can be at position k given abreast groups (some order inside a group makes it true)."""
    return sorted(r for r, (lo, hi, _) in spans(groups).items() if lo <= k <= hi)


def _top(groups):
    return set(groups[0]) if groups else set()


def provisional_facts(rt) -> list[Fact]:
    """rt: truth.RaceTruth (non-duplicate checkpoints, abreast groups). Empty for excluded / unaligned races."""
    if rt is None or rt.excluded or rt.start_offset_s is None or not rt.checkpoints:
        return []
    out = []

    def a(cp):
        return round(rt.start_offset_s + cp.t_race, 3)

    def pos_fact(cp, k, ftype):
        fin = cp.name == "FIN"
        runners = candidates(cp.groups, k)
        if not runners:
            return None
        tag = f"finish{k}" if fin else ("leader" if k == 1 else f"pos{k}") + f"@{cp.name}"
        return Fact(rt.race_key, f"{rt.race_key}:{tag}", ftype,
                    {"checkpoint": cp.name, "k": k, "runners": runners},
                    a(cp), {"kind": "position", "k": k, "runners": runners, "finish": fin, "checkpoint": cp.name})

    prev = None
    for cp in rt.checkpoints:
        n = sum(len(g) for g in cp.groups)
        if cp.name == "FIN":
            ks, ftype = range(1, min(3, n) + 1), "finish_position"
        else:
            ks = range(1, min(3, n) + 1) if cp.name in POSITION_CPS else range(1, 2)
            ftype = None
        for k in ks:
            f = pos_fact(cp, k, ftype or ("leader" if k == 1 else "position"))
            if f:
                out.append(f)
        if prev is not None and _top(prev.groups) and _top(cp.groups) and not (_top(prev.groups) & _top(cp.groups)):
            new, old = sorted(_top(cp.groups)), sorted(_top(prev.groups))
            out.append(Fact(rt.race_key, f"{rt.race_key}:lead_change@{cp.name}", "lead_change",
                            {"checkpoint": cp.name, "from_checkpoint": prev.name, "new": new, "old": old}, a(cp),
                            {"kind": "lead_change", "new": new, "old": old, "finish": cp.name == "FIN",
                             "checkpoint": cp.name}))
        prev = cp
    return out


def build_provisional(truth: dict, races) -> list[Fact]:
    return [f for rk in sorted(races) for f in provisional_facts(truth.get(rk))]


def load_facts(path) -> list[Fact]:
    """User facts file (schema in the module docstring); validated, sorted by race and a_f."""
    out, seen = [], set()
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        d = json.loads(line)
        miss = [k for k in ("race_key", "fact_id", "type", "a_f", "matcher") if k not in d]
        if miss:
            raise ValueError(f"{path}:{i + 1}: missing {miss}")
        m = d["matcher"]
        if m.get("kind") not in MATCHER_KINDS:
            raise ValueError(f"{path}:{i + 1}: matcher kind {m.get('kind')!r} not in {sorted(MATCHER_KINDS)}")
        if m["kind"] == "position" and (not isinstance(m.get("k"), int) or not m.get("runners")):
            raise ValueError(f"{path}:{i + 1}: position matcher needs int k and runners")
        if m["kind"] == "lead_change" and (not m.get("new") or not m.get("old")):
            raise ValueError(f"{path}:{i + 1}: lead_change matcher needs new and old")
        if m["kind"] == "claim" and (not m.get("predicates") or not m.get("subjects")):
            raise ValueError(f"{path}:{i + 1}: claim matcher needs predicates and subjects")
        if d["fact_id"] in seen:
            raise ValueError(f"{path}:{i + 1}: duplicate fact_id {d['fact_id']}")
        seen.add(d["fact_id"])
        out.append(Fact(d["race_key"], d["fact_id"], d["type"], d.get("payload") or {}, float(d["a_f"]), m))
    return sorted(out, key=lambda f: (f.race_key, f.a_f, f.fact_id))


def write_facts(facts, path):
    Path(path).write_text("".join(f.to_json() + "\n" for f in facts), encoding="utf-8")


# ---------------------------------------------------------------- claim -> fact matching


def positions(c) -> list[tuple[int, int, bool]]:
    """(saddle no., stated position, finish predicate) the claim states for single positions. leads / top_k k=1 only
    with one subject ("X and Y lead" states a set, not a position); rank and finish_rank for each subject."""
    pred, subj, k = c.get("predicate"), _ints(c.get("subject")), c.get("k")
    fin = pred in FINISH_PREDS
    if pred in ("leads", "wins") or (pred == "top_k" and k is not None and int(k) == 1):
        return [(subj[0], 1, fin)] if len(subj) == 1 else []
    if pred in ("rank", "finish_rank") and k is not None and int(k) >= 1:
        return [(s, int(k), fin) for s in subj]
    return []


def leads_set(c):
    """Subjects of a multi-subject 'X and Y lead' (leads, or top_k with k = number of subjects) as a set, else None."""
    pred, subj, k = c.get("predicate"), _ints(c.get("subject")), c.get("k")
    if len(subj) > 1 and (pred == "leads" or (pred == "top_k" and k is not None and int(k) == len(subj))):
        return set(subj)
    return None


def usable(c) -> bool:
    """Same static exclusions as judge.static_check: dropped running-only readings, unresolved / empty subjects."""
    return not c.get("_drop") and c.get("resolver") != "unresolved" and bool(_ints(c.get("subject")))


def matches(f: Fact, c) -> bool:
    """True when claim c states fact f correctly (the matcher encodes the tie-aware truth). Time is not checked here.
    Finish predicates (wins / finish_rank) match only finish facts; order predicates may match finish facts too."""
    if not usable(c):
        return False
    m = f.matcher
    kind, fin_fact = m["kind"], bool(m.get("finish"))
    pos = [p for p in positions(c) if fin_fact or not p[2]]
    if kind == "position":
        k, runners = int(m["k"]), set(m["runners"])
        if k == 1 and len(runners) > 1 and leads_set(c) == runners:
            return True  # "X and Y lead" naming exactly the abreast top group
        hits = [s for s, kk, _ in pos if kk == k]
        return bool(hits) and all(s in runners for s in hits)
    if kind == "lead_change":
        new, old = set(m["new"]), set(m["old"])
        if len(new) > 1 and leads_set(c) == new:
            return True
        first = [s for s, kk, _ in pos if kk == 1]
        if first and all(s in new for s in first):
            return True
        if c.get("predicate") == "ahead_of":
            subj, obj = set(_ints(c.get("subject"))), set(_ints(c.get("object")))
            return bool(subj) and bool(obj) and subj <= new and obj <= old
        return False
    if kind == "claim":
        if c.get("predicate") not in set(m["predicates"]):
            return False
        subj = set(_ints(c.get("subject")))
        if not subj <= set(m["subjects"]):
            return False
        if m.get("k") is not None and (c.get("k") is None or int(c["k"]) != int(m["k"])):
            return False
        if m.get("objects") is not None and not set(_ints(c.get("object"))) <= set(m["objects"]):
            return False
        return True
    raise ValueError(kind)
