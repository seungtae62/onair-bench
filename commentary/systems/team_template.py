"""Template for the team's own model as a harness plugin (run.py mode `sys:<name>`; contract: systems/base.py).

Copy this file to commentary/systems/<name>.py (lower-case module name = system name; the harness loads plugins only
from this directory and snapshots it into every run dir, so `run.py verify` can replay the steps), then replace
read_front() and the line choice in step() with the team model. team_model/README.md has the run and scoring commands.

As shipped it is a deterministic, LLM-free dummy that shows the confidence-gate contract of the CIU metric:
- each step takes the newest order-stream row in ctx.feed (the official-checkpoint oracle stub with --oracle-stream,
  the shared order stream with --stream) and, when its top-3 confidence is >= `threshold`, asserts the top three;
- otherwise it says one confirmed pre-race fact (prompts/systems/confirmed_sheets.txt, built from data/interim/sheets;
  race-level facts, and participant facts only about the top three of the newest reading) or, without a sheet, one
  race-card colour line, at most one every `min_gap_s` seconds, each line once per race;
- every step logs meta {"order_abstain": bool, "gate": {...}}. A source declared gated (metrics_v1.py --gated SOURCE)
  must carry order_abstain on every step; the lines of order_abstain steps are its CIU units. Silent steps (no line)
  count as silent whatever the flag.
Plugin rules (systems/base.py): no wall clock, no unseeded randomness, no network, no official records; every model
call goes through ctx.call so it is logged, charged to the budget and replayed by verify.
"""

from . import fallback
from .base import Line, StepResult, System as Base
from .floor_colour import colour_lines
from .oracle_template import order_line


def front_conf(row):
    """Top-3 confidence of one stream row: row top3_conf, else the lowest unit conf of the first three saddle numbers
    (no conf recorded = 1.0; an unidentified slot or fewer than three = 0.0), as src/scoring/metrics_v1.top3_conf."""
    if row.get("top3_conf") is not None:
        return float(row["top3_conf"])
    conf = {u.get("saddle_no"): u.get("conf") for u in row.get("units") or [] if u.get("saddle_no") is not None}
    front = list(row.get("order") or [])[:3]
    if len(front) < 3:
        return 0.0
    return min(0.0 if n is None else 1.0 if conf.get(n) is None else float(conf[n]) for n in front)


class System(Base):
    uses_llm = False  # True once step() calls ctx.call (the run then needs --backend / --model and a budget)
    needs_frames = False  # True for a model that reads ctx.frames (the race video must then be present)
    needs_feed = True  # reads ctx.feed (order stream)
    default_params = {"threshold": 0.5, "min_gap_s": 2.5}
    est_per_step = {"calls": 0, "images": 0, "prompt_chars": 0, "out_tokens": 0}

    def __init__(self, params=None):
        super().__init__(params)
        if not 0.0 <= float(self.params["threshold"]) <= 1.0 or not float(self.params["min_gap_s"]) >= 0:
            raise ValueError("threshold must be in [0, 1] and min_gap_s >= 0")
        self.sheets = fallback.load_sheets()  # read once at init; None when the sheets file is absent
        if self.sheets:
            self.prompt_files = tuple(self.prompt_files) + (fallback.SHEETS_NAME,)  # hashed into config.json
        self.facts, self.said, self.last_fact_t, self.front = None, set(), None, ()

    def inventory(self, ctx):
        """[(id, text, about)]: sheet facts (race-level first; about = saddle numbers of a participant fact), else the
        race-card colour lines."""
        sheet = fallback.sheet_for(self.sheets, ctx.race.race_key)
        if sheet:
            return [(x["id"], x["text"], tuple(x["about"])) for x in fallback.sheet_lines(sheet)]
        return [(f"card:{i}", t, ()) for i, t in enumerate(colour_lines(ctx.race.card))]

    def read_front(self, ctx):
        """(order, confidence, finish) of the newest reading this step, or None. Replace with the team's perception."""
        rows = [r for r in ctx.feed if r.get("order")]
        if not rows:
            return None
        row = rows[-1]
        return [n for n in row["order"] if n is not None], front_conf(row), bool(row.get("finish_line"))

    def step(self, ctx):
        if self.facts is None:
            self.facts = self.inventory(ctx)
        names = {r["no"]: r["name"] for r in ctx.race.card["runners"]}
        threshold = float(self.params["threshold"])
        reading = self.read_front(ctx)
        if reading is not None:
            self.front = tuple(reading[0][:3])  # runners of the newest reading (participant facts only about them)
        gate = {"threshold": threshold, "conf": None if reading is None else round(reading[1], 4)}
        if reading is not None and reading[1] >= threshold:
            order, _, finish = reading
            text = order_line(order, names, finish)
            if text:
                return StepResult([Line(text, "claim", confidence=round(reading[1], 4))],
                                  meta={"order_abstain": False, "gate": {**gate, "route": "order"}})
        due = self.last_fact_t is None or ctx.t_dispatch - self.last_fact_t >= float(self.params["min_gap_s"]) - 1e-9
        fresh = [(i, t) for i, t, about in self.facts if i not in self.said and set(about) <= set(self.front)]
        if due and fresh and ctx.t_dispatch >= ctx.race.start_offset_s - 1e-9:
            fid, text = fresh[0]
            self.said.add(fid)
            self.last_fact_t = ctx.t_dispatch
            return StepResult([Line(text, "fallback")],
                              meta={"order_abstain": True, "gate": {**gate, "route": "fact", "fact": fid}})
        return StepResult([], meta={"order_abstain": True, "gate": {**gate, "route": "silent"}})
