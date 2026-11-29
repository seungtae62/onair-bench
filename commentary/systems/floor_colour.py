"""Floor: race-card colour lines at a fixed interval, no order claims, no LLM (notes/baselines_plan.md, Floor).

From the off (start_offset_s) on, one line every `interval_s` seconds of video, cycling through the race facts and then
each runner in saddle order ("Number 3, Golden Star, a 4-year-old gelding carrying 55 kg, white cap."). Lines name
horses only by card facts: no position, no move, no result word. Under --realtime dynamic the next step is asked for
at the next due time (next_dispatch_at); offline a line goes out at the first chunk end at or after each due time.
"""

from .base import Line, StepResult, System as Base

AGE_WORDS = {2: "2-year-old", 3: "3-year-old", 4: "4-year-old", 5: "5-year-old", 6: "6-year-old", 7: "7-year-old"}


def race_line(card):
    cls = card.get("class") or "Handicap"
    cond = ", ".join(x for x in (card.get("weather"), card.get("going") and f"going {card['going']}") if x)
    out = f"Race {card['race_no']} at Seoul, {card['distance_m']} metres on the dirt, {cls}, {len(card['runners'])} " \
          "runners"
    return out + (f"; {cond.lower()}." if cond else ".")


def runner_line(r):
    sex = (r.get("sex") or "").split("/")[0] or "runner"
    age = AGE_WORDS.get(r.get("age"), f"{r['age']}-year-old" if r.get("age") else "")
    cap = r.get("cap") if r.get("cap") not in (None, "", "unknown") else None
    desc = " ".join(x for x in (f"a {age}" if age else "a", sex) if x)
    out = f"Number {r['no']}, {r['name']}, {desc} carrying {r['weight_kg']} kg"
    return out + (f", {cap} cap." if cap else ".")


def colour_lines(card):
    """The card's colour inventory in a fixed order: the race line, then one line per runner by saddle number."""
    return [race_line(card)] + [runner_line(r) for r in sorted(card["runners"], key=lambda r: r["no"])]


class System(Base):
    uses_llm = False
    needs_frames = False
    needs_feed = False
    default_params = {"interval_s": 5.0, "from_off_s": 0.0}  # first line at the off + from_off_s
    est_per_step = {"calls": 0, "images": 0, "prompt_chars": 0, "out_tokens": 0}

    def __init__(self, params=None):
        super().__init__(params)
        if not float(self.params["interval_s"]) > 0:
            raise ValueError("interval_s must be > 0")
        self.due, self.i, self.lines = None, 0, None

    def step(self, ctx):
        if self.due is None:
            self.due = ctx.race.start_offset_s + float(self.params["from_off_s"])
            self.lines = colour_lines(ctx.race.card)
        out = []
        if ctx.t_dispatch >= self.due - 1e-9:
            out.append(Line(self.lines[self.i % len(self.lines)], "colour"))
            self.i += 1
            while self.due <= ctx.t_dispatch + 1e-9:  # one line per step; missed due times are not caught up
                self.due += float(self.params["interval_s"])
        return StepResult(out, next_dispatch_at=round(self.due, 3), meta={"due": round(self.due, 3), "i": self.i})
