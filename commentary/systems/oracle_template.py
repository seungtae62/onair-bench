"""Upper bound (a): deterministic template on the official checkpoint orders, no LLM (notes/baselines_plan.md, Upper).

The feed is the harness's official-checkpoint stub (run.py stub_stream, no --stream): each checkpoint order is revealed
at the first horse's crossing of that checkpoint (t_video_first), the full finishing order as the winner crosses
(oracle). On a new reading the step says the top three ("Number 5 Name leads, number 3 Name is second, number 8 Name
is third."; at the finish "Number 5 Name wins, ..."), and attaches the order as `state`. Between checkpoints it holds
the last state (every line carries it) and speaks race-card colour lines (floor_colour inventory) every interval_s.
"""

from .base import Line, StepResult, System as Base
from .floor_colour import colour_lines

ORDINALS = {2: "second", 3: "third", 4: "fourth"}


def order_line(order, names, finish, top=3):
    head = order[:top]
    if not head:
        return ""
    who = [f"number {n} {names.get(n, '')}".strip() for n in head]
    first = f"{who[0][0].upper()}{who[0][1:]} {'wins' if finish else 'leads'}"
    rest = [f"{w} is {ORDINALS[i + 2]}" for i, w in enumerate(who[1:])]
    return ", ".join([first, *rest]) + "."


class System(Base):
    uses_llm = False
    needs_frames = False
    needs_feed = True
    default_params = {"interval_s": 5.0, "top": 3}
    est_per_step = {"calls": 0, "images": 0, "prompt_chars": 0, "out_tokens": 0}

    def __init__(self, params=None):
        super().__init__(params)
        if not float(self.params["interval_s"]) > 0 or int(self.params["top"]) < 1:
            raise ValueError("interval_s must be > 0 and top >= 1")
        self.state, self.colour_due, self.i, self.colour = None, None, 0, None

    def step(self, ctx):
        names = {r["no"]: r["name"] for r in ctx.race.card["runners"]}
        if self.colour is None:
            self.colour = colour_lines(ctx.race.card)
            self.colour_due = ctx.race.start_offset_s
        out = []
        rows = [r for r in ctx.feed if r.get("order")]
        if rows:
            row = rows[-1]  # newest reading of this step
            order = [n for n in row["order"] if n is not None]
            self.state = {"order": order, "t_video": row["t_video"], "finish": bool(row.get("finish_line"))}
            text = order_line(order, names, self.state["finish"], int(self.params["top"]))
            if text:
                out.append(Line(text, "claim", state={"order": order}))
            self.colour_due = ctx.t_dispatch + float(self.params["interval_s"])
        elif ctx.t_dispatch >= self.colour_due - 1e-9 and not (self.state and self.state["finish"]):
            out.append(Line(self.colour[self.i % len(self.colour)], "colour",
                            state={"order": self.state["order"]} if self.state else None))
            self.i += 1
            while self.colour_due <= ctx.t_dispatch + 1e-9:
                self.colour_due += float(self.params["interval_s"])
        return StepResult(out, meta={"held_order": self.state["order"] if self.state else None,
                                     "readings": len(rows)})
