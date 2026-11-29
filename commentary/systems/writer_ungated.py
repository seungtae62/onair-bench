"""B3: perception -> LLM writer, ungated (Mori et al. ACL demo 2025; Renella & Eger 2023).

Each step renders the order-stream readings the harness gives (ctx.feed) as a Mori-style template event string
("#5 leads, then ?, #3, #8?; #3 up 2 places since the previous reading") and asks the writer model (ctx.call, JSON
{commentary}) for one line under the step's word cap. The order part is prompt.order_text's string (the input our
pipeline gets): a run of unidentified boxes is one '?', an unsure identity is '#n?'; "#n leads" only when the front
box is identified; moves and leader changes only between runners identified in both readings. Colour lines come
from systems/fallback.py (shared with B4 and B5; files read once at init and kept in the run snapshot): the user's
low-confidence lines (prompts/systems/fallback_user_lines.txt; tagged with the estimated race phase first,
fallback.race_phase at the dispatch time), then confirmed-information sheet lines (prompts/systems/confirmed_sheets.txt;
participant lines only about confirmed runners = the first 3 of the confident front of a reading that arrived in this
step's ctx.feed, then race-level lines), then card lines (without the ones a sheet already states; PROVISIONAL when
neither file exists); when the inventory is used up a colour step is silent. The policy sees no confidence signal:
  prior    Bernoulli(COLOUR_P) per step, seeded per race (Mori: play-by-play vs background at a prior rate;
           COLOUR_P = human non-checkable sentence share, notes/pipeline_design.md 14.2)
  quiet25  Renella & Eger: a colour line once the top-3 order (runners identified in both readings) has not
           changed for 25 s (published value); claim lines only on a change
  quiet5   the same rule at 5 s (scaled sensitivity: races last ~60-140 s)
Lines: kind claim | colour, state {"order": [...]} = the newest reading's boxes front first (saddle number, or None
for an unidentified box; a repeated identity's later boxes None).
Nothing here reads official records: the order comes only from ctx.feed, names only from the card in ctx.
Out-of-order readings (deviation, added 2026-11-28; spec principle: do not speak stale read-outs): a measured
t_available stream can deliver a slow reading after newer ones. A reading older (t_video) than the newest one already
received is stale: it replaces neither the newest nor the previous reading, does not make the step fresh, does not
enter the writer's events, and the quiet-policy event is computed only against newer readings. Step meta stale_rows
counts the dropped rows. In-order streams (oracle stub, vision_latency gate) are unaffected.
Requests carry max_tokens = request_max_tokens (default 1024: room for low-effort reasoning, the visible JSON needs
~20-40 tokens; null = the backend default 512; added 2026-11-28); step meta counts rounds that stopped at it
(finish_reason "length": length_rounds, running length_rounds_total).
"""

import hashlib
import random
import sys
from pathlib import Path
from string import Template

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # commentary/ (prompt, systems)
import prompt
from systems import base, fallback

PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts" / "systems"
WRITER_FILES = ("writer_system.txt", "writer_context.txt", "writer_turn.txt")
SCHEMA = {"type": "object", "properties": {"commentary": {"type": "string"}}, "required": ["commentary"]}
COLOUR_P = 0.591  # human non-checkable sentence share (filler analysis 3c, 59.1% of sentences)
QUIET_S = {"quiet25": 25.0, "quiet5": 5.0}
POLICIES = ("prior", "quiet25", "quiet5")
SEED = 20261123
EVENT_TOP = 3  # quiet policies: a change in the top-3 order of runners identified in both readings is an event
MOVE_MIN = 2  # places gained or lost between readings before a move is reported
MAX_MOVES = 3
MAX_ROWS = 3  # newest readings rendered per step
MAX_HISTORY = 12
REQUEST_MAX_TOKENS = 1024  # request max_tokens (reasoning included) of the writer calls (B3, B4)


def load_prompts(names=WRITER_FILES, prompt_dir=PROMPT_DIR):
    """(templates, sha256 per file)."""
    texts = {n: (Path(prompt_dir) / n).read_text(encoding="utf-8") for n in names}
    return ([Template(texts[n]) for n in names],
            {n: hashlib.sha256(t.encode("utf-8")).hexdigest() for n, t in texts.items()})


# ---------------------------------------------------------------- state from stream rows
def unit_conf(row):
    """saddle_no -> identity confidence of the reading's units (absent = no confidence recorded, e.g. the oracle)."""
    return {u.get("saddle_no"): u.get("conf") for u in (row or {}).get("units") or [] if u.get("saddle_no") is not None}


def positions(row):
    """The reading's boxes front to back: a saddle number, or None for an unidentified box (an unknown runner). A
    repeated identity keeps its first box; later repeats become None."""
    out = []
    for n in (row or {}).get("order") or []:
        out.append(int(n) if n is not None and int(n) not in out else None)
    return out


def identified(row):
    """Identified saddle numbers of the reading, front to back."""
    return [n for n in positions(row) if n is not None]


def order_tokens(row, unsure_conf=prompt.UNSURE_CONF):
    """prompt.order_text's tokens with '#': a run of unidentified boxes is one '?', an unsure identity is '#n?'
    (so the writer gets the same order string as our pipeline's feed)."""
    conf, out = unit_conf(row), []
    for n in (row or {}).get("order") or []:
        if n is None:
            if not out or out[-1] != "?":
                out.append("?")
        else:
            c = conf.get(n)
            out.append(f"#{n}?" if c is not None and c <= unsure_conf else f"#{n}")
    return out


def confident_front(row, unsure_conf=prompt.UNSURE_CONF):
    """The leading run of sure identities: stops at the first unidentified box, unsure identity (conf <= unsure_conf;
    no conf recorded = sure, as in prompt.order_text) or repeat. [] when the front box is not a sure identity."""
    conf = unit_conf(row)
    out = []
    for n in (row or {}).get("order") or []:
        c = conf.get(n)
        if n is None or int(n) in out or (c is not None and c <= unsure_conf):
            break
        out.append(int(n))
    return out


def common_order(row, other):
    """Identified runners of `row` that `other` identifies too, in `row`'s order (identification flicker drops out)."""
    both = set(identified(other))
    return [n for n in identified(row) if n in both]


def moves(prev_row, row, min_places=MOVE_MIN, max_moves=MAX_MOVES):
    """[(saddle, places gained)] among the runners identified in both readings whose relative position changed by
    >= min_places; biggest first, ties by current position."""
    prev, cur = common_order(prev_row, row), common_order(row, prev_row)
    pi = {n: i for i, n in enumerate(prev)}
    out = [(n, pi[n] - i) for i, n in enumerate(cur) if abs(pi[n] - i) >= min_places]
    return sorted(out, key=lambda m: (-abs(m[1]), cur.index(m[0])))[:max_moves]


def event_text(row, prev_row, start_offset_s):
    """Mori-style template for one reading: '[0:14.0] #5 leads, then ?, #6?, #4; #6 up 2 places since the previous
    reading; new leader #5 (was #3); finish line in view'. "#n leads" only when the front box is identified; moves
    and leader changes only between runners identified in both readings."""
    toks = order_tokens(row)
    head = f"[{prompt.race_clock(row['t_video'] - start_offset_s)}] "
    if not any(t != "?" for t in toks):
        return head + "no horse identified"
    if toks[0] != "?":
        parts = [f"{toks[0]} leads" + (", then " + ", ".join(toks[1:]) if len(toks) > 1 else "")]
    else:
        parts = ["order " + ", ".join(toks) + " (front runner not identified)"]
    if prev_row is not None:
        mv = moves(prev_row, row)
        if mv:
            parts.append(", ".join(f"#{n} {'up' if d > 0 else 'down'} {abs(d)} places" for n, d in mv)
                         + " since the previous reading")
        a, b = positions(prev_row)[:1], positions(row)[:1]
        if a and b and a[0] is not None and b[0] is not None and a[0] != b[0]:
            parts.append(f"new leader #{b[0]} (was #{a[0]})")
    if row.get("finish_line"):
        parts.append("finish line in view")
    return head + "; ".join(parts)


def events_text(new_rows, before, start_offset_s, max_rows=MAX_ROWS):
    """Event lines for the newest max_rows of new_rows (moves against the reading before each; `before` = the reading
    before the first); with no new reading, `before` is repeated as unchanged."""
    if not new_rows:
        if before is None:
            return "(no reading yet)"
        return f"(no new reading) {event_text(before, None, start_offset_s)}"
    rows = sorted(new_rows, key=lambda r: r["t_video"])
    prevs = [before] + rows[:-1]
    pairs = list(zip(rows, prevs))[-max_rows:]
    return "\n".join(event_text(r, p, start_offset_s) for r, p in pairs)


def top_changed(prev_row, row, top=EVENT_TOP):
    """A quiet-policy event: the first reading, or a change in the top-`top` order of the runners identified in both
    readings (a runner merely losing or gaining its identification is not an event)."""
    return prev_row is None or common_order(prev_row, row)[:top] != common_order(row, prev_row)[:top]


# ---------------------------------------------------------------- colour policies (no confidence signal)
def bernoulli(seed, race_key, step_key, p):
    """Deterministic Bernoulli(p) draw for one step: seeded by (seed, race, step key), independent of earlier steps,
    so a skipped step does not shift later draws."""
    h = hashlib.sha256(f"{seed}:{race_key}:{step_key}".encode()).digest()
    return random.Random(int.from_bytes(h[:8], "big")).random() < p


class QuietClock:
    """Renella & Eger rule: True when no event has happened for quiet_s (since the last event or colour line)."""

    def __init__(self, quiet_s):
        self.quiet_s, self.since = quiet_s, None

    def event(self, t):
        self.since = t

    def due(self, t):
        if self.since is None:
            self.since = t
        return t - self.since >= self.quiet_s - 1e-9

    def colour(self, t):
        self.since = t


# ---------------------------------------------------------------- plugin
def length_rounds(res):
    """Rounds of a ctx.call that stopped at the request max_tokens (finish_reason length / max_tokens)."""
    return sum(str(r.get("finish_reason")).lower() in ("length", "max_tokens") for r in res.rounds)


def check_max_tokens(v):
    if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < 1):
        raise ValueError("request_max_tokens must be an integer >= 1 or null")


def reply_text(res):
    """The commentary of a ctx.call reply ("" when flagged, not JSON or not a string)."""
    d = res.data if res.json_ok else None
    return d["commentary"].strip() if isinstance(d, dict) and isinstance(d.get("commentary"), str) else ""


def word_cap(window):
    """Words per step, as prompt.build asks of the pipeline writer."""
    return max(4, round(prompt.WORDS_PER_S * (window[1] - window[0])))


class RaceState:
    """Per job: newest reading, the one before it, readings not yet shown to the writer (pending) and the newest one
    it was shown (shown), the colour inventory and the quiet clock."""

    def __init__(self, card, quiet_s, user_lines=(), sheet=None):
        self.last, self.prev, self.shown, self.pending, self.fresh, self.n_stale = None, None, None, [], False, 0
        self.inventory = fallback.Inventory(card, user_lines=user_lines, sheet=sheet)
        self.user_lines, self.sheet = list(user_lines), sheet
        self.clock = QuietClock(quiet_s) if quiet_s is not None else None
        self.names = {int(r["no"]): r["name"] for r in card.get("runners") or []}
        self.counts, self.n_length = {}, 0

    def advance(self, rows):
        """Take this step's new readings; True when the top-3 order changed at any of them (quiet-policy event). A
        reading older than the newest one already received (out-of-order arrival) is stale: dropped and counted in
        n_stale; fresh = a reading that is not stale arrived in this step."""
        self.fresh, self.n_stale, event = False, 0, False
        for r in sorted(rows, key=lambda r: r["t_video"]):
            if self.last is not None and r["t_video"] < self.last["t_video"]:
                self.n_stale += 1
                continue
            event = event or top_changed(self.last, r)
            self.prev, self.last, self.fresh = self.last, r, True
            self.pending.append(r)
        return event

    def take_events(self, start_offset_s):
        """Event text of the readings the writer has not seen (moves against the one it saw last); marks them seen."""
        text = events_text(self.pending, self.shown, start_offset_s)
        self.shown, self.pending = self.last, []
        return text

    def state(self):
        return {"order": positions(self.last)} if self.last is not None else None

    def confirmed(self):
        """Runners confirmed in the current frames (spec 5): the first CONFIRMED_TOP of the confident front of the
        newest reading when it arrived in this step's ctx.feed, else none (older readings are not carried over)."""
        return confident_front(self.last)[:fallback.CONFIRMED_TOP] if self.fresh else []


class System(base.System):
    """B3 (see module docstring). Options: policy prior | quiet25 | quiet5 | always (writer every step, no colour),
    seed, colour_p, request_max_tokens."""
    uses_llm = True
    needs_frames = False
    needs_feed = True
    prompt_files = WRITER_FILES
    template_files = WRITER_FILES  # prompt files read as string.Template (in this order)
    default_params = {"policy": "prior", "seed": SEED, "colour_p": COLOUR_P, "request_max_tokens": REQUEST_MAX_TOKENS}
    est_per_step = {"calls": 1, "images": 0, "prompt_chars": 4000, "out_tokens": 80}  # card + 12 history lines
    policies = POLICIES + ("always",)

    def __init__(self, params=None):
        super().__init__(params)
        if self.params["policy"] not in self.policies:
            raise ValueError(f"policy must be one of {self.policies}")
        if not 0.0 <= float(self.params["colour_p"]) <= 1.0:
            raise ValueError("colour_p must be in [0, 1]")
        check_max_tokens(self.params["request_max_tokens"])
        self.templates, self.prompt_sha256 = load_prompts(self.template_files)
        self.user = fallback.load_user_file()  # None: card-only PROVISIONAL inventory
        if self.user is not None:  # hashed into config.json and kept in the run snapshot (replay reads that copy)
            self.prompt_files = tuple(self.prompt_files) + (fallback.USER_LINES_NAME,)
        self.sheets = fallback.load_sheets()  # None: no confirmed-information sheet lines
        if self.sheets is not None:  # hashed and snapshotted like the user file
            self.prompt_files = tuple(self.prompt_files) + (fallback.SHEETS_NAME,)
        self.jobs = {}

    def race_state(self, ctx):
        key = (ctx.race.race_key, ctx.condition)
        if ctx.n_step == 0 or key not in self.jobs:  # a new job starts from scratch
            self.jobs[key] = RaceState(ctx.race.card, QUIET_S.get(self.params["policy"]),
                                       fallback.user_lines_for(self.user, ctx.race.race_key),
                                       fallback.sheet_for(self.sheets, ctx.race.race_key))
        return self.jobs[key]

    def fallback_meta(self, ctx, rs):
        """Step meta: the race-phase estimate and the race's inventory status (user lines, sheet, their sha256)."""
        return {**fallback.phase_info(ctx.race, ctx.t_dispatch),
                **fallback.inventory_status(self.user, rs.user_lines, rs.sheet)}

    def prompts(self, ctx, events, cap):
        """(system, context, turn) of the writer call."""
        sys_t, ctx_t, turn_t = self.templates[:3]
        start = ctx.race.start_offset_s
        said = [(t - start, x) for t, x, _ in ctx.history]
        a, b = ctx.window
        return (sys_t.substitute(max_words=cap),
                ctx_t.substitute(race_card=ctx.race.card_text, history=prompt.history_text(said, MAX_HISTORY)),
                turn_t.substitute(t_from=prompt.race_clock(a - start), t_to=prompt.race_clock(b - start),
                                  events=events))

    def decide(self, ctx, rs, event):
        """claim | colour | silent, from the policy (no confidence signal)."""
        pol, t = self.params["policy"], ctx.t_dispatch
        if pol == "always":
            return "claim"
        if pol == "prior":
            return "colour" if bernoulli(self.params["seed"], ctx.race.race_key, ctx.step,
                                         float(self.params["colour_p"])) else "claim"
        if event:
            rs.clock.event(t)
            return "claim"
        if rs.clock.due(t):
            rs.clock.colour(t)
            return "colour"
        return "silent"

    def colour_line(self, rs, cap, kind="colour", phase=None):
        item = rs.inventory.next(about=identified(rs.last)[:3], max_words=cap, phase=phase, confirmed=rs.confirmed())
        if item is None:
            return None, None
        return base.Line(item["text"], kind=kind, state=rs.state()), item["id"]

    def claim_lines(self, ctx, rs, prompts, cap, meta):
        """B3: the writer's line as is."""
        res = ctx.call(prompts[0], prompts[2], schema=SCHEMA, tag="writer", context=prompts[1],
                       max_tokens=self.params["request_max_tokens"])
        text = reply_text(res)
        meta.update(json_ok=res.json_ok, flagged=res.flagged, length_rounds=length_rounds(res))
        return [base.Line(text, kind="claim", state=rs.state())] if text else []

    def step(self, ctx):
        rs = self.race_state(ctx)
        event = rs.advance(ctx.feed)
        cap = word_cap(ctx.window)
        action = self.decide(ctx, rs, event)
        meta = {"policy": self.params["policy"], "action": action, "event": event, "n_new_rows": len(ctx.feed),
                "stale_rows": rs.n_stale,
                "n_unseen_rows": len(rs.pending), "reading_t": rs.last["t_video"] if rs.last else None,
                "word_cap": cap, "fallback": self.fallback_meta(ctx, rs),
                "request_max_tokens": self.params["request_max_tokens"]}
        lines = []
        if action == "colour":
            line, cid = self.colour_line(rs, cap, phase=meta["fallback"]["phase"])
            meta["colour_id"] = cid
            if cid and cid.startswith("sheet:"):
                meta["sheet_key"] = cid[len("sheet:"):]
            lines = [line] if line else []
        elif action == "claim":
            meta["events"] = rs.take_events(ctx.race.start_offset_s)
            lines = self.claim_lines(ctx, rs, self.prompts(ctx, meta["events"], cap), cap, meta)
        meta["emitted"] = [x.kind for x in lines]
        rs.n_length += meta.setdefault("length_rounds", 0)
        meta["length_rounds_total"] = rs.n_length
        rs.counts[action] = rs.counts.get(action, 0) + 1
        meta["counts"] = dict(rs.counts)
        return base.StepResult(lines=lines, meta=meta)
