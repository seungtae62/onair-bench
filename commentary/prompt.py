"""Prompt files (prompts/*.txt, string.Template syntax) and per-chunk request text."""

import hashlib
from pathlib import Path
from string import Template

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
FILES = {
    "vlm": ("system_vlm.txt", "context.txt", "turn_vlm.txt"),
    "vlm-frames": ("system_vlm.txt", "context.txt", "turn_vlm_frames.txt"),
    "pipeline": ("system_pipeline.txt", "context.txt", "turn_pipeline.txt"),
    # hybrid = the vlm prompt unchanged plus a system paragraph on the feed and the feed block before the turn text
    "hybrid": ("system_vlm.txt", "context.txt", "turn_vlm.txt", "system_hybrid.txt", "turn_hybrid.txt"),
    "hybrid-frames": ("system_vlm.txt", "context.txt", "turn_vlm_frames.txt", "system_hybrid.txt", "turn_hybrid.txt"),
}
# run.py --confidence: the same turn text with a reply line asking for a confidence too
CONFIDENCE_TURNS = {"turn_vlm.txt": "turn_vlm_confidence.txt", "turn_vlm_frames.txt": "turn_vlm_frames_confidence.txt",
                    "turn_pipeline.txt": "turn_pipeline_confidence.txt"}
TILES_FILE = "turn_tiles.txt"  # run.py --tiles: inserted after the first line (the pictures) of the frames turn text
WORDS_PER_S = 4.0  # fast race-calling pace; caps the words asked for per chunk


def prompt_set(mode, media="video"):
    """Key into FILES: the vlm / hybrid turn text differs when the chunk is sent as still frames."""
    return f"{mode}-frames" if mode in ("vlm", "hybrid") and media == "frames" else mode


def files(mode, media="video", confidence=False, tiles=False):
    """Prompt file names in template order: system, context, turn [, hybrid system paragraph, feed block] [, tiles]."""
    names = tuple(CONFIDENCE_TURNS.get(n, n) for n in FILES[prompt_set(mode, media)]) if confidence else \
        FILES[prompt_set(mode, media)]
    return names + ((TILES_FILE,) if tiles else ())


def load(mode, prompt_dir=PROMPT_DIR, media="video", confidence=False, tiles=False):
    if tiles and prompt_set(mode, media) not in ("vlm-frames", "hybrid-frames"):
        raise ValueError("tiles need a vlm or hybrid job with frames")
    names = files(mode, media, confidence, tiles)
    texts = {n: (prompt_dir / n).read_text(encoding="utf-8") for n in names}
    hashes = {n: hashlib.sha256(t.encode("utf-8")).hexdigest() for n, t in texts.items()}
    return [Template(texts[n]) for n in names], hashes


def race_clock(t):
    """Race time as the on-screen clock shows it, signed: -0:02.5, 0:14.0, 1:31.5."""
    sign, t = ("-" if t < -0.05 else ""), abs(t)
    m, s = divmod(round(t, 1), 60)
    return f"{sign}{int(m)}:{s:04.1f}"


def history_text(lines, max_lines=None):
    """lines: [(race_time_s, text)] oldest first."""
    if max_lines is not None:
        lines = lines[-max_lines:]
    return "\n".join(f"[{race_clock(t)}] {x}" for t, x in lines) or "(nothing yet)"


VIEWS = {"head_on": "head-on", "tracked_rel": "side, tracking", "side_pan": "side, panning",
         "fin_stand": "finish, from the stand", "fallback_y": "other"}
UNSURE_CONF = 0.5  # order-stream identity conf <= 0.5 was right about half the time on held-out frames


def order_text(row):
    """Saddle numbers front to back; runs of unidentified boxes collapse to one '?', unsure identities get '?'."""
    conf = {u.get("saddle_no"): u.get("conf") for u in row.get("units") or [] if u.get("saddle_no") is not None}
    out = []
    for n in row.get("order") or []:
        if n is None:
            if not out or out[-1] != "?":
                out.append("?")
        else:
            c = conf.get(n)
            out.append(f"{n}?" if c is not None and c <= UNSURE_CONF else str(n))
    return ", ".join(out)


def feed_text(rows, start_offset_s):
    """Order-stream rows -> one line per reading."""
    out = []
    for r in rows:
        shot = r.get("shot") or "unknown"
        view = VIEWS.get(shot, shot.replace("_", "-"))
        extra = "; finish line in view" if r.get("finish_line") else ""
        order = order_text(r) if any(n is not None for n in r.get("order") or []) else "(nobody identified)"
        out.append(f"[{race_clock(r['t_video'] - start_offset_s)}] view {view}{extra}: {order}")
    return "\n".join(out) or "(no new readings)"


def build(mode, templates, card, history, a, b, start_offset_s, feed=None, n_frames=None, fps=None):
    """System text, context text (card + history) and turn text for chunk [a, b) in video time.
    n_frames/fps fill the frame-mode turn text (ignored by templates that do not use them). Hybrid templates (five)
    append the feed paragraph to the system text and put the feed block before the vlm turn text; a tiles template
    (last, see files) goes after the first line of the frames turn text."""
    base = 5 if mode == "hybrid" else 3
    sys_t, ctx_t, turn_t = templates[:3]
    extra, tiles_t = templates[3:base], templates[base] if len(templates) > base else None
    dur = b - a
    system = sys_t.substitute(max_words=max(4, round(WORDS_PER_S * dur)))
    context = ctx_t.substitute(race_card=card, history=history)
    kw = dict(t_from=race_clock(a - start_offset_s), t_to=race_clock(b - start_offset_s), dur=f"{dur:.1f}")
    if mode == "pipeline":
        kw["feed"] = feed if feed is not None else "(no new readings)"
    if n_frames is not None:
        kw.update(n_frames=n_frames, step=f"{1 / fps:.2f}")
    turn = turn_t.substitute(**kw)
    if tiles_t is not None:
        first, nl, rest = turn.partition("\n")
        turn = first + nl + tiles_t.substitute() + rest
    if extra:
        sys_x, feed_t = extra
        system += "\n" + sys_x.substitute()
        turn = feed_t.substitute(feed=feed if feed is not None else "(no new readings)") + turn
    return system, context, turn
