"""Fallback / colour line inventory: the user's low-confidence lines and the confirmed-information sheets (when
supplied) and race-card lines.

PROVISIONAL (module default): without either file the inventory is card lines only. The user's low-confidence lines
live in prompts/systems/fallback_user_lines.txt (USER_LINES_FILE; JSON content in a .txt, like verifier_vocab.txt,
so repro.SNAPSHOT_GLOBS covers it); B3 / B4 / B5 read it once at plugin init (load_user_file) and add it to their
prompt_files, so config.json hashes it, the run snapshot keeps the copy and replay reads that copy; a step opens no
file; the sheets file (SHEETS_FILE) is loaded the same way. inventory_status() says per race which of the two
lists the inventory has (provisional = neither, card lines only) and which is still pending. Card lines use pre-race
fields only (field size, distance, going, class, jockey, trainer, carried weight, rating, origin, gear): no odds,
no predictions, no results, no ordinal words, and no "number N" except in the jockey line (a horse mention, never a
position). Selection is deterministic and never repeats a line within one Inventory (one race).
Race phase (race_phase): a causal, data-free estimate from the elapsed time since the off and the card distance under
a fixed speed prior (SPEED_PRIOR_MPS, an assumption, not fitted on evaluation races); Inventory.next(phase=...)
prefers user lines tagged with that phase, then user lines tagged any, then card lines (card lines count as any);
the estimates "pre" (before the official start) and "finish" (past the prior's finish, before the post margin) are not
user tags, so only any-tagged and card lines go out there.
Sheet lines (confirmed-information sheets, notes/confirmed_info_spec.md 3-5, 7): participant lines only about runners
confirmed in the current frames (`confirmed`: the plugins pass the first CONFIRMED_TOP runners of the confident front
of a reading that arrived in this step's ctx.feed, else none), then the race-level lines left (teammate's rule 7.4
step 3); race-level lines first in the start window. With a sheet, card lines about a runner are limited to confirmed
runners too. The spec's "no filler in the final stretch" rule belongs to our pipeline's filler design and is not
applied to the baselines.
state_line() is the safe order template for a verifier fallback: it names only the runners it is given.

Card shape (racecard.load_race dict; every runner key except no/name optional):
  {distance_m, going, class, runners: [{no, name, jockey?, trainer?, weight_kg?, rating?, origin?, age?, gear?}]}
Known gap (lead decision 2026-11-23: not wired now): the harness card (ctx.race.card) has no jockey, trainer, origin,
gear or rating, so a race gets 3 race lines + 1 carried-weight line per runner. English values exist in
data/raw/records/kra_en_html (jockey, trainer, origin KOR, gear codes); the other lines appear once a card carries
them under the keys above.
"""

import hashlib
import json
import logging
import random
import re
import string
from pathlib import Path

LOG = logging.getLogger(__name__)
PROVISIONAL = True  # the card-only default; inventory_status(user, race_lines) gives the per-race status
STATUS = "PROVISIONAL race-card colour lines (user's confirmed-information and low-confidence lists pending)"
USER_LINES_NAME = "fallback_user_lines.txt"  # JSON content
USER_LINES_FILE = Path(__file__).resolve().parents[1] / "prompts" / "systems" / USER_LINES_NAME
SHEETS_NAME = "confirmed_sheets.txt"  # JSON content: usable facts of data/interim/sheets/*.json (build-sheets)
SHEETS_FILE = USER_LINES_FILE.parent / SHEETS_NAME
SHEETS_DIR = Path(__file__).resolve().parents[2] / "data" / "interim" / "sheets"  # build-sheets input (offline)
SHEET_TYPES = ("race", "horse", "jockey", "trainer")  # subject types; race = race-level, the rest participant lines
RACE_ORDER = ("runners", "distance", "name", "class", "weather", "track")  # spec 5 start-window order, others after
CARD_DUPES = {"race:field": ("race.runners", "race.distance"), "race:going": ("race.track",),
              "race:class": ("race.class",)}  # card line id -> sheet fact ids it duplicates
RUNNER_DUPES = ("jockey", "trainer", "weight", "origin", "rating")  # runner:N:<f> duplicates sheet horse.N.<f>
CONFIRMED_TOP = 3  # participant lines only about the first 3 runners of a fresh confident front

PHASES = ("start", "early", "mid", "turn", "straight", "post", "any")  # tags a user line may carry
PRE = "pre"  # estimate before the official start (e < 0): not a user tag, any-tagged and card lines only
FINISH = "finish"  # estimate past the prior's finish, before the post margin: not a user tag, like PRE
# ASSUMPTION, not fitted on evaluation races: typical Seoul race speeds, (max distance_m, m/s); None = longer
SPEED_PRIOR_MPS = ((1000, 16.4), (1200, 16.2), (1400, 16.0), (1700, 15.8), (1900, 15.6), (None, 15.4))
PHASE_ASSUMPTION = ("speed prior SPEED_PRIOR_MPS = typical Seoul race speeds by distance, not fitted on evaluation "
                    "races; POST_FACTOR = conservative margin set after seeing that this typical-speed prior runs "
                    "early (post up to ~7 s before the finish at 1700 / 1800 m), not fitted per race; between the "
                    "prior's finish (remaining <= 0) and the post margin the phase is 'finish' (any-tagged and card "
                    "lines only), so straight-tagged lines stop at the prior's finish")
PHASE_CLOCK = "t_dispatch"  # e = dispatch time - official start (the line is spoken at or after the dispatch)
START_S = 8.0  # pre: e < 0; start: 0 <= e < START_S
EARLY_FRACTION = 1 / 3  # early: covered < EARLY_FRACTION * distance
TURN_M = 600.0  # turn: STRAIGHT_M < remaining <= TURN_M
STRAIGHT_M = 450.0  # straight: 0 < remaining <= STRAIGHT_M; finish: remaining <= 0 until post
POST_FACTOR = 1.08  # post: covered >= POST_FACTOR * distance (conservative margin, see PHASE_ASSUMPTION)
CHECK_FIELD = {n: f"RUNNER {n}" for n in range(1, 17)}  # placeholder field for the load-time claim check
UNCHECKABLE = ("other", "lateral")  # extractor predicates a fallback line may carry

ORIGIN = {"KOR": "Korean", "한": "Korean", "USA": "American", "미": "American", "JPN": "Japanese", "일": "Japanese",
          "AUS": "Australian", "호": "Australian", "NZ": "New Zealand", "NZL": "New Zealand", "뉴": "New Zealand",
          "IRE": "Irish", "GB": "British", "GBR": "British", "FR": "French", "FRA": "French", "CAN": "Canadian",
          "캐": "Canadian"}
GEAR = {"B": "blinkers", "BB": "a bit burr", "P": "a pacifier", "PB": "a pacifier with blinkers", "NR": "a nose roll",
        "TT": "a tongue tie", "WK": "winkers", "CC": "a Cornell collar", "SB": "a special bit", "SP": "special plates"}
AGE = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
RUNNER_FACTS = ("jockey", "origin", "trainer", "weight", "rating", "gear")  # round-robin order over the field


def proper(name):
    """WINNER RISING -> Winner Rising; '(-1)WOO IN CHEOL' -> Woo In Cheol (apprentice allowance dropped)."""
    return string.capwords(re.sub(r"^\(\s*-?\d+(?:\.\d+)?\s*\)\s*", "", str(name or "")).strip())


def gear_items(gear):
    """'SB+, PB+' -> ['a special bit', 'a pacifier with blinkers']; removed ('-') and unknown codes are skipped."""
    out = []
    for part in re.split(r"[,\s]+", str(gear or "").strip()):
        m = re.fullmatch(r"([A-Z]+)([+-]?)", part)
        if m and m.group(2) != "-" and m.group(1) in GEAR and GEAR[m.group(1)] not in out:
            out.append(GEAR[m.group(1)])
    return out


def _join(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def race_facts(card):
    """[(fact, text)] about the race itself."""
    out, n, d = [], len(card.get("runners") or []), card.get("distance_m")
    if n and d:
        out.append(("field", f"{n} runners go to post over {d} metres at Seoul."))
    if card.get("going"):
        out.append(("going", f"The going is described as {str(card['going']).lower()} today."))
    if card.get("class") and card["class"] != "Open":
        out.append(("class", f"This is a {card['class']} contest on the dirt."))
    elif d:
        out.append(("class", f"They race over {d} metres on the dirt."))
    return out


def runner_fact(r, fact):
    """One line about runner r, or None when the card lacks the field."""
    name = proper(r.get("name"))
    if fact == "jockey" and r.get("jockey"):
        return f"Number {r['no']}, {name}, ridden by {proper(r['jockey'])}."
    if fact == "trainer" and r.get("trainer"):
        return f"{name} is trained by {proper(r['trainer'])}."
    if fact == "weight" and str(r.get("weight_kg") or "").strip():
        return f"{name} carries {str(r['weight_kg']).strip()} kilos."
    if fact == "rating" and str(r.get("rating") or "").strip() not in ("", "0", "None"):
        return f"{name} comes in with a rating of {str(r['rating']).strip()}."
    if fact == "origin" and ORIGIN.get(str(r.get("origin") or "").strip()):
        age = AGE.get(r.get("age"))
        return f"{name} is {ORIGIN[str(r['origin']).strip()]}-bred" + (f", a {age}-year-old." if age else ".")
    if fact == "gear" and gear_items(r.get("gear")):
        return f"{name} races in {_join(gear_items(r['gear']))}."
    return None


def card_lines(card, seed=None):
    """Card lines in selection order: race facts, then each runner fact type in turn over the field (saddle order,
    or a seeded shuffle of the field when seed is not None)."""
    runners = sorted(card.get("runners") or [], key=lambda r: int(r["no"]))
    if seed is not None:
        random.Random(f"fallback:{seed}").shuffle(runners)
    out = [{"id": f"race:{f}", "text": t, "source": "card", "about": []} for f, t in race_facts(card)]
    for fact in RUNNER_FACTS:
        for r in runners:
            t = runner_fact(r, fact)
            if t:
                n = int(r["no"])
                out.append({"id": f"runner:{n}:{fact}", "text": t, "source": "card", "about": [n]})
    return out


def phase_tags(value, where="entry"):
    """Phase tag(s) of a user entry as a list (one phase or a list of them, case-insensitive); None = ["any"]."""
    if value is None:
        return ["any"]
    vals = [value] if isinstance(value, str) else value if isinstance(value, list) else None
    tags = [p.strip().lower() for p in vals or [] if isinstance(p, str)]
    if not vals or len(tags) != len(vals) or not set(tags) <= set(PHASES):
        raise ValueError(f"{where}: phase must be one of {PHASES} or a non-empty list of them, got {value!r}")
    return list(dict.fromkeys(tags))


def parse_user_lines(data, where="user lines", race_key=None):
    """User lines from parsed JSON: a list of strings or of {text, id?, phase?, race_key?, saddle_no? or about?,
    kind?}, or {"lines": [...]}. phase: one of PHASES or a list of them (default any). Raises ValueError on empty text,
    an unknown phase or a duplicate id (ids over the whole file). Entries for another race are dropped when race_key
    is given (no race_key on an entry = any race)."""
    if isinstance(data, dict):
        data = data.get("lines") or []
    if not isinstance(data, list):
        raise ValueError(f"{where}: expected a list of lines or {{\"lines\": [...]}}")
    out, ids = [], set()
    for i, e in enumerate(data):
        e = {"text": e} if isinstance(e, str) else dict(e)
        if not str(e.get("text") or "").strip():
            raise ValueError(f"{where}: entry {i} has no text")
        uid = f"user:{e.get('id', i)}"
        if uid in ids:
            raise ValueError(f"{where}: entry {i} repeats id {e.get('id', i)!r}")
        ids.add(uid)
        phase = phase_tags(e.get("phase"), f"{where}: entry {i}")
        if race_key is not None and e.get("race_key") not in (None, race_key):
            continue
        about = e.get("about", e.get("saddle_no"))
        about = [] if about is None else [int(about)] if isinstance(about, (int, str)) else [int(x) for x in about]
        out.append({"id": uid, "text": str(e["text"]).strip(), "source": "user", "about": about, "phase": phase,
                    **({"kind": e["kind"]} if e.get("kind") else {}),
                    **({"race_key": e["race_key"]} if e.get("race_key") is not None else {})})
    return out


def parse_json(text, path):
    """JSON content of a user-lines file (any suffix); ValueError naming the file when it does not parse."""
    try:
        return json.loads(text)
    except ValueError as e:
        raise ValueError(f"{path}: not valid JSON ({e})") from None


def load_user_lines(path, race_key=None):
    """User-supplied lines from a file: YAML for .yaml / .yml (when PyYAML is installed), else JSON whatever the suffix
    (.txt for the harness file, .json); shape as in parse_user_lines."""
    path = Path(path)
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as e:  # no new dependency: JSON works everywhere
            raise SystemExit(f"{path}: YAML needs PyYAML, which this env does not have; use JSON") from e
        data = yaml.safe_load(raw)
    else:
        data = parse_json(raw, path)
    return parse_user_lines(data or [], str(path), race_key)


def load_user_file(path=None):
    """Plugin init: {"file", "sha256", "lines" (every race)} of the user's low-confidence lines (USER_LINES_FILE, JSON
    content whatever the suffix), or None when the file is absent (card-only PROVISIONAL inventory). Malformed content
    raises ValueError."""
    path = Path(path or USER_LINES_FILE)
    if not path.is_file():
        return None
    raw = path.read_bytes()
    lines = parse_user_lines(parse_json(raw.decode("utf-8"), path), str(path))
    sha = hashlib.sha256(raw).hexdigest()
    if sha not in _CHECKED:  # the extractor runs once per file content and process; the warnings repeat per load
        _CHECKED[sha] = checkable_lines(lines) or []
    for uid, text, preds in _CHECKED[sha]:
        LOG.warning("%s: %s makes a checkable %s claim under the claims extractor, not a fallback line: %r", path.name,
                    uid, "/".join(preds), text)
    return {"file": path.name, "sha256": sha, "lines": lines}


_CHECKED = {}  # user-file sha256 -> checkable_lines result


def user_lines_for(user, race_key):
    """The loaded user lines (load_user_file) for one race: entries without race_key or with this one."""
    return [x for x in (user or {}).get("lines", []) if x.get("race_key") in (None, race_key)]


def inventory_status(user, race_lines=(), sheet=None):
    """{provisional, status, user_lines_sha256, user_lines_n, sheet_sha256, sheet_n} of one race's inventory
    (race_lines = user_lines_for(user, race_key), sheet = sheet_for(sheets, race_key)): provisional while the race has
    neither user lines nor sheet facts (card lines only); the user file's sha256 whenever a file is loaded."""
    n, m = len(race_lines), len((sheet or {}).get("facts") or [])
    status = STATUS if not (n or m) else " + ".join(
        (["user low-confidence lines"] if n else []) + (["confirmed-information sheet"] if m else [])
        + ["race-card colour lines"]) + ("" if n and m else " (user's " + (
            "low-confidence lines" if not n else "confirmed-information sheet") + " pending)")
    return {"provisional": not (n or m), "status": status, "user_lines_sha256": user["sha256"] if user else None,
            "user_lines_n": n, "sheet_sha256": sheet["sheet_sha256"] if sheet else None, "sheet_n": m}


def parse_sheets(data, where="sheets"):
    """{race_key: {"sheet_sha256", "facts": [{id, key, type, number, field, text, status}]}} from the parsed sheets
    file; ValueError on an unknown subject type, a participant fact without a saddle number, empty text or a repeated
    key."""
    races = data.get("races") if isinstance(data, dict) else None
    if not isinstance(races, dict):
        raise ValueError(f"{where}: expected {{\"races\": {{race_key: ...}}}}")
    for rk, r in races.items():
        keys = set()
        for f in r.get("facts") or []:
            if f.get("type") not in SHEET_TYPES or not str(f.get("text") or "").strip() or not f.get("key") or \
                    (f["type"] != "race" and not isinstance(f.get("number"), int)) or f["key"] in keys:
                raise ValueError(f"{where}: {rk}: bad or repeated fact {f.get('key')!r}")
            keys.add(f["key"])
        if not r.get("sheet_sha256"):
            raise ValueError(f"{where}: {rk}: no sheet_sha256")
    return races


def load_sheets(path=None):
    """Plugin init: {"file", "sha256", "races"} of the confirmed-information sheets (SHEETS_FILE, JSON content), or None
    when the file is absent (no sheet lines). Malformed content raises ValueError."""
    path = Path(path or SHEETS_FILE)
    if not path.is_file():
        return None
    raw = path.read_bytes()
    return {"file": path.name, "sha256": hashlib.sha256(raw).hexdigest(),
            "races": parse_sheets(parse_json(raw.decode("utf-8"), path), str(path))}


def sheet_for(sheets, race_key):
    """The race's sheet entry {"sheet_sha256", "facts"} from load_sheets, or None (no file or no sheet for the race)."""
    return ((sheets or {}).get("races") or {}).get(race_key)


def sheet_lines(sheet):
    """Inventory lines of a race's sheet facts: race-level lines first (RACE_ORDER, then the rest in sheet order), then
    participant lines (about = the saddle number) in sheet order."""
    facts = list((sheet or {}).get("facts") or [])
    race = sorted((f for f in facts if f["type"] == "race"),
                  key=lambda f: RACE_ORDER.index(f["field"]) if f["field"] in RACE_ORDER else len(RACE_ORDER))
    return [{"id": f"sheet:{f['key']}", "text": f["text"].strip(), "source": "sheet", "key": f["key"],
             "fact": f["id"], "level": "race" if f["type"] == "race" else "participant",
             "about": [] if f["type"] == "race" else [int(f["number"])]}
            for f in race + [f for f in facts if f["type"] != "race"]]


def card_duplicates(line, fact_ids):
    """True when a card line states a fact the race's sheet has (CARD_DUPES, RUNNER_DUPES)."""
    parts = line["id"].split(":")
    if parts[0] == "runner" and parts[2] in RUNNER_DUPES:
        return f"horse.{parts[1]}.{parts[2]}" in fact_ids
    return any(f in fact_ids for f in CARD_DUPES.get(line["id"], ()))


def build_sheets(sheet_dir=SHEETS_DIR, out=SHEETS_FILE):
    """Offline: write SHEETS_FILE from data/interim/sheets/<race_key>.json (src/confirmed/build_sheets.py output): per
    race the sheet file's sha256 and its usable facts (spec notes/confirmed_info_spec.md sections 3-4). Deterministic
    bytes (sorted keys, one race per line). Returns {race_key: number of usable facts}."""
    races = {}
    for p in sorted(Path(sheet_dir).glob("*.json")):
        raw = p.read_bytes()
        d = json.loads(raw)
        if d.get("race_key") != p.stem or d["race_key"] in races:
            raise ValueError(f"{p}: race_key {d.get('race_key')!r} does not match the file name")
        races[d["race_key"]] = {"sheet_sha256": hashlib.sha256(raw).hexdigest(), "n_facts": len(d["facts"]),
                                "facts": [{"id": f["id"], "key": f["key"], "type": f["subject"]["type"],
                                           "number": f["subject"]["number"], "field": f["field"],
                                           "text": f["text"], "status": f["status"]}
                                          for f in d["facts"] if f.get("usable")]}
    if not races:
        raise ValueError(f"{sheet_dir}: no sheets")
    parse_sheets({"races": races}, str(out))
    head = json.dumps({"source": "data/interim/sheets (src/confirmed/build_sheets.py), usable facts only",
                       "spec": "notes/confirmed_info_spec.md"}, sort_keys=True)[:-1]
    body = ",\n".join(f"{json.dumps(rk)}: {json.dumps(v, sort_keys=True, ensure_ascii=False)}"
                       for rk, v in sorted(races.items()))
    Path(out).write_text(f'{head}, "races": {{\n{body}\n}}}}\n', encoding="utf-8")
    return {rk: len(v["facts"]) for rk, v in races.items()}


def checkable_lines(lines, field=None):
    """[(id, text, predicates)] of user lines the frozen claims extractor (systems/verifier_gated.py, v3.3) reads as an
    order, trend or finish claim; field defaults to CHECK_FIELD (numbered placeholders, so horse names do not resolve).
    None when the check fails (advisory only: it never stops a plugin from loading)."""
    try:
        from systems import verifier_gated as V  # imported here: verifier_gated imports this module
        out = []
        for x in lines:
            claims = V.extract_line(x.get("race_key") or "*", field or CHECK_FIELD, x["text"], 30.0)
            preds = sorted({c["predicate"] for c in claims} - set(UNCHECKABLE))
            if preds:
                out.append((x["id"], x["text"], preds))
        return out
    except Exception as e:  # noqa: BLE001 (advisory check)
        LOG.warning("user-line claim check skipped: %s: %s", type(e).__name__, e)
        return None


def speed_prior(distance_m):
    """Assumed mean race speed (m/s) for a distance (SPEED_PRIOR_MPS)."""
    return next(v for d, v in SPEED_PRIOR_MPS if d is None or distance_m <= d)


def race_phase(e_s, distance_m):
    """Race phase at e_s seconds after the official start for a card distance, from the speed prior only (causal, no
    race data): pre (e < 0), start (e < START_S), early (covered < distance / 3), mid, turn (remaining <= TURN_M),
    straight (remaining <= STRAIGHT_M), finish (remaining <= 0), post (covered >= POST_FACTOR * distance); "any" when
    the distance is missing. pre and finish are not user tags."""
    try:
        d = float(distance_m)
    except (TypeError, ValueError):
        return "any"
    if not d > 0:
        return "any"
    if e_s < 0:
        return PRE
    if e_s < START_S:
        return "start"
    covered = speed_prior(d) * e_s
    remaining = d - covered
    if covered >= POST_FACTOR * d:
        return "post"
    if remaining <= 0:
        return FINISH
    if remaining <= STRAIGHT_M:
        return "straight"
    if remaining <= TURN_M:
        return "turn"
    return "early" if covered < d * EARLY_FRACTION else "mid"


def phase_info(race, t):
    """Step-meta record of the phase estimate for a RaceView at video-clock t (PHASE_CLOCK: the dispatch time)."""
    e, d = t - race.start_offset_s, (race.card or {}).get("distance_m")
    out = {"phase": race_phase(e, d), "e_s": round(e, 3), "clock": PHASE_CLOCK, "distance_m": d}
    if out["phase"] == "any":
        out["note"] = "no distance_m on the card: any-tagged lines only"
    return out


def _pick(fits, about):
    """Existing order rule: a line about no runner first, then one about a runner in `about` (in that order), else
    the first."""
    return next((x for x in fits if not x["about"]), None) or \
        next((x for a in about for x in fits if a in x["about"]), fits[0] if fits else None)


def _pick_sheet(fits, confirmed, phase):
    """Sheet tier (spec section 5, teammate's rule 7.4 step 3): participant lines only about runners in `confirmed`
    (front first), then the unused race-level lines (all of them when nobody is confirmed); in the start window (pre,
    start) race-level lines come first."""
    race = [x for x in fits if x["level"] == "race"]
    part = [x for c in confirmed for x in fits if x["level"] == "participant" and c in x["about"]]
    order = race + part if phase in (PRE, "start") else part + race
    return order[0] if order else None


class Inventory:
    """Lines for one race, used at most once each: user lines, then sheet lines (sheet=sheet_for(...)), then the card
    lines (without the ones that state a fact the sheet has)."""

    def __init__(self, card, user_lines=(), include_card=True, seed=None, sheet=None):
        sheet_ls = sheet_lines(sheet)
        facts = {x["fact"] for x in sheet_ls}
        cards = [x for x in (card_lines(card, seed) if include_card else []) if not card_duplicates(x, facts)]
        self.lines = list(user_lines) + sheet_ls + cards
        self.has_sheet = bool(sheet_ls)
        ids = [x["id"] for x in self.lines]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate line ids in the inventory")
        self.used = []

    def next(self, about=(), max_words=None, phase=None, confirmed=()):
        """The next unused line that fits max_words: lines about no runner (race facts, general user lines) first, then
        one about a runner in `about` (in that order), else the next in order; marks it used. With a phase, only lines
        tagged with it or any are allowed, in tiers: user lines tagged with the phase, user lines tagged any, sheet
        lines (count as any; _pick_sheet with `confirmed` = saddle numbers confirmed in the current frames, front
        first), card lines (count as any; with sheet lines, card lines about a runner only for confirmed runners); the
        rule above applies inside the user and card tiers. With sheet lines a missing phase counts as "any". None when
        nothing is left."""
        fits = [x for x in self.lines if x["id"] not in self.used
                and (max_words is None or len(x["text"].split()) <= max_words)]
        if phase is None and not self.has_sheet:
            picks = [_pick(fits, about)]
        else:
            phase = phase or "any"
            user = [x for x in fits if x["source"] == "user"]
            picks = (_pick(t, about) for t in (
                [x for x in user if phase in x.get("phase", ["any"])],
                [x for x in user if phase not in x.get("phase", ["any"]) and "any" in x.get("phase", ["any"])]))
            cards = [x for x in fits if x["source"] not in ("user", "sheet")
                     and (not self.has_sheet or not x["about"] or set(x["about"]) & set(confirmed))]
            picks = [*picks, _pick_sheet([x for x in fits if x["source"] == "sheet"], list(confirmed), phase),
                     _pick(cards, about)]
        pick = next((p for p in picks if p is not None), None)
        if pick is not None:
            self.used.append(pick["id"])
        return pick

    def remaining(self):
        return len(self.lines) - len(self.used)


def state_line(front, names):
    """Safe order template naming only `front` (saddle numbers, front first, at most three used): every position it
    states is in the list it was given. None for an empty list."""
    front = [int(x) for x in front][:3]
    if not front:
        return None
    nm = [f"number {n}, {proper(names.get(n, ''))}".rstrip(", ") for n in front]
    if len(front) == 1:
        return f"{nm[0][0].upper()}{nm[0][1:]}, is in front."
    rest = _join(nm[1:])
    return f"{nm[0][0].upper()}{nm[0][1:]}, leads from {rest}."


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] != ["build-sheets"] or len(sys.argv) > 4:
        raise SystemExit("usage: python -I systems/fallback.py build-sheets [SHEET_DIR [OUT]]")
    n = build_sheets(*(Path(a) for a in sys.argv[2:]))
    print(f"wrote {sys.argv[3] if len(sys.argv) > 3 else SHEETS_FILE} ({len(n)} races, {sum(n.values())} usable facts)")
