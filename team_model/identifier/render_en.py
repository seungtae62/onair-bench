"""English renderer for the team identifier's live.json (teammate live_run.py, v11 and v12 pattern lines).

Each event is rendered from its structured fields (said_order, leader, statements, order, winner, racecard), never by
translating the Korean text, and says what the Korean line asserts and nothing more. The Korean line is rebuilt from
the same fields with a port of live_run.py's Lines patterns (incl. its alternation counter and repeat detection) and
must equal the logged line, so a misread field refuses the race instead of rendering a claim the model never made.
Phrasing, the expected extracted claims and the reasons: team_model/identifier/RENDER_EN.md.

Card (English, e.g. team_model/identifier/make_cards.py): {date, place, race, distance, runners: [{number, name}]};
place may be Korean ("서울") or English ("Seoul"); names in title case. It must be the card the run was given (its
runners equal live.json's racecard runners), so the English names are the ones behind the logged line. Counts, race,
distance and place in the English lines come from live.json's racecard (what the Korean line said).

The teammate's code is never imported or run: the Korean patterns below are a re-implementation, checked line by line
against the logged output.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RENDER_VERSION = "render-en-v1"
PLACE_EN = {"서울": "Seoul", "Seoul": "Seoul", "부산경남": "Busan", "부산": "Busan", "Busan": "Busan", "제주": "Jeju",
            "Jeju": "Jeju"}
CONFIGS = ("v11", "v12")


class RenderError(ValueError):
    pass


# ---------------------------------------------------------------- cards
def check_card(card):
    """Problems of an English card (list of str)."""
    bad = []
    if not isinstance(card, dict):
        return ["card must be a JSON object"]
    for k in ("date", "place", "race", "distance", "runners"):
        if k not in card:
            bad.append(f"card misses {k!r}")
    if bad:
        return bad
    if card["place"] not in PLACE_EN:
        bad.append(f"card place {card['place']!r} is not one of {sorted(PLACE_EN)}")
    if not isinstance(card["runners"], list):
        return bad + ["card runners must be a list"]
    nums = []
    for r in card["runners"]:
        if not (isinstance(r, dict) and isinstance(r.get("number"), int) and not isinstance(r.get("number"), bool)
                and isinstance(r.get("name", ""), (str, type(None)))):
            bad.append(f"card runner {r!r} must be {{number: int, name: str}}")
            continue
        nums.append(r["number"])
    if len(nums) != len(set(nums)):
        bad.append(f"card runner numbers repeat: {nums}")
    return bad


def clean_name(name):
    """Name words without sentence or clause punctuation at their edges ('Powerful Mr.' -> 'Powerful Mr'): the
    extractor would end the sentence at 'Mr.' and the resolver ignores punctuation anyway."""
    return " ".join(w.strip(".,;:?!") for w in str(name or "").split() if w.strip(".,;:?!"))


def runner_list(card):
    return [(r.get("number"), r.get("name")) for r in card.get("runners") or [] if isinstance(r, dict)]


def card_problems(card, ko, same_runners=True):
    """Problems between the English card and live.json's racecard: same race and meeting and, with same_runners, the
    same (number, name) list (the card the run was given)."""
    bad = check_card(card)
    if bad:
        return bad
    for k in ("date", "race", "distance"):
        if card[k] != ko.get(k):
            bad.append(f"card {k} {card[k]!r} differs from live.json racecard {ko.get(k)!r}")
    if PLACE_EN.get(card["place"]) != PLACE_EN.get(ko.get("place")):
        bad.append(f"card place {card['place']!r} is not live.json's {ko.get('place')!r}")
    if same_runners and runner_list(card) != runner_list(ko):
        bad.append("card runners (number, name) differ from live.json's racecard: not the card the run was given")
    return bad


# ---------------------------------------------------------------- Korean patterns (port of live_run.Lines)
def josa(word, a="이", b="가"):
    c = word[-1]
    return a if "가" <= c <= "힣" and (ord(c) - 0xAC00) % 28 else b


class KoLines:
    """live_run.Lines, rebuilt: returns (Korean line, parts). parts are the structured content of the line."""

    def __init__(self, ko_card, names, config):
        self.card, self.k, self.last, self.config = ko_card, 0, None, config
        self.name = {r["number"]: r["name"] for r in ko_card["runners"]} if names else {}
        high = [r["number"] for r in ko_card["runners"] if r["number"] >= 11]
        self.high = high[0] if len(high) == 1 else None

    def number(self, n):
        return self.high if n >= 11 else n

    def label(self, n):
        return f"{n}번 {self.name[n]}" if n in self.name else f"{n}번"

    def pick(self, options):
        return options[self.pick_i(len(options))]

    def pick_i(self, n):
        self.k += 1
        return self.k % n

    def start(self, ev):
        c = self.card
        return (f"{c['place']} {c['race']}경주 {c['distance']}m, {len(c['runners'])}두가 출발했습니다.",
                {"type": "start", "race": c["race"], "place": c["place"], "distance": c["distance"],
                 "runners": len(c["runners"])})

    def filler(self, race_time):
        c, s, i = self.card, int(race_time), self.pick_i(2)
        line = [f"{c['place']} {c['race']}경주 {c['distance']}m, 출발 후 {s}초가 지났습니다.",
                f"{c['distance']}m 경주, 출발 후 {s}초입니다."][i]
        return line, {"type": "filler", "variant": ("long", "short")[i], "seconds": s, "race": c["race"],
                      "place": c["place"], "distance": c["distance"]}

    def point(self, ev):
        """v11 lines: leader, leading-group membership, one 'ahead' pair when there is no leader."""
        lead = self.number(ev["leader"]) if ev.get("leader") else None
        group = [m for m in (self.number(n) for n in ev["statements"]) if m and m != lead]
        key = (lead, tuple(sorted(group)))
        same, self.last = bool(key == self.last and (lead or group)), key
        gl = ", ".join(self.label(n) for n in group)
        base = {"type": "v11", "leader": lead, "group": group, "pair": None, "still": same}
        if lead:
            ll = self.label(lead)
            if same:
                return self.pick([f"여전히 선두는 {ll}.", f"{ll}, 계속 선두입니다."]) + (
                    f" 선두권에 {gl}." if group else ""), base
            head = self.pick([f"선두는 {ll}.", f"{ll}{josa(ll)} 선두입니다.", f"{ll}, 선두에 있습니다."])
            return head + (" " + self.pick([f"선두권에 {gl}.", f"{gl}도 선두권입니다."]) if group else ""), base
        if group:
            pair = next((o for o in ev.get("order", []) if self.number(o["ahead"]) in group
                         and self.number(o["behind"]) in group), None)
            if pair and not same:
                a, b = self.number(pair["ahead"]), self.number(pair["behind"])
                la, lb = self.label(a), self.label(b)
                return f"선두권에 {gl}. {la}{josa(la)} {lb}보다 앞에 있습니다.", dict(base, pair=[a, b])
            if same:
                return self.pick([f"선두권은 그대로 {gl}.", f"{gl}, 계속 선두권입니다."]), base
            return self.pick([f"선두권에 {gl}{josa(gl)} 있습니다.", f"{gl}, 선두권에서 달립니다."]), base
        return self.filler(ev["race_time"])

    def point5(self, ev):
        """v12 lines: the leader, then the other named horses of the first five front to back (said_order)."""
        said = [list(g) for g in ev["said_order"]]
        lead = self.number(ev["leader"]) if ev.get("leader") else None
        if lead and said[:1] != [[lead]]:
            raise RenderError(f"said_order {said} does not open with the stated leader {lead}")
        rest = said[1:] if lead else said
        key = tuple(tuple(g) for g in said)
        same, self.last = key == self.last and bool(said), key

        def part(grp):
            if len(grp) == 1:
                return f"{grp[0]}번"
            return "과 ".join(f"{m}번" for m in grp[:-1]) + f"{josa(str(grp[-1]) + '번', '과', '와')} {grp[-1]}번 나란히"

        tail = ", ".join(part(g) for g in rest)
        base = {"type": "v12", "leader": lead, "groups": rest, "still": same}
        if lead:
            ll = self.label(lead)
            if same:
                return self.pick([f"여전히 선두는 {ll}.", f"{ll}, 계속 선두입니다."]) + (
                    f" 그 뒤로 {tail}." if rest else ""), base
            return self.pick([f"선두는 {ll}.", f"{ll}{josa(ll)} 선두입니다."]) + (
                " " + self.pick([f"그 뒤로 {tail}.", f"이어서 {tail}."]) if rest else ""), base
        if rest:
            if same:
                return self.pick([f"순서는 그대로, 앞에서부터 {tail}.", f"앞에서부터 {tail}, 그대로입니다."]), base
            return self.pick([f"앞에서부터 {tail}.", f"선두권은 앞에서부터 {tail}."]), base
        return self.filler(ev["race_time"])

    def finish(self, ev):
        c = self.card
        w = self.number(ev["winner"]) if ev.get("winner") else None
        if w:
            lw = self.label(w)
            return f"결승선 통과! {lw}{josa(lw)} 가장 먼저 들어옵니다!", {"type": "finish", "winner": w}
        return f"결승선을 통과했습니다. {c['place']} {c['race']}경주가 끝났습니다.", {
            "type": "finish", "winner": None, "race": c["race"], "place": c["place"]}

    def event(self, ev):
        kind = ev.get("kind")
        if kind == "start":
            return self.start(ev)
        if kind == "finish":
            return self.finish(ev)
        if kind == "point":
            return self.point5(ev) if self.config == "v12" else self.point(ev)
        raise RenderError(f"unknown event kind {kind!r}")


def config_of(live):
    conf = str(live.get("configuration", ""))
    cfg = next((c for c in CONFIGS if conf.startswith(c + " ")), None)
    if cfg is None:
        raise RenderError(f"configuration {conf!r} is neither v11 nor v12")
    points = [e for e in live.get("events", []) if e.get("kind") == "point"]
    if any(("said_order" in e) != (cfg == "v12") for e in points):
        raise RenderError(f"configuration {cfg} but said_order is {'missing' if cfg == 'v12' else 'present'}")
    return cfg


def read_korean(live):
    """(config, names used, [(event, Korean line rebuilt, parts)]): the setting (names on / off) under which every
    logged line is rebuilt exactly; RenderError if neither reproduces the log."""
    cfg = config_of(live)
    misses = []
    for names in (True, False):
        ko, out = KoLines(live["racecard"], names, cfg), []
        for i, ev in enumerate(live["events"]):
            line, parts = ko.event(ev)
            if line != ev.get("line"):
                misses.append((i, names, ev.get("line"), line))
                break
            out.append((ev, line, parts))
        else:
            return cfg, names, out
    i, names, got, want = max(misses, key=lambda m: m[0])  # the setting that matched the longer prefix
    raise RenderError(f"event {i}: logged line {got!r} is not rebuilt from its fields (names={names}: {want!r})")


# ---------------------------------------------------------------- English
_EXTRACTOR = {}


def extractor():
    """The frozen extractor's modules, fields (runners.csv) and generic tokens, loaded once."""
    if not _EXTRACTOR:
        sys.path.insert(0, str(ROOT / "src/claims"))
        import extract as EX
        import names as N
        fields = N.load_fields()
        _EXTRACTOR.update(EX=EX, N=N, fields=fields, common=EX.build_common(fields, N.load_video_ids()))
    return _EXTRACTOR


def card_field(card):
    """A resolver field from the card ({saddle no.: name}, as names.load_fields gives runners.csv)."""
    return {r["number"]: clean_name(r.get("name")).upper() for r in card["runners"]}


def place_is_a_horse(texts, place, field):
    """True if the extractor's resolver reads the place word in any of texts as a runner of field (11-01 R11 "Love In
    Seoul", 11-15 R06 "Soul Beat")."""
    x = extractor()
    for text in texts:
        toks = x["EX"].tokenize(x["EX"].lines_to_words([{"t_video": 0.0, "text": text}]))
        at = [i for i, t in enumerate(toks) if t["n"] == place.lower()]
        if any(m.i0 <= i <= m.i1 for m in x["N"].Resolver(field, x["common"]).find(toks, x["common"]) for i in at):
            return True
    return False


class English:
    """Sentences with the claims each one is meant to carry (checked against src/claims/extract.py in the tests)."""

    def __init__(self, card, names, ko, field=None):
        self.place = PLACE_EN[card["place"]]
        self.names = {r["number"]: clean_name(r.get("name")) for r in card["runners"]} if names else {}
        # " at Seoul" unless the resolver reads the word as a runner of this race's field
        self.at = f" at {self.place}"
        probe = [self.sentences({"type": "start", "race": ko["race"], "place": ko["place"], "distance": ko["distance"],
                                 "runners": len(ko["runners"])})[0][0],
                 self.sentences({"type": "filler", "variant": "long", "seconds": 21, "race": ko["race"],
                                 "place": ko["place"], "distance": ko["distance"]})[0][0],
                 self.sentences({"type": "finish", "winner": None, "race": ko["race"], "place": ko["place"]})[1][0]]
        if place_is_a_horse(probe, self.place, field if field is not None else card_field(card)):
            self.at = ""

    def horse(self, n, named=True):
        """'number 5, Winner Rising,' (appositive name, comma after it) or 'number 5'."""
        nm = self.names.get(n) if named else None
        return f"number {n}, {nm}," if nm else f"number {n}"

    @staticmethod
    def join(items):
        """'a and b' / 'a, b and c'; an item that already ends with a comma (an appositive name) takes no extra one."""
        if len(items) == 1:
            return items[0]
        out = items[0]
        for x in items[1:-1]:
            out += (" " if out.endswith(",") else ", ") + x
        return out + " and " + items[-1]

    @staticmethod
    def cap(s):
        return s[0].upper() + s[1:]

    def sentences(self, parts):
        """[(text, claims, facts, shape)] for one event."""
        t = parts["type"]
        if t == "start":
            return [(f"They're off in race {parts['race']}{self.at}, a field of "
                     f"{parts['runners']} over {parts['distance']} metres.", [],
                     [("meeting", parts["race"]), ("runners", parts["runners"]), ("distance", parts["distance"])],
                     "start")]
        if t == "filler":
            if parts["variant"] == "long":
                return [(f"Race {parts['race']}{self.at} over {parts['distance']} metres, "
                         f"{parts['seconds']} seconds since the start.", [],
                         [("meeting", parts["race"]), ("distance", parts["distance"])], "filler_long")]
            return [(f"A {parts['distance']} metre race, {parts['seconds']} seconds since the start.", [],
                     [("distance", parts["distance"])], "filler_short")]
        if t == "finish":
            w = parts["winner"]
            if w:
                return [(f"{self.cap(self.horse(w))} is first past the post!", [("wins", w, None)], [], "wins")]
            return [("They have crossed the line.", [], [], "finish_line"),
                    (f"Race {parts['race']}{self.at} is over.", [], [("meeting", parts["race"])],
                     "finish_over")]
        if t == "v12":
            return self.v12(parts)
        if t == "v11":
            return self.v11(parts)
        raise RenderError(f"unknown parts type {t!r}")

    def leads(self, lead, still):
        return (f"{self.cap(self.horse(lead))} {'still ' if still else ''}leads.", [("leads", lead, None)], [],
                "leads_still" if still else "leads")

    def v12(self, p):
        lead, still, out = p["leader"], p["still"], []
        groups = ([[lead]] if lead else []) + [list(g) for g in p["groups"]]
        if lead:
            out.append(self.leads(lead, still))
        s = "still " if still and not lead else ""  # "여전히 선두는 X" repeats the leader only, "그대로" the whole order
        tag = "_still" if s else ""
        if not lead and len(groups) == 1 and len(groups[0]) == 1:
            return [(f"Number {groups[0][0]} is {s}in the front group.", [], [], "member" + tag)]
        for i, g in enumerate(groups):
            if len(g) > 1:
                out.append((self.cap(self.join([f"number {m}" for m in g])) + f" are {s}side by side.", [], [],
                            "abreast" + tag))
            for x in g:
                for y in groups[i + 1] if i + 1 < len(groups) else []:
                    out.append((f"Number {x} is {s}ahead of number {y}.", [("ahead_of", x, y)], [], "ahead" + tag))
        if not lead:  # "(선두권은) 앞에서부터 ...": the order is the front of the field
            text, cl, fa, shape = out[0]
            out[0] = ("In the front group, " + text[0].lower() + text[1:], cl, fa, "front_" + shape)
        return out

    def v11(self, p):
        lead, group, pair, still = p["leader"], p["group"], p["pair"], p["still"]
        out = [self.leads(lead, still)] if lead else []
        if group:
            s = "still " if still and not lead else ""
            items = [self.horse(n) for n in group]
            out.append((self.cap(self.join(items)) + f" {'is' if len(group) == 1 else 'are'} {s}in the front group.",
                        [], [], ("member" if len(group) == 1 else "members") + ("_still" if s else "")))
        if pair:
            out.append((f"Number {pair[0]} is ahead of number {pair[1]}.", [("ahead_of", pair[0], pair[1])], [],
                        "ahead"))
        return out


def state_of(parts, abstain):
    """Running order for metric 3a: front to back, None for an unnamed place. None (no state) on order-abstain steps:
    the scorer then keeps the last stated order, as with B3 / B4."""
    if abstain:
        return None
    t = parts["type"]
    if t == "finish":
        return [parts["winner"]]
    if t == "v12":
        flat = [m for g in parts["groups"] for m in g]
        return [parts["leader"]] + flat if parts["leader"] else [None] + flat
    if t == "v11":  # the leading group is a set (statements are sorted by number); the pair is its only order
        group = list(parts["group"])
        if parts["leader"]:
            return [parts["leader"]] + group
        if parts["pair"]:
            a, b = parts["pair"]
            return [None, a, b] + [m for m in group if m not in (a, b)]
        return [None] + group
    raise RenderError(f"no state for parts type {t!r}")


def abstain_of(parts):
    """order_abstain: the start, a time filler and a finish without a winner call assert no order."""
    return parts["type"] in ("start", "filler") or (parts["type"] == "finish" and not parts["winner"])


def claim_dict(c):
    pred, s, o = c
    return {"predicate": pred, "subject": [s], **({"object": [o]} if o is not None else {})}


def render_live(live, card, field=None, same_runners=True):
    """live.json + English card -> one step per event:
    {step, event, ko, text, sentences: [{text, shape, claims, facts}], order_abstain, state (None = omitted), parts}.
    field: the extractor's field for the race (names.load_fields()[race_key]); default: the card's names."""
    if not isinstance(live, dict) or not isinstance(live.get("racecard"), dict) or \
            not isinstance(live.get("events"), list):
        raise RenderError("live.json needs a racecard object and an events list")
    bad = card_problems(card, live["racecard"], same_runners)
    if bad:
        raise RenderError("; ".join(bad))
    cfg, names, rows = read_korean(live)
    en = English(card, names, live["racecard"], field)
    out = []
    for i, (ev, ko, parts) in enumerate(rows):
        sents = en.sentences(parts)
        used = {int(x) for text, *_ in sents for x in re.findall(r"[Nn]umber (\d+)", text)}
        missing = sorted(used - {r["number"] for r in card["runners"]})
        if missing:
            raise RenderError(f"event {i}: numbers {missing} are not on the English card")
        abstain = abstain_of(parts)
        out.append({"step": i, "event": ev["kind"], "ko": ko, "text": " ".join(s[0] for s in sents),
                    "sentences": [{"text": s, "shape": shape, "claims": [claim_dict(c) for c in cl],
                                   "facts": [{"field": f, "value": v} for f, v in fa]} for s, cl, fa, shape in sents],
                    "order_abstain": abstain, "state": state_of(parts, abstain), "parts": parts})
    return {"config": cfg, "names": names, "place_said": bool(en.at), "steps": out}
