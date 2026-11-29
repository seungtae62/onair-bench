"""Sentence-level checks of the claim extractor. Run: uv run python -I src/claims/test_claims.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir
import extract as E  # noqa: E402

FIELD = {1: "SMART GRAND", 2: "TOO BIRD HIT", 3: "GRAND POKPUNG", 4: "BINNALEEDS", 5: "RESPIRE",
         6: "NURI JEWANG", 7: "RAON THE RIPON", 8: "CAP MAWANG", 9: "PASA ACE", 10: "HWARYEOHAN YUSAN",
         11: "OVER AND OVER"}


def run(text):
    words = [{"t": 0.5 * i, "w": w} for i, w in enumerate(text.split())]
    claims, _ = E.extract_race("T", words, FIELD, set())
    return [(c["predicate"], c["subject"], c["k"], c["object"], c["hedge"], c["correction"], c["resolver"])
            for c in claims if c["predicate"] != "other"]


def has(out, pred, subj, k=None, obj=None):
    return any(p == pred and s == subj and (k is None or kk == k) and (obj is None or o == obj)
               for p, s, kk, o, *_ in out)


CASES = [
    # (text, check(out) -> bool, description)
    ("Respire in second place.", lambda o: has(o, "rank", [5], 2), "rank after name"),
    ("Third is Passer Ace.", lambda o: has(o, "rank", [9], 3), "ordinal first"),
    ("Respire fourth to the outside is Passer Ace.",
     lambda o: has(o, "rank", [9], 4) and not has(o, "rank", [5]), "ordinal opens the next clause"),
    ("Smart Grand gets a second win on the inside.", lambda o: not has(o, "rank", [1]) and not has(o, "wins", [1]),
     "'a second win(d)' is not a position"),
    ("Respire isn't making progress yet.", lambda o: not has(o, "gaining", [5]), "negation"),
    ("Respire then leads Passer Ace.", lambda o: not has(o, "leads", [5]), "'then leads X' is a call list"),
    ("Passer Ace from Round the Rippin.", lambda o: has(o, "ahead_of", [9], obj=[7]), "'X from Y' in running"),
    ("Round the Rippin to win it. Respire will be second. Passer Ace was third, then came Smart Grand, Nury Jiwang.",
     lambda o: has(o, "wins", [7]) and has(o, "finish_rank", [5], 2) and has(o, "finish_rank", [9], 3)
     and has(o, "finish_rank", [1], 4) and has(o, "finish_rank", [6], 5), "finish phase and then-came list"),
    ("Round the Rippin wins it from Respire.", lambda o: has(o, "wins", [7]) and has(o, "finish_rank", [5], 2),
     "'wins from Y' gives Y second"),
    ("Smart Grand, Two Bird Hit, they're starting to run on.",
     lambda o: has(o, "gaining", [1]) and has(o, "gaining", [2]), "list subject"),
    ("Respire in front. Goes on two lengths from Passer Ace.",
     lambda o: has(o, "ahead_of", [5], obj=[9]) and any(r == "pronoun" for *_, r in o), "subject-less sentence"),
    ("Passer Ace maybe in third.", lambda o: any(p == "rank" and h == "hedged" for p, _, _, _, h, _, _ in o),
     "hedge"),
    ("Respire wins it. No, Passer Ace was second.", lambda o: any(c for p, _, _, _, _, c, _ in o if p ==
                                                                   "finish_rank"), "correction"),
    ("Sixth place in the pink cap is Camp Ma Wang.", lambda o: has(o, "rank", [8], 6), "cap colour + name"),
    ("Second five Respire.", lambda o: has(o, "finish_rank", [5], 2), "result read-out with saddle number"),
    ("Second four Respire.", lambda o: not has(o, "finish_rank", [5]), "saddle number disagrees with name"),
    ("Binnaleeds to the outside.", lambda o: not has(o, "leads", [4]) and has(o, "lateral", [4]),
     "predicate word inside a name"),
    ("Respire and Passer Ace at the back.", lambda o: not has(o, "last", [9]), "two horses at the back"),
    ("Respire leads.", lambda o: has(o, "leads", [5]), "sentence-final 'leads'"),
    ("Respire, leads by a length.", lambda o: has(o, "leads", [5]), "comma after the subject"),
    ("Respire leads Passer Ace.", lambda o: not has(o, "leads", [5]) and has(o, "ahead_of", [5], obj=[9]),
     "'leads X' is ahead_of only"),
    ("Respire, who leads the rear group.", lambda o: not has(o, "leads", [5]), "leads the rear group"),
    ("Passer Ace leading the chasing pack.", lambda o: not has(o, "leads", [9]), "leading the chasing pack"),
    ("It's Passer Ace getting closer.", lambda o: not has(o, "leads", [9]) and has(o, "gaining", [9]),
     "'It's X <other predicate>' is not leads"),
    ("It's Passer Ace kicking on.", lambda o: has(o, "leads", [9]), "'It's X kicking on' keeps leads"),
    ("It's Passer Ace in second.", lambda o: not has(o, "leads", [9]) and has(o, "rank", [9], 2),
     "'It's X in second' is rank"),
    ("It's Passer Ace now third.", lambda o: not has(o, "leads", [9]), "'It's X now third' is not leads"),
    ("It is Respire, Passer Ace and Smart Grand heading into the straight.", lambda o: not has(o, "leads", [5]),
     "'It is A, B and C' is a list"),
    ("It is Respire, Passer Ace putting up a fight though.", lambda o: has(o, "leads", [5]),
     "'It is A, B <verb>' keeps leads"),
    ("Respire at the back of this leading group.", lambda o: not has(o, "last", [5]), "back of a group"),
    ("Respire at the back of the field.", lambda o: has(o, "last", [5]), "back of the field"),
    ("Respire is at the tail of this.", lambda o: has(o, "last", [5]), "'at the tail of this' is last"),
    ("Respire and Passer Ace fourth and fifth.", lambda o: has(o, "rank", [5], 4) and has(o, "rank", [9], 5)
     and not has(o, "rank", [9], 4), "paired ordinals"),
    ("Round the Rippin wins it. Respire and Passer Ace were third and fourth.",
     lambda o: has(o, "finish_rank", [5], 3) and has(o, "finish_rank", [9], 4), "paired ordinals after the finish"),
    ("It's Respire getting up late is Passer Ace.", lambda o: has(o, "gaining", [9]) and not has(o, "gaining", [5]),
     "inverted clause goes to the later horse"),
    ("Round the Rippin wins it. Respire fourth. Four away Passer Ace. Then came Smart Grand.",
     lambda o: not any(p == "finish_rank" and s == [1] for p, s, *_ in o), "then-came broken by an unnumbered horse"),
    ("Respire has won his last two starts. Passer Ace in second.",
     lambda o: not has(o, "wins", [5]) and has(o, "rank", [9], 2), "form talk does not end the race"),
    ("Passer Ace, who was second early, now leads.", lambda o: not has(o, "finish_rank", [9]),
     "'second early' is not a finishing position"),
    ("Respire beat Passer Ace last start.", lambda o: not has(o, "wins", [5]), "'beat X last start' is form"),
    ("Third is number nine Passer Ace.", lambda o: has(o, "finish_rank", [9], 3) and not has(o, "rank", [9]),
     "number read-out is a finishing position"),
    ("Second to number five Respire.", lambda o: has(o, "finish_rank", [5], 2), "'second to number five X'"),
    ("In fifth, on the rail is Respire.", lambda o: has(o, "rank", [5], 5), "rank first, comma"),
    ("In third is still Passer Ace.", lambda o: has(o, "rank", [9], 3), "rank first, 'is still'"),
    ("Respire in hot pursuit. Passer Ace starts to improve. Smart Grand has the momentum.",
     lambda o: has(o, "gaining", [5]) and has(o, "gaining", [9]) and has(o, "gaining", [1]), "gaining phrasings"),
    ("Respire is coming back.", lambda o: not has(o, "gaining", [5]), "'coming back' stays out"),
    ("Pink cap of Camp Ma Wang comes forward.", lambda o: has(o, "gaining", [8]), "colour-led subject"),
    ("And the last one to come forward will be Respire.", lambda o: not has(o, "gaining", [5]),
     "gate loading is not gaining"),
    ("Last of all is Over and Over.", lambda o: has(o, "last", [11]), "capitalised generic-word name"),
    ("Respire leads by a length over and over again.", lambda o: not any(11 in s for _, s, *_ in o),
     "lower-case generic words are not a name"),
    ("A blanket finish for second, the runner on the outside.", lambda o: not o,
     "m4 'blanket finish' / 'runner' are not names (see generic_field test)"),
]


def line_mode():
    """Line-level input: every claim takes the line's t_video, lines never share a sentence."""
    lines = [{"race_key": "T", "source": "model:x", "t_video": 40.0, "text": "Respire leads \u2014 Passer Ace second"},
             {"race_key": "T", "source": "model:x", "t_video": 41.5, "text": "on the rail. Round the Rippin wins it."}]
    claims, _ = E.extract_race("T", E.lines_to_words(lines), FIELD, set(), "model:x")
    got = {(c["predicate"], tuple(c["subject"]), c["k"], c["t_video"], c["source"]) for c in claims}
    return ({("leads", (5,), None, 40.0, "model:x"), ("rank", (9,), 2, 40.0, "model:x"),
             ("wins", (7,), None, 41.5, "model:x")} <= got
            and not any(c["predicate"] == "lateral" and c["subject"] == [9] for c in claims))


def generic_field():
    """m4: lower-case generic phrases must not resolve to look-alike names."""
    field = {1: "BLUE FINISH", 2: "WHIZ RUNNER", 3: "ELITE RUN", 4: "B WORK"}
    words = [{"t": 0.5 * i, "w": w} for i, w in enumerate(
        "A blanket finish for second, the runner on the outside, either way they have work to do.".split())]
    claims, _ = E.extract_race("T", words, field, set())
    return not claims


def lines(*texts, version="v2"):
    ls = [{"race_key": "T", "source": "model:x", "t_video": 30.0 + i, "text": x} for i, x in enumerate(texts)]
    claims, _ = E.extract_race("T", E.lines_to_words(ls), FIELD, set(), "model:x", version=version)
    return [(c["predicate"], c["subject"], c["k"], c["object"], c["hedge"], c["correction"], c["resolver"])
            for c in claims if c["predicate"] != "other"]


LINE_CASES = [
    (("Respire in front, Passer Ace second, Smart Grand third.",),
     lambda o: has(o, "leads", [5]) and not has(o, "leads", [9]) and has(o, "rank", [9], 2), "N1 'X in front, Y second'"),
    (("Respire on top — Passer Ace in second.",),
     lambda o: has(o, "leads", [5]) and not has(o, "leads", [9]), "N1 dash-separated"),
    (("Respire out in front, Passer Ace is next.",), lambda o: has(o, "leads", [5]) and not has(o, "leads", [9]),
     "N1 'out in front, Y is next'"),
    (("In front, Respire, Passer Ace second.",), lambda o: has(o, "leads", [5]), "N1 clause-opening 'In front, X'"),
    (("Respire looks beaten.",), lambda o: any(p == "fading" and h == "hedged" for p, _, _, _, h, _, _ in o),
     "N2 bare 'looks' is a hedge"),
    (("If Respire holds on, he wins it.", "Passer Ace in second."),
     lambda o: not any(p == "wins" and h == "assertive" for p, _, _, _, h, _, _ in o) and has(o, "rank", [9], 2),
     "N2 conditional is hedged and does not end the race"),
    (("Can Respire win it?", "Passer Ace in second."),
     lambda o: not any(p == "wins" and h == "assertive" for p, _, _, _, h, _, _ in o) and has(o, "rank", [9], 2),
     "N2 question is hedged and does not end the race"),
    (("Unless Passer Ace finds more, Respire wins.",),
     lambda o: not any(p == "wins" and h == "assertive" for p, _, _, _, h, _, _ in o), "N2 'unless'"),
    (("No. 5 Respire leads by a length.",),
     lambda o: has(o, "leads", [5]) and not any(c for p, _, _, _, _, c, _ in o), "N3 'No. 5' is not a correction"),
    (("#9 Passer Ace in second.",), lambda o: has(o, "rank", [9], 2), "N3 '#9' is a saddle number"),
    (("Respire has won three races.", "Respire in front.", "Passer Ace is third."),
     lambda o: has(o, "leads", [5]) and has(o, "rank", [9], 3) and not has(o, "finish_rank", [9]),
     "M2 'has won' does not end the running phase"),
    (("Respire won his maiden here.", "Passer Ace is third."),
     lambda o: has(o, "rank", [9], 3) and not has(o, "finish_rank", [9]), "M2 'won' does not end the running phase"),
    (("Respire beat Passer Ace.", "Smart Grand is third."),
     lambda o: has(o, "rank", [1], 3), "M2 'beat' does not end the running phase"),
    (("Respire wins it.", "Passer Ace is third."), lambda o: has(o, "finish_rank", [9], 3),
     "M2 present 'wins' still ends it"),
    (("Respire, in front, Passer Ace second.",),
     lambda o: has(o, "leads", [5]) and not has(o, "leads", [9]) and has(o, "rank", [9], 2), "N1 'X, in front, Y'"),
    (("Respire, out in front, from Passer Ace.",), lambda o: not has(o, "leads", [9]), "N1 'X, out in front, from Y'"),
    (("Respire gets first look at it and goes clear.",),
     lambda o: not has(o, "leads", [5], 1) and all(h == "assertive" for p, s, _, _, h, _, _ in o),
     "N2 'first look' is not a hedge or an ordinal"),
    (("Respire looking like the winner, in front.",),
     lambda o: all(h == "hedged" for p, s, _, _, h, _, _ in o if s == [5]), "N2 'looking like' hedges"),
    (("No 5 Respire leads by a length.",),
     lambda o: has(o, "leads", [5]) and not any(c for p, _, _, _, _, c, _ in o), "N3 'No 5' without a period"),
    (("No, Passer Ace is second.",), lambda o: any(c for p, _, _, _, _, c, _ in o), "N3 'No,' is still a correction"),
]


def list_order_cases():
    def lo(text):
        words = [{"t": 0.5 * i, "w": w} for i, w in enumerate(text.split())]
        claims, _ = E.extract_race("T", words, FIELD, set(), list_order=True)
        return {(c["subject"][0], c["object"][0]) for c in claims if c["rule"] == "list_order"}
    checks = [
        ("Respire leads. A length to Passer Ace, two lengths Smart Grand, then came Nury Jiwang.",
         lambda p: {(9, 1), (1, 6)} <= p, "list_order: call with margins"),
        ("Then came Respire followed by Two Bird Hit, Smart Grand and Passer Ace last of all.",
         lambda p: {(5, 2), (2, 1), (1, 9)} <= p, "list_order: then came / followed by list"),
        ("Respire on the inside of Passer Ace, with Smart Grand wider.", lambda p: not p,
         "list_order: level horses give no pairs"),
        ("A length to Respire. Passer Ace is getting closer. Smart Grand runs on.", lambda p: not p,
         "list_order: no call, no pairs"),
        ("Two lengths back to Respire and Passer Ace, the two at the back.", lambda p: (5, 9) not in p,
         "list_order: 'A and B, the two at the back' is level"),
        ("Round the Rippin wins it. Respire, a length to Passer Ace, a half to Smart Grand.", lambda p: not p,
         "list_order: nothing after the finish"),
        ("Smart Grand is behind Passer Ace, behind Respire.", lambda p: (1, 9) not in p and (9, 5) not in p,
         "list_order L1: 'behind' puts the next horse ahead"),
        ("Respire tracked Passer Ace, then came Smart Grand.", lambda p: (5, 9) not in p,
         "list_order L1: 'tracked' is not front-to-back"),
    ]
    return [(desc, check(lo(text)), text, lo(text)) for text, check, desc in checks]


def hedged(o, pred, subj):
    return any(p == pred and s == subj and h == "hedged" for p, s, _, _, h, _, _ in o)


def asserted(o, pred, subj):
    return any(p == pred and s == subj and h == "assertive" for p, s, _, _, h, _, _ in o)


# v3 (model-style phrasing): each case is (lines, check on v3 output, description); v2 must not change
V3_CASES = [
    (("Number 5 Respire clear by two lengths.",), lambda o: has(o, "leads", [5]), "v3 'X clear by two lengths'"),
    (("Respire is well clear in the straight.",), lambda o: has(o, "leads", [5]), "v3 'well clear in the straight'"),
    (("Respire still clear rounding the turn.",), lambda o: has(o, "leads", [5]), "v3 'clear rounding the turn'"),
    (("Respire gets a clear run on the inside.",), lambda o: not has(o, "leads", [5]), "v3 negative 'clear run'"),
    (("Respire keeps clear of trouble.",), lambda o: not has(o, "leads", [5]), "v3 negative 'keeps clear of trouble'"),
    (("It's all clear for Respire.",), lambda o: not has(o, "leads", [5]), "v3 negative 'all clear'"),
    (("Respire working into the clear.",), lambda o: not has(o, "leads", [5]), "v3 negative 'into the clear'"),
    (("Respire clear favourite for this race.",), lambda o: not has(o, "leads", [5]), "v3 negative 'clear favourite'"),
    (("Respire clear of Passer Ace.",), lambda o: not has(o, "leads", [5]) and has(o, "ahead_of", [5], obj=[9]),
     "v3 'clear of X' is ahead_of only"),
    (("Respire maintains a clear lead.", "Passer Ace holding the lead now."),
     lambda o: has(o, "leads", [5]) and has(o, "leads", [9]), "v3 lead-noun verbs"),
    (("Respire extends the margin out front.", "Passer Ace still extending her lead."),
     lambda o: has(o, "leads", [5]) and has(o, "leads", [9]), "v3 'extends the margin' / 'extending her lead'"),
    (("Respire comfortable in front.", "Passer Ace all alone out front."),
     lambda o: has(o, "leads", [5]) and has(o, "leads", [9]), "v3 words before 'in front' / 'out front'"),
    (("Respire is behind the horse in front.",), lambda o: not has(o, "leads", [5]),
     "v3 negative 'behind the horse in front'"),
    (("Respire commands the race.", "Passer Ace holding a commanding advantage."),
     lambda o: has(o, "leads", [5]) and has(o, "leads", [9]), "v3 'commands the race' / 'commanding advantage'"),
    (("Respire dominating this race.", "Passer Ace still well in control."),
     lambda o: has(o, "leads", [5]) and has(o, "leads", [9]), "v3 implied leader wording"),
    (("Respire cruises to an easy victory.", "Passer Ace in second."),
     lambda o: asserted(o, "wins", [5]) and has(o, "finish_rank", [9], 2) and not has(o, "rank", [9]),
     "v3 'cruises to an easy victory' wins and ends the running phase"),
    (("Respire is well on her way to victory.", "Passer Ace in second."),
     lambda o: hedged(o, "wins", [5]) and has(o, "rank", [9], 2), "v3 'on her way to victory' is hedged, phase stays"),
    (("Respire all alone past the post.",), lambda o: has(o, "wins", [5]), "v3 'all alone past the post'"),
    (("Respire is well clear as they cross the line.",), lambda o: has(o, "wins", [5]),
     "v3 'clear as they cross the line'"),
    (("Number 2 Too Bird Hit tracks in second place.", "Passer Ace advances into third."),
     lambda o: has(o, "rank", [2], 2) and has(o, "rank", [9], 3) and has(o, "gaining", [9]), "v3 rank filler verbs"),
    (("Respire shows early speed, with Passer Ace right behind.",), lambda o: has(o, "ahead_of", [5], obj=[9]),
     "v3 'with X right behind'"),
    (("Respire still clear from Passer Ace.",), lambda o: has(o, "ahead_of", [5], obj=[9]) and has(o, "leads", [5]),
     "v3 'clear from X'"),
    (("Passer Ace advances to chase Respire.",), lambda o: has(o, "gaining", [9]), "v3 'advances to chase X'"),
]


def snapshot_cases():
    """v2, v3.1, v3.2 and v3.3 outputs frozen in snapshot_cases.json: the reviewer's adversarial sentences (round 1),
    4 phase sequences, the v3 tests and the reviewer's round-2 probe. Claims beyond v2 must be acceptable: in the
    reviewer's acceptable set (round 1; "Senna K is cruising to an easy victory" only hedged) or, for v3.3 on the
    round-2 probe, a gold or optional reading of that line (alt_predicate counts; k is ignored for leads / wins)."""
    import json
    d = json.loads((Path(__file__).resolve().parent / "snapshot_cases.json").read_text())

    def run(lines, field, ver):
        ls = [{"race_key": "X", "source": "m", "t_video": 30.0 + i, "text": x} for i, x in enumerate(lines)]
        cl, _ = E.extract_race("X", E.lines_to_words(ls), field, set(), "m", version=ver)
        rows = []
        for c in cl:
            if c["predicate"] == "other":
                continue
            r = [c["predicate"], c["subject"][0] if c["subject"] else None, c["k"], (c["object"] or [None])[0],
                 c["hedge"][0], int(c["t_video"] - 30), bool(c.get("post_switch"))]
            if ver in ("v3.2", "v3.3"):
                r += [bool(c.get("running_only")), c.get("alt_predicate")]
            if ver == "v3.3":
                r += [None if c.get("switch_t_video") is None else int(c["switch_t_video"] - 30)]
            rows.append(r)
        return sorted(rows, key=lambda r: json.dumps(r))

    def gold_match(x, g):
        line, pred, s, k, o, h = g
        preds = {x[0]} | ({x[8]} if len(x) > 8 and x[8] else set())
        return (x[5] == line and pred in preds and x[1] == s and x[3] == o and (x[2] == k or pred in {"leads", "wins"})
                and (h is None or x[4] == h))

    results = []
    for r in d["cases"]:
        field = {int(k): v for k, v in d["fields"][r["field"]].items()}
        got = {key: run(r["lines"], field, ver) for ver, key in
               (("v2", "v2"), ("v3.1", "v31"), ("v3.2", "v32"), ("v3.3", "v33"))}
        ok = all(got[key] == sorted(r[key], key=lambda x: json.dumps(x)) for key in ("v2", "v31", "v32", "v33"))
        v2keys = {tuple(x[:4]) for x in got["v2"]}
        if ok and r["acceptable"] is not None:
            acc = {tuple(a) for a in r["acceptable"]}
            for key in ("v31", "v32", "v33"):
                for x in got[key]:
                    if tuple(x[:4]) not in v2keys:  # claims inherited from v2 are not judged here
                        ok &= tuple(x[:4]) in acc and not (r["id"] == "E5" and x[4] != "h")
        if ok and r["set"] == "probe2":
            for x in got["v33"]:
                if tuple(x[:4]) not in v2keys:
                    ok &= any(gold_match(x, g) for g in r["gold"] + r["optional"])
        results.append((f"snapshot {r['set']} {r['id']}", ok, r["lines"], got))
    return results


V33_CASES = [  # (line, check on v3.3 output, description); test field
    ("Respire still well clear of the chasing pack.", lambda o: has(o, "leads", [5]), "v3.3 'clear of the chasing pack'"),
    ("Passer Ace in full command of the chasing group.", lambda o: not has(o, "leads", [9]),
     "v3.3 'command of the chasing group' is not the lead"),
    ("Passer Ace controls things from second.", lambda o: not has(o, "leads", [9]), "v3.3 'from second'"),
    ("Passer Ace holds a narrow advantage over Respire in the battle for second.", lambda o: not has(o, "leads", [9]),
     "v3.3 'in the battle for second'"),
    ("Respire has a margin of two lengths to make up on the leader.", lambda o: not has(o, "leads", [5]),
     "v3.3 'margin of two lengths to make up'"),
    ("Respire stays clear of the kickback out wide.", lambda o: not has(o, "leads", [5]), "v3.3 'clear of the kickback'"),
    ("Respire normally romps to victory from the front.", lambda o: not has(o, "wins", [5]), "v3.3 habit 'normally'"),
    ("Respire cruises to victory when she gets her own way.", lambda o: not has(o, "wins", [5]), "v3.3 habit 'when she'"),
]


def v33_cases():
    out = []
    for line, check, desc in V33_CASES:
        o = lines(line, version="v3.3")
        out.append((desc, check(o), line, o))
    # M1: a later finish call carries its own switch time, and a phase-"*" call takes no running leads twin
    ls = [{"race_key": "T", "source": "m", "t_video": 30.0 + i, "text": x} for i, x in enumerate(
        ["Respire storms to victory!", "Passer Ace still clear.", "Passer Ace well clear as they cross the line.",
         "Smart Grand second."])]
    cl, _ = E.extract_race("T", E.lines_to_words(ls), FIELD, set(), "m", version="v3.3")
    got = {(c["predicate"], c["subject"][0], c.get("alt_predicate"), bool(c.get("running_only")),
            c.get("switch_t_video")) for c in cl if c["predicate"] != "other"}
    want = {("wins", 5, None, False, None), ("leads", 9, None, True, 30.0), ("wins", 9, None, False, None),
            ("finish_rank", 1, "rank", False, 32.0)}
    out.append(("v3.3 later finish call updates switch_t_video; no leads twin on a phase-* call", got == want,
                ls, got))
    return out


def post_switch_case():
    """v3.1 keeps the running reading after the phase switch, tagged post_switch (no rank -> finish_rank)."""
    ls = [{"race_key": "T", "source": "m", "t_video": 30.0 + i, "text": x}
          for i, x in enumerate(["Respire wins it.", "Passer Ace second.", "Smart Grand closing fast."])]
    cl, _ = E.extract_race("T", E.lines_to_words(ls), FIELD, set(), "m", version="v3.1")
    got = {(c["predicate"], c["subject"][0], c["k"], bool(c.get("post_switch"))) for c in cl if c["predicate"] != "other"}
    cl2, _ = E.extract_race("T", E.lines_to_words(ls), FIELD, set(), "m", version="v3.1", post_switch=False)
    got2 = {(c["predicate"], c["subject"][0], c["k"], bool(c.get("post_switch"))) for c in cl2 if c["predicate"] != "other"}
    return got == {("wins", 5, None, False), ("finish_rank", 9, 2, False), ("rank", 9, 2, True),
                   ("gaining", 1, None, True)} and got2 == {("wins", 5, None, False), ("finish_rank", 9, 2, False)}


def v32_cases():
    """v3.2: the finish call ends the running phase (v2-style claims), the running reading rides along."""
    def run(lines):
        ls = [{"race_key": "T", "source": "m", "t_video": 30.0 + i, "text": x} for i, x in enumerate(lines)]
        cl, _ = E.extract_race("T", E.lines_to_words(ls), FIELD, set(), "m", version="v3.2")
        return {(c["predicate"], c["subject"][0] if c["subject"] else None, c["k"], c["hedge"][0],
                 bool(c.get("post_switch")), bool(c.get("running_only")), c.get("alt_predicate"),
                 c.get("switch_t_video")) for c in cl if c["predicate"] != "other"}
    return [
        ("v3.2 finish call: ordinal is finish_rank with alt rank; gaining is running_only",
         run(["Respire wins it.", "Passer Ace second.", "Smart Grand closing fast."]) ==
         {("wins", 5, None, "a", False, False, None, None), ("finish_rank", 9, 2, "a", True, False, "rank", 30.0),
          ("gaining", 1, None, "a", True, True, None, 30.0)}),
        ("v3.2 'romps to victory' ends the running phase again",
         run(["Respire romps to victory.", "Passer Ace second, Smart Grand third."]) ==
         {("wins", 5, None, "a", False, False, None, None), ("finish_rank", 9, 2, "a", True, False, "rank", 30.0),
          ("finish_rank", 1, 3, "a", True, False, "rank", 30.0)}),
        ("v3.2 progressive '-ing to victory' is hedged and does not end the phase",
         run(["Respire is cruising to an easy victory.", "Passer Ace in second.",
              "Respire still leads inside the final furlong."]) ==
         {("wins", 5, None, "h", False, False, None, None), ("rank", 9, 2, "a", False, False, None, None),
          ("leads", 5, None, "a", False, False, None, None)}),
        ("v3.2 post-race 'It is X' is wins with alt leads (one claim)",
         run(["Respire wins it.", "It is Respire!"]) ==
         {("wins", 5, None, "a", False, False, None, None), ("wins", 5, None, "a", True, False, "leads", 30.0)}),
    ]


def main():
    bad = 0
    for desc, ok, text, out in v33_cases():
        bad += not ok
        print(("ok   " if ok else "FAIL ") + desc + ("" if ok else f" | {text} -> {out}"))
    for desc, ok in v32_cases():
        bad += not ok
        print(("ok   " if ok else "FAIL ") + desc)
    snaps = snapshot_cases()
    for desc, ok, text, out in snaps:
        bad += not ok
        if not ok:
            print("FAIL " + desc + f" | {text} -> {out}")
    print(f"{'ok  ' if all(ok for _, ok, _, _ in snaps) else 'FAIL'} {len(snaps)} snapshot cases (v2 and v3.1)")
    ok = post_switch_case()
    bad += not ok
    print(("ok   " if ok else "FAIL ") + "v3.1 post_switch keeps the running reading (and --no-post-switch drops it)")
    for desc, ok, text, out in list_order_cases():
        bad += not ok
        print(("ok   " if ok else "FAIL ") + desc + ("" if ok else f" | {text} -> {out}"))
    ok = generic_field()
    bad += not ok
    print(("ok   " if ok else "FAIL ") + "m4 generic phrases with a look-alike field")
    ok = line_mode()
    bad += not ok
    print(("ok   " if ok else "FAIL ") + "line-level input times and sentence breaks")
    for texts, check, desc in V3_CASES:
        out = lines(*texts, version="v3")
        ok = check(out)
        bad += not ok
        print(("ok   " if ok else "FAIL ") + desc + ("" if ok else f" | {texts} -> {out}"))
    for texts, check, desc in LINE_CASES:
        out = lines(*texts)
        ok = check(out)
        bad += not ok
        print(("ok   " if ok else "FAIL ") + desc + ("" if ok else f" | {texts} -> {out}"))
    for text, check, desc in CASES:
        out = run(text)
        ok = check(out)
        bad += not ok
        print(("ok   " if ok else "FAIL ") + desc + ("" if ok else f" | {text} -> {out}"))
    n = len(CASES) + len(LINE_CASES) + len(V3_CASES) + 1 + 8 + 1 + len(snaps) + 1 + 4 + len(V33_CASES) + 1
    print(f"{n - bad}/{n} passed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
