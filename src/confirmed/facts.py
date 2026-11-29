"""Facts of one race: card lines (from the pre-race card) and computed lines (from past results, leak-guarded).

Leakage guard: computed lines use only history rows with rcDate strictly before the race date (same-day earlier
races excluded too), so no figure includes this race or anything after it.
KRA records hold no foreign starts, so computed figures are stated only where they are complete:
- career, first start, distance record, jockey on this horse: when the history holds the whole career, i.e. a
  Korean-bred horse whose first possible start (1 January of the year it turned two) is inside the window, or a
  horse whose API26_2 career starts equal its history count (imports only with > 0 KRA starts; first start only for
  Korean-bred horses). API26_2 counts are used alone only when fetched before the race day (entry_trusted). Imports
  carry "in Korea" in career and distance lines.
- horse wins in the last year: window covers the year, and the horse is Korean-bred or has a KRA start before the
  year began (in Korea the whole year). Jockey / trainer wins in the last year say "in Korea".
Trainer lines appear once per trainer (lowest saddle number); "runners here" only from MIN_RUNNERS_HERE runners.
Jockey and trainer career wins are not built: API27_1 returns totals as of the query day (spec section 4).
"""

from datetime import date, timedelta

from confirmed.sheet import MIN_RUNNERS_HERE, NO_RIDES, make_fact

CARD_SOURCE = {"rating": "kra_html", "age_sex": "kra_html"}  # the others come from the English page


def _d(s):
    return date(int(s[:4]), int(s[4:6]), int(s[6:8]))


def _trainer(r):
    return r["trNo"] or r["trainer"]


def trainer_groups(card):
    """trainer id -> saddle numbers of their runners in this race (sorted)."""
    out = {}
    for r in sorted(card["runners"], key=lambda r: r["no"]):
        out.setdefault(_trainer(r), []).append(r["no"])
    return out


def ctx_of(card, r):
    return {"no": r["no"], "horse": r["horse"], "jockey": r["jockey"], "trainer": r["trainer"], "hrNo": r["hrNo"],
            "jkNo": r["jkNo"], "trNo": r["trNo"], "distance": card["distance_m"],
            "imported": r.get("origin") != "Korea"}


def card_facts(card):
    """Lines from the card: race lines, then per runner jockey, trainer, age/sex, weight, rating, origin, and per
    trainer with >= MIN_RUNNERS_HERE runners one runners-here line (calc)."""
    def src(field):
        return CARD_SOURCE.get(field, "kra_en_html")

    ctx = {"listed": card.get("grade", "").lower() == "listed"}
    out = [make_fact("race", None, "meeting", {"course": card["course"], "race_no": card["race_no"]}, ctx,
                     src("meeting"), "card"),
           make_fact("race", None, "runners", len(card["runners"]), ctx, src("runners"), "card"),
           make_fact("race", None, "distance", card["distance_m"], ctx, src("distance"), "card"),
           make_fact("race", None, "class", card["class"], ctx, src("class"), "card")]
    if card.get("race_name"):
        out.append(make_fact("race", None, "name", card["race_name"], ctx, src("name"), "card"))
    if card.get("weather"):
        out.append(make_fact("race", None, "weather", card["weather"], ctx, src("weather"), "post"))
    if card.get("going") and card.get("moisture_pct") is not None:
        out.append(make_fact("race", None, "track", {"going": card["going"], "moisture_pct": card["moisture_pct"]},
                             ctx, src("track"), "post"))
    groups = trainer_groups(card)
    for r in card["runners"]:
        n, c = r["no"], ctx_of(card, r)
        out.append(make_fact("horse", n, "jockey", r["jockey"], c, src("jockey"), "card"))
        out.append(make_fact("horse", n, "trainer", r["trainer"], c, src("trainer"), "card"))
        out.append(make_fact("horse", n, "age_sex", {"age": r["age"], "sex": r["sex"]}, c, src("age_sex"), "card"))
        out.append(make_fact("horse", n, "weight", r["weight"], c, src("weight"), "card"))
        if r.get("rating"):
            out.append(make_fact("horse", n, "rating", r["rating"], c, src("rating"), "card"))
        out.append(make_fact("horse", n, "origin", r["origin"], c, src("origin"), "card"))
        nos = groups[_trainer(r)]
        if nos[0] == n and len(nos) >= MIN_RUNNERS_HERE:
            out.append(make_fact("trainer", n, "runners_here", len(nos), c, src("runners_here"), "calc"))
    return out


def past_rows(history, race_date):
    """Leakage guard: history rows strictly before the race date."""
    return [h for h in history if h["rcDate"] < race_date]


def _win(h):
    return h.get("ord") == 1


def computed_facts(card, history, window_from, entry=None, entry_trusted=False):
    """Lines from past results (API214_1 rows: rcDate, rcNo, hrNo, jkNo, trNo, ord (int or None), rcDist) and the
    entry sheet (API26_2 per saddle number: {"career": {"starts", "wins"}} once its fields are confirmed).
    window_from: first date (YYYYMMDD) the history covers."""
    d = card["rcDate"]
    past = past_rows(history, d)
    year_from = (_d(d) - timedelta(days=365)).strftime("%Y%m%d")
    covers_year = window_from <= year_from
    last_year = [h for h in past if h["rcDate"] >= year_from]
    by_horse = {}
    for h in sorted(past, key=lambda h: (h["rcDate"], h["rcNo"])):
        by_horse.setdefault(h["hrNo"], []).append(h)
    groups = trainer_groups(card)
    out = []
    for r in sorted(card["runners"], key=lambda r: r["no"]):
        n, hist, c = r["no"], by_horse.get(r["hrNo"], []), ctx_of(card, r)
        korean = not c["imported"]
        api = ((entry or {}).get(n) or {}).get("career")
        first_possible = f"{int(d[:4]) - int(r['age']) + 2}0101"
        complete = (korean and window_from <= first_possible) or \
            (api is not None and api["starts"] == len(hist) and (korean or len(hist) > 0))
        career, src, status = None, "API214_1", "calc"
        if complete:
            career = {"starts": len(hist), "wins": sum(map(_win, hist))}
        elif api is not None and entry_trusted and api["starts"] >= len(hist):  # fewer than KRA history: wrong
            career, src, status = api, "API26_2", "api"
        if career is not None and career["starts"] == 0:
            if korean:
                out.append(make_fact("horse", n, "debut", "first start", c, src, status))
        elif career is not None:
            out.append(make_fact("horse", n, "career", career, c, src, status))
        if hist:
            last = hist[-1]
            if last.get("ord"):
                out.append(make_fact("horse", n, "last_finish", last["ord"], c, "API214_1", "calc"))
            out.append(make_fact("horse", n, "layoff", (_d(d) - _d(last["rcDate"])).days, c, "API214_1", "calc"))
        if covers_year and (korean or (hist and hist[0]["rcDate"] < year_from)):
            wins = sum(_win(h) for h in last_year if h["hrNo"] == r["hrNo"])
            out.append(make_fact("horse", n, "wins_1y", wins, c, "API214_1", "calc"))
        if covers_year and r.get("jkNo"):
            wins = sum(_win(h) for h in last_year if h.get("jkNo") == r["jkNo"])
            out.append(make_fact("jockey", n, "wins_1y", wins, c, "API214_1", "calc"))
        if covers_year and r.get("trNo") and groups[_trainer(r)][0] == n:
            wins = sum(_win(h) for h in last_year if h.get("trNo") == r["trNo"])
            out.append(make_fact("trainer", n, "wins_1y", wins, c, "API214_1", "calc"))
        if complete and hist:
            at = [h for h in hist if h.get("rcDist") == card["distance_m"]]
            out.append(make_fact("horse", n, "distance_record",
                                 {"starts": len(at), "wins": sum(map(_win, at))}, c, "API214_1", "calc"))
        if complete and r.get("jkNo"):
            rides = [h for h in hist if h.get("jkNo") == r["jkNo"]]
            v = {"starts": len(rides), "wins": sum(map(_win, rides))} if rides else NO_RIDES
            out.append(make_fact("jockey", n, "with_horse", v, c, "API214_1", "calc"))
    return out
