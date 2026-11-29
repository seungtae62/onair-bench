"""Confirmed-fact mention matcher (notes/metrics_spec.md Amendment v1.3; fact list notes/confirmed_info_spec.md sec. 3).

Rule-based and deterministic (no model). A line's words go through the frozen extractor's tokenizer and runner resolver
(src/claims/extract.py tokenize, src/claims/names.py Resolver: names, "number N", cap colours); jockey / trainer names
come from the sheets (exact match after names.norm, either name order). Each rule needs a field cue, a value and a
subject (runner, person or the race); anything unsure is no mention (precision first).

Sheet (data/interim/sheets/<race_key>.json):
  {"race_key", "facts": [{"id": "horse.3.jockey", "subject": {"type": "race|horse|jockey|trainer", "number": 3|null},
   "field": "jockey", "value": <str|int|float|{"starts": 12, "wins": 3}>, "text": "...", "status": "card|api|calc|post"}]}

Matcher.mentions(race_key, text, sheet) -> [{"key", "sheet_key", "fact_id", "subject", "number", "field", "said",
  "sheet", "verdict", "rule", "span"}]: verdict correct (equal value; numbers exact, names normalised), wrong (same
  subject and field, other value), unconfirmed (the sheet has no such fact). key = 'type.number.field' lookup form;
  sheet_key = the sheet's own fact key (fact identity for distinct counts), None when the sheet has no such fact.
  said holds closed-vocabulary values only (numbers, sheet person names normalised, rule words); span = [c0, c1)
  character offsets in the line text. Wrong / unconfirmed verdicts need a sure subject: a saddle number, cap colour or
  name score >= SURE_NAME, not a pronoun; for jockey / trainer fields the runner link must be explicit or adjacent.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src/claims"))

import extract as EX  # noqa: E402
import names as N  # noqa: E402

FIELDS = {
    "race": {"runners", "distance", "class", "name", "weather", "track", "meeting"},
    "horse": {"jockey", "trainer", "career", "wins_1y", "age_sex", "weight", "rating", "origin", "debut", "layoff",
              "last_finish", "distance_record"},
    "jockey": {"career_wins", "wins_1y", "with_horse"},
    "trainer": {"career_wins", "wins_1y", "runners_here"},
}
PAIR_FIELDS = {"career", "distance_record", "with_horse"}  # {starts, wins}; the other record fields compare wins only
RANGES = {"weight": (40, 70), "rating": (0, 150), "layoff": (1, 3650), "runners": (2, 16), "distance": (1000, 2400),
          "class": (1, 7), "runners_here": (1, 16), "age": (2, 12), "meeting": (1, 16)}

ORD_WORDS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
             "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth"]
ORD_K = {w: i + 1 for i, w in enumerate(ORD_WORDS)}
SUFFIX_ORD = {"st", "nd", "rd", "th"}
NUM_WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                         "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
UNITS = {"kg": "kg", "kgs": "kg", "m": "m", "%": "percent"}
NUM_RX = re.compile(r"^(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?([a-z%]*)$")
WORD_RX = re.compile(r"[^\s\-‐-―]+")
PRONOUN_START = {"he", "she", "hes", "shes", "it", "its", "his", "her"}

SEX = {"colt": "male", "stallion": "male", "filly": "female", "mare": "female", "female": "female",
       "gelding": "gelding", "gelded": "gelding"}  # spoken; 'horse', 'male', 'entire' give no sex value (age kept)
SEX_SHEET = {**SEX, "horse": "male", "entire": "male", "male": "male", "수": "male", "암": "female", "거": "gelding",
             "m": "male", "f": "female", "g": "gelding", "c": "male", "h": "male"}
RACE_KEY_RX = re.compile(r"^\d-\d{8}-\d{2}$")
COURSES = {"seoul": "seoul", "busan": "busan", "jeju": "jeju"}
COUNTRY = {"korean": "KOR", "korea": "KOR", "domestic": "KOR", "domestically": "KOR", "locally": "KOR",
           "american": "USA", "america": "USA", "us": "USA", "usa": "USA", "united states": "USA",
           "australian": "AUS", "australia": "AUS", "japanese": "JPN", "japan": "JPN", "irish": "IRE",
           "ireland": "IRE", "british": "GB", "britain": "GB", "english": "GB", "england": "GB",
           "new zealand": "NZ", "nz": "NZ", "french": "FR", "france": "FR", "canadian": "CAN", "canada": "CAN",
           "argentine": "ARG", "argentinian": "ARG", "argentina": "ARG", "south african": "SAF", "german": "GER",
           "germany": "GER", "uae": "UAE"}
COUNTRY_SHEET = {**COUNTRY, "kor": "KOR", "gb": "GB", "gbr": "GB", "uk": "GB", "nzl": "NZ", "fr": "FR", "fra": "FR",
                 "can": "CAN", "arg": "ARG", "aus": "AUS", "jpn": "JPN", "ire": "IRE", "saf": "SAF", "ger": "GER",
                 "한": "KOR", "한국": "KOR", "국산": "KOR", "미": "USA", "미국": "USA", "호": "AUS", "호주": "AUS",
                 "일": "JPN", "일본": "JPN", "아일랜드": "IRE", "영": "GB", "영국": "GB", "뉴": "NZ", "뉴질랜드": "NZ",
                 "캐": "CAN", "캐나다": "CAN", "프": "FR", "프랑스": "FR", "아르헨티나": "ARG", "남아공": "SAF",
                 "독일": "GER"}
WEATHER = {"sunny": "clear", "fine": "clear", "clear": "clear", "bright": "clear", "sunshine": "clear",
           "sun": "clear", "cloudy": "cloudy", "overcast": "cloudy", "grey": "cloudy", "gray": "cloudy",
           "dull": "cloudy", "hazy": "cloudy", "rainy": "rain", "rain": "rain", "raining": "rain", "wet": "rain",
           "drizzly": "rain", "drizzle": "rain", "drizzling": "rain", "pouring": "rain", "showers": "rain",
           "snowy": "snow", "snow": "snow", "snowing": "snow", "foggy": "fog", "fog": "fog", "misty": "fog",
           "mist": "fog", "windy": "wind", "wind": "wind"}
WEATHER_SHEET = {**WEATHER, "맑음": "clear", "흐림": "cloudy", "구름": "cloudy", "구름많음": "cloudy", "비": "rain",
                 "소나기": "rain", "강우": "rain", "눈": "snow", "안개": "fog", "강풍": "wind", "바람": "wind"}
# KRA dirt going: 건조 dry (moisture 1-5 %), 양호 good (6-9), 다습 moist (10-14), 포화 sloppy (15-19), 불량 muddy (20+)
GOING_TEXT = {"dry": {"dry"}, "fast": {"dry", "good"}, "firm": {"dry", "good"}, "good to firm": {"dry", "good"},
              "good": {"good"}, "good to soft": {"good", "moist"}, "moist": {"moist"}, "damp": {"moist"},
              "humid": {"moist"}, "wet fast": {"moist"}, "wet": {"moist", "sloppy"}, "sloppy": {"sloppy"},
              "saturated": {"sloppy"}, "soft": {"moist", "sloppy", "muddy"}, "yielding": {"moist", "sloppy", "muddy"},
              "muddy": {"muddy"}, "heavy": {"muddy"}}
GOING_SHEET = {"건조": "dry", "양호": "good", "다습": "moist", "포화": "sloppy", "불량": "muddy", "dry": "dry",
               "good": "good", "moist": "moist", "humid": "moist", "damp": "moist", "wet": "moist",
               "sloppy": "sloppy", "saturated": "sloppy", "muddy": "muddy", "heavy": "muddy"}  # KRA English: wet = 다습

INTERP_RX = re.compile(
    r"\b(?:in (?:good|great|fine|top|cracking|excellent|red hot|poor|bad) form|in form|out of form|form horse|"
    r"consistent|improving|improver|progressive|unexposed|well handicapped|well treated|class act|classy|talented|"
    r"honest|genuine|suits? (?:him|her|it|this|the)|(?:loves?|likes?|prefers?|relish(?:es)?) (?:this|the|a) "
    r"(?:track|trip|distance|going|surface|ground|lead)|should (?:win|go close|be|run|improve|appreciate|handle|enjoy|"
    r"relish|like|prove)|will (?:win|go close|be hard|improve|appreciate|handle|enjoy|relish|like|be competitive|"
    r"be there|prove)|going to win|expected to|likely to|could (?:win|go close|improve|surprise)|can win|"
    r"has (?:a|every|an outside|a big|a great|a good|some|no) chance|one to beat|hard to beat|the danger|a danger|"
    r"a threat|dangerous|fancied|tipped|each way|front ?runner|on ?pace type|backmarker|stayer|sprinter|"
    r"needs (?:the|a) (?:lead|run|trip)|wants (?:the|a|further|more|less))\b")


def norm_name(name):
    """Person name -> normalised forms (names.norm per word, joined) in both name orders."""
    toks = [N.norm(x) for x in re.split(r"[\s\-‐-―,.]+", str(name)) if N.norm(x)]
    if not toks:
        return frozenset()
    return frozenset({"".join(toks), "".join(toks[1:] + toks[:1]), "".join(toks[-1:] + toks[:-1])})


def interpretation(text):
    """Interpretation / prediction phrases of the descriptive lexicon (lower-cased text)."""
    return [m.group(0) for m in INTERP_RX.finditer(str(text or "").lower().replace("-", " "))]


# ---------------------------------------------------------------- sheets


class Sheet:
    """One race's confirmed facts: key 'type.number.field' (race: 'race.field') -> fact; persons in this race."""

    def __init__(self, race_key, facts):
        self.race_key = race_key
        self.facts = {}
        self.persons = {}  # normalised form -> [(role, horse number)]
        for f in facts:
            sub = f.get("subject") or {}
            typ, num, fld = sub.get("type"), sub.get("number"), f.get("field")
            if typ not in FIELDS or fld not in FIELDS[typ]:
                raise ValueError(f"{race_key}: unknown subject type / field {typ}.{fld} ({f.get('id')})")
            if (typ == "race") != (num is None) or (num is not None and (isinstance(num, bool) or
                                                                         not isinstance(num, int))):
                raise ValueError(f"{race_key}: subject number must be null for race facts, an int otherwise "
                                 f"({f.get('id')})")
            key = fact_key(typ, num, fld)
            if key in self.facts:
                raise ValueError(f"{race_key}: duplicate fact {key}")
            self.facts[key] = f
            if typ == "horse" and fld in ("jockey", "trainer") and isinstance(f.get("value"), str):
                for form in norm_name(f["value"]):
                    self.persons.setdefault(form, []).append((fld, num))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(d.get("facts"), list) or not d.get("race_key"):
            raise ValueError(f"{path}: a sheet needs race_key and a facts list")
        return cls(d["race_key"], d["facts"])

    def horses_of(self, form, role):
        return sorted({n for r, n in self.persons.get(form, []) if r == role})


def fact_key(typ, num, fld):
    return f"race.{fld}" if typ == "race" else f"{typ}.{num}.{fld}"


def sheet_races(sheet_dir):
    """Race keys of the sheet files in a dir (file names matching the race-key pattern only)."""
    return sorted(q.stem for q in Path(sheet_dir).glob("*.json") if RACE_KEY_RX.match(q.stem))


def load_sheets(sheet_dir, races):
    """race_key -> Sheet for the races that have data/interim/sheets/<race_key>.json (others missing)."""
    out = {}
    for rk in races:
        p = Path(sheet_dir) / f"{rk}.json"
        if p.is_file():
            s = Sheet.load(p)
            if s.race_key != rk:
                raise ValueError(f"{p}: race_key {s.race_key} != file name")
            out[rk] = s
    return out


# ---------------------------------------------------------------- value comparison


def _num(x):
    """A sheet number: int / float only (no parsing of strings)."""
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _record(x):
    """Sheet record value -> {'starts', 'wins'}: a dict with those keys, or an int (= wins)."""
    if isinstance(x, dict):
        return {k: _num(x[k]) for k in ("starts", "wins") if _num(x.get(k)) is not None}
    return {"wins": _num(x)} if _num(x) is not None else {}


def _age_sex(x):
    """Sheet {age, sex} dict -> {'age', 'sex' (male | female | gelding)}; other forms are not comparable."""
    if not isinstance(x, dict):
        return {"age": None, "sex": None}
    return {"age": _num(x.get("age")), "sex": SEX_SHEET.get(str(x.get("sex", "")).strip().lower())}


def _class(x):
    """Sheet class -> its number ('Class 6' or 6); None for other classes (e.g. 'Open')."""
    if _num(x) is not None:
        return _num(x)
    m = re.fullmatch(r"\s*class\s*(\d+)\s*", str(x), re.I)
    return float(m.group(1)) if m else None


def _going(x):
    """Sheet going -> KRA category: the going word, else the moisture percentage. x: str or {going, moisture_pct}."""
    s = str(x.get("going", "")).strip().lower() if isinstance(x, dict) else str(x).strip().lower()
    for w, c in GOING_SHEET.items():
        if w in s:
            return c
    v = _moisture(x)
    if v is not None:
        return "dry" if v <= 5 else "good" if v <= 9 else "moist" if v <= 14 else "sloppy" if v <= 19 else "muddy"
    return None


def _moisture(x):
    return _num(x.get("moisture_pct")) if isinstance(x, dict) else None


def compare(field, said, value):
    """True (equal), False (other value) or None (not comparable: the mention is dropped)."""
    if field in ("jockey", "trainer"):
        return bool(norm_name(value) & said) if isinstance(value, str) else None
    if field in ("career", "distance_record", "with_horse", "wins_1y", "career_wins"):
        rec = _record(value)
        keys = [k for k in said if k in rec]
        return all(said[k] == rec[k] for k in keys) if keys else None
    if field == "debut":
        return value == said if isinstance(value, bool) else None
    if field == "age_sex":
        sv = _age_sex(value)
        keys = [k for k in ("age", "sex") if said.get(k) is not None and sv.get(k) is not None]
        return all(said[k] == sv[k] for k in keys) if keys else None
    if field == "origin":
        s = str(value).strip().lower()
        code = COUNTRY_SHEET.get(s) or next((c for w, c in COUNTRY_SHEET.items() if len(w) > 2 and w in s), None)
        return None if code is None else code == said
    if field == "weather":
        s = str(value).strip().lower()
        cat = WEATHER_SHEET.get(s) or next((c for w, c in WEATHER_SHEET.items() if len(w) > 2 and w in s), None)
        if said == "cloudy" and cat in ("rain", "snow"):
            return None  # a rainy day is also cloudy: not comparable
        return None if cat is None else cat == said
    if field == "track":
        if "moisture" in said:
            v = _moisture(value)
            return None if v is None else v == said["moisture"]
        cat = _going(value)
        return None if cat is None else cat in said["going"]
    if field == "name":
        return said == norm_name(value) if isinstance(value, str) else None
    if field == "class":
        v = _class(value)
        return None if v is None else v == said
    if field == "meeting":
        if not isinstance(value, dict) or _num(value.get("race_no")) is None:
            return None
        ok = _num(value["race_no"]) == said["race_no"]
        return ok and (said.get("course") is None or str(value.get("course", "")).lower() == said["course"])
    v = _num(value)  # weight, rating, layoff, last_finish, runners, distance, runners_here
    return None if v is None else abs(v - float(said)) < 1e-6


# ---------------------------------------------------------------- rules (on the per-sentence code string)

H, P, NUM = r"H\d+", r"J\d+", r"N\d+"
ORD = r"(?P<o>" + "|".join(ORD_WORDS) + ")"
KG = r"(?:kg|kgs|kilo|kilos|kilogram|kilograms|kilogramme|kilogrammes)"
LAST = (r"(?:last (?:start|time out|time|run|race|outing)|(?:on|in|at) (?:her|his|its) (?:last|latest|previous) "
        r"(?:start|run|race|outing)|(?:her|his|its) (?:last|latest|previous) (?:start|run|race|outing)|"
        r"latest (?:start|run|outing)|previous (?:start|run|outing))")
REC_NOUN = r"(?:career |lifetime |previous |prior )?(?:starts?|runs?|races?|outings?|rides?|attempts?|tries)"
SEXW = r"(?P<x>colt|filly|gelding|mare|horse|stallion|entire|male|female|gelded)"
CTRY = r"(?P<c>" + "|".join(sorted(COUNTRY, key=len, reverse=True)) + ")"
WX = r"(?P<q>sunny|fine|clear|cloudy|overcast|grey|gray|rainy|wet|snowy|foggy|misty|drizzly|windy|bright|dull|hazy)"
GO = r"(?P<q>" + "|".join(sorted(GOING_TEXT, key=len, reverse=True)) + ")"
NOT_RACE = r"(?! (?:class|handicap|race|races|field|horses|runners|maiden|maidens|contest|division|only|series|event))"

# (rule, field, subject: horse | person | any | race | jockey | trainer | none, pattern). Order = priority: a later
# match that overlaps an accepted one is dropped. 'record' fields are decided by qualifiers and the subject.
RULES = [
    ("with_noprev", "with_horse", "jockey", rf" no previous rides? (?:on|aboard) (?:(?P<h>{H})|her|him|it|this horse)"),
    ("with_first", "with_horse", "jockey", r" (?:first (?:ride|time) (?:on|aboard|riding|with)|first time riding|"
                                           r"first ride|new partnership|teams up for the first time|"
                                           r"first time together|takes over the ride)"),
    ("with_ridden", "with_horse", "jockey", rf" (?:has ridden|rode|has partnered|partnered|has been aboard) "
                                            rf"(?:(?P<h>{H})|her|him|it|this horse) (?:in )?(?:all |each of )?"
                                            rf"(?:(?:her|his|its) )?(?P<s>{NUM}) (?:times|starts|runs|occasions|"
                                            rf"previous starts|rides)"),
    ("jockey_on", "jockey", "none", rf" (?P<p>{P}) (?:aboard|on|up on|riding|rides|partners|in the saddle on) (?P<h>{H})"),
    ("jockey_by", "jockey", "horse", rf" (?:ridden by|piloted by|steered by|partnered by|under|with jockey|jockey|rider|"
                                     rf"for jockey|in the saddle is) (?P<p>{P})"),
    ("jockey_with", "jockey", "horse", rf" with (?P<p>{P})"),  # weak: only when the person is a known jockey
    ("jockey_after", "jockey", "horse", rf" (?P<p>{P})(?: ,)? (?:aboard|up|in the saddle|riding|rides|on board|"
                                        rf"has the ride|takes the ride|the jockey|the rider)"),
    ("trainer_by", "trainer", "horse", rf" (?:trained by|trainer|for trainer|conditioned by|saddled by|"
                                       rf"from the stable of|handler) (?P<p>{P})"),
    ("trainer_after", "trainer", "horse", rf" (?P<p>{P})(?: ,)? (?:trains|trained|saddles|stable|yard|barn|"
                                          rf"the trainer)"),
    ("weight_cue", "weight", "horse", rf" (?:carrying|carries|carried|carry|lugging|lugs|humping|shoulders|"
                                      rf"shouldering|has|with|on|at) (?:a |the )?(?:top weight of |weight of |"
                                      rf"bottom weight of )?(?P<v>{NUM}) {KG}"),
    ("weight_verb", "weight", "horse", rf" (?:carrying|carries|carried|carry|lugging|lugs|humping|shoulders|"
                                       rf"shouldering) (?:a |the )?(?:top weight of |weight of )?(?P<v>{NUM})"),
    ("weight_noun", "weight", "horse", rf" (?:weight|weighted|impost|burden) (?:of |is |at )?(?P<v>{NUM})"),
    ("weight_unit", "weight", "horse", rf" (?P<v>{NUM}) {KG}"),
    ("rating_pre", "rating", "horse", rf" (?:rated (?:at )?|(?:official )?rating (?:of |is )?|mark of )(?P<v>{NUM})"),
    ("rating_post", "rating", "horse", rf" (?P<v>{NUM}) (?:rated|rating)"),
    ("layoff_ago", "layoff", "horse", rf" (?:previous|last) (?:start|run|race|outing) (?:was )?(?P<v>{NUM}) days? ago"),
    ("layoff_days_off", "layoff", "horse", rf" (?P<v>{NUM}) days? (?:off|away|between runs|break|absence|layoff|"
                                           rf"lay off|rest|on the sidelines|without a run|since (?:her|his|its) last)"),
    ("layoff_first_in", "layoff", "horse", rf" first (?:start|run|race|outing|time out|appearance) (?:back )?"
                                           rf"(?:in|for|after) (?P<v>{NUM}) days"),
    ("layoff_after", "layoff", "horse", rf" (?:after|following|returns from|returning from|coming back from|"
                                        rf"back from|returns after|back after) (?:a |an )?(?P<v>{NUM}) days?"),
    ("layoff_day_noun", "layoff", "horse", rf" (?P<v>{NUM}) day (?:break|layoff|lay off|absence|rest|spell)"),
    ("last_won", "last_finish", "horse", rf" (?:won|winner|winning) (?:(?:on|in|at) )?{LAST}"),
    ("last_winner", "last_finish", "horse", r" (?:last start|last time out|last time) winner"),
    ("last_ord_verb", "last_finish", "horse", rf" (?:finished|ran|was|came|placed|came home|ran home|ended up) "
                                              rf"{ORD} (?:(?:of|from) {NUM} )?{LAST}"),
    ("last_then_ord", "last_finish", "horse", rf" {LAST}(?: ,)? (?:she |he |it )?(?:was|finished|ran|came|placed) "
                                              rf"{ORD}"),
    ("last_ord", "last_finish", "horse", rf" {ORD} (?:(?:of|from) {NUM} )?{LAST}"),
    ("runners_here", "runners_here", "trainer", rf" (?:saddles|has|sends out|sends|runs|is represented by|fields) "
                                                rf"(?P<v>{NUM}) (?:runners?|horses?|starters?|in this race|"
                                                rf"in the race|here|today)"),
    ("runners_for", "runners_here", "none", rf" (?P<v>{NUM}) (?:runners|horses|starters) (?:for|from) "
                                            rf"(?:trainer |the )?(?P<p>{P})"),
    ("rec_w_from_s", "record", "any", rf" (?P<w>{NUM}) (?:wins?|victories|victory|winners?) (?:from|in|out of) "
                                      rf"(?P<s>{NUM})(?: {REC_NOUN})?"),
    ("rec_won_w_of_s", "record", "any", rf" (?:won|winning) (?P<w>{NUM}) (?:of|from|out of|in) "
                                        rf"(?:(?:her|his|its|their) )?(?P<s>{NUM})(?: {REC_NOUN})?"),
    ("rec_s_then_w", "record", "any", rf" (?P<s>{NUM}) (?:career |lifetime |previous |prior )?(?:starts?|runs?|"
                                      rf"outings?|rides?)(?: ,)? (?:for |with |and )?(?P<w>{NUM}) "
                                      rf"(?:wins?|victories|winners?)"),
    ("rec_w_from_s_short", "record", "any", rf" (?:record (?:of |is |reads )?|is |has (?:won )?)(?P<w>{NUM}) from "
                                            rf"(?P<s>{NUM})"),
    ("rec_winless", "record", "horse", rf" (?:winless|yet to win|without a win|has never won|still a maiden|"
                                       rf"is a maiden)(?: (?:in|from|after) (?P<s>{NUM}) {REC_NOUN})?"),
    ("rec_wins_only", "record", "any", rf" (?:has|had|with|boasts|owns|already has) (?:already )?(?P<w>{NUM}) "
                                       rf"(?:career |lifetime |previous |prior )?(?:wins|victories|winners)"),
    ("rec_wins_career", "record", "any", rf" (?P<w>{NUM}) (?:career|lifetime) (?:wins|victories|winners)"),
    ("rec_starts_only", "record", "any", rf" (?P<s>{NUM}) (?:career |lifetime |previous |prior )?"
                                         rf"(?:starts|runs|outings)"),
    ("rec_nth_start", "record_ord", "horse", rf" {ORD} (?:career |lifetime )?(?:start|outing)(?! (?:since|in|"
                                             rf"for|after|back|at|over|of|this|from))"),
    ("debut", "debut", "horse", r" (?:on debut|making (?:her|his|its) debut|makes (?:her|his|its) debut|debutant|"
                                r"debuting|debuts|first time starter|first time out|first ever start|"
                                r"having (?:her|his|its) first (?:start|run|race)|unraced)(?! (?:since|in|for|after|"
                                r"back|at|over|of|this|from))"),
    ("age_sex", "age_sex", "horse", rf" (?P<a>{NUM}) years? old(?: {SEXW})?(?! (?:race|races|maiden|maidens|handicap|"
                                    rf"contest|event|events|stakes|plate|division|only|company|field|series|"
                                    rf"championship|cup|category|class|and up|plus))"),
    ("sex_is", "age_sex", "horse", r" (?:is a|was a|, a) (?P<x>colt|filly|gelding|mare|stallion)"),
    ("origin_bred", "origin", "horse", rf" {CTRY} (?:bred|breds|raised|import|imported){NOT_RACE}"),
    ("origin_in", "origin", "horse", rf" (?:bred in|imported from|foaled in|hails from) (?:the )?{CTRY}"),
    ("origin_an", "origin", "horse", rf" (?:an|a) {CTRY} (?:import|colt|filly|gelding|mare)"),
    ("runners_n", "runners", "race", rf" (?P<v>{NUM}) (?:runners |starters |horses )?(?:go to post|going to post|"
                                     rf"went to post|face the starter|faced the starter|take their chance)"),
    ("runners_weak", "runners", "race", rf" (?P<v>{NUM}) (?:runners |starters |horses )?(?:in the field|"
                                        rf"in this field|line up|lined up|take part)"),  # correct-only
    ("runners_field_noun", "runners", "race", rf" (?P<v>{NUM}) (?:runner|horse) field"),
    ("runners_field", "runners", "race", rf" (?:field of|field size of|field size is) (?P<v>{NUM})"),
    ("distance_over", "distance", "race", rf" over (?:a distance of )?(?P<v>{NUM}) (?:metres|meters|metre|meter|m)"
                                          rf"(?! (?:to go|from home|out|left|remaining|from the|behind|clear|ahead|"
                                          rf"in front|back|down|into|mark|pole|post|in|of|gone|done|to run|away))"),
    ("distance_race", "distance", "race", rf" (?P<v>{NUM}) (?:metre|meter|m|metres|meters) (?:race|trip|journey|"
                                          rf"contest|event|sprint|handicap|test)"),
    ("class_n", "class", "race", rf" class (?P<v>{NUM})"),  # dropped in a sentence with a form cue (FORM_CUES)
    ("meeting", "meeting", "race", rf" race (?:number )?(?P<v>{NUM})(?: at (?P<c>seoul|busan|jeju))?(?! (?:m|metres|"
                                   rf"meters|lengths?|wide|furlongs?|N\d+))"),
    ("weather_noun", "weather", "race", rf" {WX} (?:day|afternoon|evening|morning|skies|sky|weather)"),
    ("weather_is", "weather", "race", rf" (?:weather|skies|sky) (?:is |are |was |here is |today is |remains |looks )?"
                                      rf"(?:very |quite |a bit |rather )?{WX}"),
    ("weather_in", "weather", "race", r" (?:in the|under the|through the|despite the) (?P<q>rain|drizzle|snow|fog|"
                                      r"mist|wind|sunshine|sun)"),
    ("weather_its", "weather", "race", r" (?:it is|its|it has been) (?P<q>raining|snowing|pouring|drizzling)"),
    ("track_moist", "track", "race", rf" (?P<v>{NUM}) percent (?:moisture|moisture content)"),
    ("track_moist2", "track", "race", rf" moisture (?:content )?(?:of |is |at |reading of )?(?P<v>{NUM}) percent"),
    ("track_is", "track", "race", rf" (?:the going|track|surface|dirt) (?:is |was |is rated |rated |officially |"
                                  rf"described as |listed as |today is |remains |looks )+(?:very |quite |a bit |"
                                  rf"rather )?{GO}"),
    ("track_adj", "track", "race", rf" (?:a|on a|on the|over a|over the|the) {GO} (?:track|surface|going|dirt|strip)"
                                   r"(?! (?:position|record|bias|work))"),
]
COMPILED = [(r, f, s, re.compile(p + r"(?= )")) for r, f, s, p in RULES]
WEAK = {"jockey_with"}
CORRECT_ONLY = {"meeting"}  # like the race name: a match is a correct mention, anything else is no mention
CORRECT_ONLY_RULES = {"runners_weak"}  # 'N in the field / line up' may count a group of runners, not the field
PAST_VERBS = {"won", "was", "ran", "did", "finished", "placed", "came", "were", "had"}  # 'won on debut': a past debut
SURE_NAME = 0.9  # names.py full-name score below which a runner reference supports only a correct verdict
Q_AMBIG = re.compile(r" (?:today|tonight|on the card|this meeting|on the day|so far today|at (?:seoul|busan|jeju|"
                     r"yeongcheon|gwacheon|this course|this track|the course|the track))(?= )")  # not a career figure
CLAUSE_BREAK = {",", "but", "while", "whereas", "although", "though"}  # record qualifiers stay inside the clause
WITH_WORDS = {"on", "with", "aboard", "ridden", "riding"}  # 'on H' is a qualifier; another runner starts a new clause
LINK_GAP = {",", "is", "was", "being", "now", "who", "s"}  # 'H , ridden by P' / 'H is trained by P': adjacent link
FORM_CUES = {"last", "won", "from", "drops", "dropping", "dropped"}  # a class / race number about another race
Q_1Y = re.compile(r" (?:this year|this season|this term|so far this year|(?:in|over) the (?:last|past) year|"
                  r"(?:last|past) (?P<mo>N\d+) months)(?= )")  # N months only when N = 12
Q_DIST = re.compile(rf" (?:at|over) (?:this|the) (?:distance|trip|range)| (?:at|over) course and distance| "
                    rf"(?:at|over) {NUM} (?:m|metres|meters)(?= )")
Q_WITH = re.compile(rf" (?:on|with|aboard|ridden|riding) (?:this horse|her|him|{H})(?= )| together(?= )| "
                    rf"partnership(?= )")
EXCL_BEFORE = {"runners": {"front", "leading", "first", "top", "last", "lead", "back", "rear", "other", "remaining",
                           "chasing", "following", "trailing", "those", "these", "next", "final"},
               "distance": {"final", "last", "first", "opening", "remaining", "another", "with", "inside", "about",
                            "around", "past", "at", "by", "run", "covered", "gone", "done", "travelled", "traveled",
                            "after", "until", "through", "for", "next"}}


class Unit:
    __slots__ = ("code", "i0", "i1", "val", "sure")

    def __init__(self, code, i0, i1, val=None, sure=True):
        self.code, self.i0, self.i1, self.val, self.sure = code, i0, i1, val, sure


class Matcher:
    """fields: race_key -> {saddle no.: English name} (names.load_fields); common: generic tokens (extract.build_common).
    known: normalised person form -> roles over every loaded sheet (a named person who is not this runner's jockey /
    trainer makes a cue-based mention wrong; unknown names are no mention)."""

    def __init__(self, fields, common, sheets=()):
        self.fields, self.common, self.known = fields, common, {}
        for s in sheets:
            for form, roles in s.persons.items():
                self.known.setdefault(form, set()).update(r for r, _ in roles)

    # ---- tokens
    def _tokens(self, text):
        words, offs = [], []
        for m in WORD_RX.finditer(str(text or "")):
            raw = m.group()
            if text[m.end():].lstrip()[:1] in ("–", "—"):
                raw += ","  # a dash acts as a comma (as extract.lines_to_words)
            words.append({"w": raw, "t": float(len(words))})
            offs.append((m.start(), m.end()))
        return EX.tokenize(words), offs

    def _persons(self, toks, sheet):
        """Person spans: exact normalised match of 1-4 consecutive tokens (one sentence) to a known person."""
        out, taken = [], set()
        forms = set(self.known) | set(sheet.persons if sheet else ())
        for i in range(len(toks)):
            for L in range(4, 0, -1):
                j = i + L - 1
                if j >= len(toks) or any(toks[x]["end"] for x in range(i, j)) or any(x in taken for x in range(i, j + 1)):
                    continue
                comp = "".join(toks[x]["n"] for x in range(i, j + 1))
                if len(comp) >= 5 and comp in forms:
                    out.append((i, j, comp))
                    taken.update(range(i, j + 1))
                    break
        return out

    def _units(self, toks, idx, hmap, pmap):
        units, i, end = [], idx[0], idx[-1]
        while i <= end:
            if i in hmap:
                m = hmap[i]  # sure: saddle number, cap colour or a name match >= SURE_NAME
                units.append(Unit(f"H{m.horse}", m.i0, m.i1, m.horse, m.resolver != "name" or m.score >= SURE_NAME))
                i = m.i1 + 1
            elif i in pmap:
                i0, i1, form = pmap[i]
                units.append(Unit(f"J{len(units)}", i0, i1, form))
                i = i1 + 1
            else:
                units += self._word_units(toks, i)
                i += 1
            if toks[i - 1]["comma"]:
                units.append(Unit(",", i - 1, i - 1))
        return self._join_tens(units)

    @staticmethod
    def _word_units(toks, i):
        raw = toks[i]["raw"].lower().strip(".,;:!?\"'()")
        n = toks[i]["n"]
        m = NUM_RX.match(raw)
        if m:
            v = float(m.group(1).replace(",", "") + ("." + m.group(2) if m.group(2) else ""))
            suf = m.group(3)
            if suf in SUFFIX_ORD and not m.group(2) and 1 <= v <= len(ORD_WORDS):
                return [Unit(ORD_WORDS[int(v) - 1], i, i)]
            if suf and suf not in UNITS:
                return [Unit(n, i, i)] if n else []
            out = [Unit("N", i, i, v)]
            return out + ([Unit(UNITS[suf], i, i)] if suf else [])
        if raw == "%":
            return [Unit("percent", i, i)]
        if n in NUM_WORDS:
            return [Unit("N", i, i, float(NUM_WORDS[n]))]
        if n in TENS:
            return [Unit("N", i, i, float(TENS[n]))]
        return [Unit(n, i, i)] if n else []

    @staticmethod
    def _join_tens(units):
        out = []
        for u in units:
            if u.code == "N" and out and out[-1].code == "N" and out[-1].val in TENS.values() and u.val is not None \
                    and 1 <= u.val <= 9 and out[-1].i1 + 1 == u.i0:
                out[-1] = Unit("N", out[-1].i0, u.i1, out[-1].val + u.val)
                continue
            out.append(u)
        for k, u in enumerate(out):
            if u.code == "N":
                u.code = f"N{k}"
        return out

    # ---- matching
    def match(self, race_key, text, sheet):
        toks, offs = self._tokens(text)
        if not toks:
            return []
        field = self.fields.get(race_key, {})
        pers = self._persons(toks, sheet)
        ptok = {x for i0, i1, _ in pers for x in range(i0, i1 + 1)}
        hms = [m for m in N.Resolver(field, self.common).find(toks, self.common) if not any(
            x in ptok for x in range(m.i0, m.i1 + 1))] if field else []
        hmap, pmap = {m.i0: m for m in hms}, {p[0]: p for p in pers}
        out, prev_horses = [], []
        for idx in EX.sentences(toks):
            units = self._units(toks, idx, hmap, pmap)
            out += self._sentence(units, toks, offs, sheet, prev_horses)
            prev_horses = sorted({(u.val, u.sure) for u in units if u.code.startswith("H")})
        return out

    def _sentence(self, units, toks, offs, sheet, prev_horses):
        s, starts = "", []
        for u in units:
            starts.append(len(s) + 1)
            s += " " + u.code
        s += " "

        def ui(c):  # char offset -> unit index
            return max(k for k, st in enumerate(starts) if st <= c + 1)

        codeval = {u.code: u.val for u in units if u.code.startswith("N")}
        taken, consumed, out = set(), set(), []
        for rule, fld, subj, rx in COMPILED:
            for m in rx.finditer(s):
                u0, u1 = ui(m.start()), ui(m.end() - 1)
                if any(k in taken for k in range(u0, u1 + 1)):
                    continue
                men = self._mention(rule, fld, subj, m, units, ui, u0, u1, codeval, sheet, prev_horses, consumed)
                if men is None or (not men.pop("_sure", True) and men["verdict"] != "correct"):
                    continue  # a wrong / unconfirmed verdict needs a sure runner reference
                if (fld in CORRECT_ONLY or rule in CORRECT_ONLY_RULES) and men["verdict"] != "correct":
                    continue  # 'race N' may name another race (next, earlier, yesterday): correct only
                taken.update(range(u0, u1 + 1))
                men["span"] = [offs[int(toks[units[u0].i0]["t"])][0], offs[int(toks[units[u1].i1]["t"])][1]]
                out.append(men)
        out += self._pairs(units, toks, offs, sheet, taken, consumed)
        return out

    def _subject(self, units, u0, u1, kinds, consumed, prev_horses):
        """Nearest preceding subject unit in the sentence (within 10 units), else the nearest following (within 4),
        else a sentence-initial pronoun -> the one runner of the previous sentence. kinds: 'H' and / or 'J'."""
        ok = lambda k: units[k].code[:1] in kinds and k not in consumed
        for k in range(u0 - 1, max(-1, u0 - 11), -1):
            if ok(k):
                return k
        for k in range(u1 + 1, min(len(units), u1 + 5)):
            if ok(k):
                return k
        if "H" in kinds and units and units[0].code in PRONOUN_START and len({h for h, _ in prev_horses}) == 1:
            return ("prev", prev_horses[0][0], False)  # a pronoun: supports a correct verdict only
        return None

    @staticmethod
    def _linked(units, sk, u0, u1):
        """The runner unit sk sits right before the match (or right after it), separated by LINK_GAP units only."""
        gap = units[sk + 1:u0] if sk < u0 else units[u1 + 1:sk]
        return len(gap) <= 2 and all(u.code in LINK_GAP for u in gap)

    def _person_role(self, form, sheet):
        """(role, [horse numbers]) of a person in this race, or (None, [])."""
        roles = {r for r, _ in sheet.persons.get(form, [])} if sheet else set()
        if len(roles) != 1:
            return None, []
        role = roles.pop()
        return role, sheet.horses_of(form, role)

    def _mention(self, rule, fld, subj, m, units, ui, u0, u1, codeval, sheet, prev_horses, consumed):
        g = m.groupdict()
        val = lambda name: units[ui(m.start(name))].val if g.get(name) else None
        # ---- person-valued fields
        if fld in ("jockey", "trainer") and rule != "runners_for":
            k = ui(m.start("p"))
            form = units[k].val
            if rule in WEAK and fld not in self.known.get(form, set()):
                return None
            own = [u for u in units if u.code.startswith("H") and sheet and u.val in sheet.horses_of(form, fld)]
            if g.get("h"):
                hu = units[ui(m.start("h"))]
                horse, sure = hu.val, hu.sure
            elif own:  # the person's own runner is named in the sentence: link to it (a correct verdict)
                horse, sure = own[0].val, own[0].sure
            else:
                sk = self._subject(units, u0, u1, "H", consumed, prev_horses)
                if sk is None:
                    return None
                horse, sure = (sk[1], sk[2]) if isinstance(sk, tuple) else (units[sk].val, units[sk].sure)
                # a runner found by distance (not explicit, not adjacent) supports a correct verdict only
                sure = sure and not isinstance(sk, tuple) and self._linked(units, sk, u0, u1)
            consumed.add(k)
            said = norm_name(form) or frozenset({form})
            men = self._verdict(sheet, "horse", horse, fld, said, form, rule)
            return men and {**men, "_sure": sure}
        # ---- numeric value with range
        if fld in RANGES and fld not in ("class",) and g.get("v"):
            v = val("v")
            lo, hi = RANGES[fld]
            if v is None or not lo <= v <= hi:
                return None
            if fld == "distance" and v % 100:
                return None
            excl = EXCL_BEFORE.get(fld)
            if excl:
                kv = ui(m.start("v"))
                if any(units[x].code in excl for x in range(max(0, kv - 2), kv)):
                    return None
        if fld == "class":
            v = val("v")
            if v is None or not RANGES["class"][0] <= v <= RANGES["class"][1]:
                return None
        if fld == "debut" and any(units[x].code in PAST_VERBS for x in range(max(0, u0 - 4), u0)):
            return None  # 'won on debut', 'was second on debut': a past debut, not today's
        if fld in ("class", "meeting") and any(u.code in FORM_CUES for u in units):
            return None  # 'won a class 5 last time', 'drops from class 4': another race
        if fld == "rating":
            kv = ui(m.start("v"))
            nxt = [units[x].code for x in range(kv + 1, min(len(units), kv + 3))]
            prv = units[kv - 1].code if kv else ""
            if (nxt and (nxt[0].startswith("N") or nxt[0] == "to" and len(nxt) > 1 and nxt[1].startswith("N"))) or \
                    prv.startswith("N") or prv == "to":
                return None  # a rating band ('rated 60 to 80', '0-65 rating', '60 / 80')
        # ---- subject
        if subj == "race":
            return self._race(rule, fld, g, val, sheet)
        if rule == "runners_for":
            form = units[ui(m.start("p"))].val
            role, hs = self._person_role(form, sheet)
            return self._runners_here(sheet, hs, val("v"), rule) if role == "trainer" else None
        if fld == "with_horse" and g.get("h"):
            sk = self._subject(units, u0, u1, "J", consumed, prev_horses)
        elif rule == "last_winner":  # 'last start winner X' names X; 'X , last start winner' only when adjacent
            nxt = [k for k in range(u1 + 1, min(len(units), u1 + 3)) if units[k].code.startswith("H")]
            prv = [k for k in range(u0 - 1, -1, -1) if units[k].code.startswith("H")][:1]
            sk = nxt[0] if nxt else prv[0] if prv and self._linked(units, prv[0], u0, u1) else None
        else:
            kinds = {"horse": "H", "jockey": "J", "trainer": "J", "any": "HJ"}[subj]
            sk = self._subject(units, u0, u1, kinds, consumed, prev_horses)
        if sk is None:
            return None
        sure = sk[2] if isinstance(sk, tuple) else units[sk].sure
        if isinstance(sk, tuple):
            styp, ref = "horse", sk[1]
        elif units[sk].code.startswith("H"):
            styp, ref = "horse", units[sk].val
        else:
            role, hs = self._person_role(units[sk].val, sheet)
            if role is None:
                return None
            styp, ref = ("jockey" if role == "jockey" else "trainer"), hs
        if subj in ("jockey", "trainer") and styp != subj:
            return None
        men = self._values(rule, fld, g, val, units, u0, u1, codeval, styp, ref, sheet)
        return men and {**men, "_sure": sure}

    def _values(self, rule, fld, g, val, units, u0, u1, codeval, styp, ref, sheet):
        # ---- values
        if fld in ("record", "record_ord", "with_horse"):
            return self._record_mention(rule, fld, g, val, units, u0, u1, codeval, styp, ref, sheet)
        if fld == "debut":
            return self._debut(styp, ref, sheet, rule)
        if fld == "age_sex":
            said = {"age": val("a"), "sex": SEX.get(g.get("x")) if g.get("x") else None}
            if said["age"] is not None and not RANGES["age"][0] <= said["age"] <= RANGES["age"][1]:
                return None
            return self._verdict(sheet, styp, ref, fld, said, said, rule) if styp == "horse" else None
        if fld == "origin":
            return self._verdict(sheet, styp, ref, fld, COUNTRY[g["c"]], g["c"], rule) if styp == "horse" else None
        if fld == "last_finish":
            said = 1.0 if rule in ("last_won", "last_winner") else float(ORD_K[g["o"]])
            return self._verdict(sheet, styp, ref, fld, said, said, rule) if styp == "horse" else None
        if fld == "runners_here":
            return self._runners_here(sheet, ref, val("v"), rule) if styp == "trainer" else None
        if styp != "horse":
            return None
        return self._verdict(sheet, styp, ref, fld, val("v"), val("v"), rule)

    def _race(self, rule, fld, g, val, sheet):
        if fld == "weather":
            q = g["q"]
            return self._verdict(sheet, "race", None, fld, WEATHER[q], q, rule)
        if fld == "track":
            if g.get("v"):
                v = val("v")
                return None if v is None or not 0 <= v <= 40 else \
                    self._verdict(sheet, "race", None, fld, {"moisture": v}, f"{v:g}%", rule)
            return self._verdict(sheet, "race", None, fld, {"going": GOING_TEXT[g["q"]]}, g["q"], rule)
        if fld == "meeting":
            said = {"race_no": val("v"), "course": COURSES.get(g.get("c"))}
            return self._verdict(sheet, "race", None, fld, said, said, rule)
        return self._verdict(sheet, "race", None, fld, val("v"), val("v"), rule)

    def _runners_here(self, sheet, hs, said, rule):
        """Trainer's runners in this race: the sheet fact when present, else the count of the trainer's runners in the
        sheet's horse facts (sheets keep runners_here only for >= 2), so a wrong count is wrong, not unconfirmed."""
        if not hs:
            return None
        men = self._verdict(sheet, "trainer", hs, "runners_here", said, said, rule)
        if men and men["verdict"] == "unconfirmed":
            n = float(len(hs))
            men.update(sheet=len(hs), fact_id="derived: count of the trainer's runners",
                       verdict="correct" if abs(n - said) < 1e-6 else "wrong")
        return men

    def _record_mention(self, rule, fld, g, val, units, u0, u1, codeval, styp, ref, sheet):
        if rule in ("with_first", "with_noprev"):
            said = {"starts": 0.0}
        elif rule == "rec_winless":
            said = {"wins": 0.0, **({"starts": val("s")} if g.get("s") else {})}
        elif fld == "record_ord":
            k = ORD_K[g["o"]]
            if k == 1:
                return self._debut(styp, ref, sheet, rule) if styp == "horse" else None
            said = {"starts": float(k - 1)}
        else:
            said = {**({"starts": val("s")} if g.get("s") else {}), **({"wins": val("w")} if g.get("w") else {})}
        if fld == "with_horse":
            if g.get("h") and int(g["h"][1:]) not in ref:
                return None  # a pairing with a runner this jockey does not ride here
            target = fld
        else:
            q = self._qualifier(units, u0, u1, codeval, styp, ref)
            if q == "ambiguous":
                return None
            target = {("horse", None): "career", ("horse", "1y"): "wins_1y", ("horse", "dist"): "distance_record",
                      ("jockey", None): "career_wins", ("jockey", "1y"): "wins_1y", ("jockey", "with"): "with_horse",
                      ("trainer", None): "career_wins", ("trainer", "1y"): "wins_1y"}.get((styp, q))
            if target is None:
                return None
        if target == "with_horse" and styp != "jockey":
            return None
        if target not in PAIR_FIELDS:
            said = {k: v for k, v in said.items() if k == "wins"}
        if not said or any(v is None for v in said.values()):
            return None
        return self._verdict(sheet, styp, ref, target, said, said, rule)

    @staticmethod
    def _qualifier(units, u0, u1, codeval, styp, ref):
        """Record qualifier inside the match's clause (bounded by CLAUSE_BREAK units): '1y', 'dist', 'with', None, or
        'ambiguous' (several; a today / card / meeting / course figure; a pairing with a runner the jockey does not
        ride here)."""
        a = max([k for k in range(u0) if units[k].code in CLAUSE_BREAK], default=-1)
        b = min([k for k in range(u1 + 1, len(units)) if units[k].code in CLAUSE_BREAK or units[k].code.startswith("J")
                 or units[k].code.startswith("H") and units[k - 1].code not in WITH_WORDS], default=len(units))
        pre = " " + " ".join(u.code for u in units[a + 1:u0]) + " "
        post = " " + " ".join(u.code for u in units[u1 + 1:b]) + " "
        qs = set()
        for w in (pre, post):
            if Q_AMBIG.search(w):
                return "ambiguous"
            for m in Q_1Y.finditer(w):
                if not m.group("mo") or codeval.get(m.group("mo")) == 12:
                    qs.add("1y")
            if Q_DIST.search(w):
                qs.add("dist")
            for m in Q_WITH.finditer(w):
                hs = [int(x[1:]) for x in re.findall(r"H\d+", m.group(0))]
                if hs and (styp != "jockey" or any(h not in ref for h in hs)):
                    return "ambiguous"
                qs.add("with")
        return qs.pop() if len(qs) == 1 else None if not qs else "ambiguous"

    def _debut(self, styp, ref, sheet, rule):
        if styp != "horse":
            return None
        men = self._verdict(sheet, "horse", ref, "debut", True, True, rule)
        ck = fact_key("horse", ref, "career")
        if men and men["verdict"] == "unconfirmed" and sheet and ck in sheet.facts:
            rec = _record(sheet.facts[ck].get("value"))
            if "starts" in rec:  # no debut fact: a first start is career starts 0
                men.update(key=ck, field="career", fact_id=sheet.facts[ck].get("id", ck),
                           sheet_key=sheet.facts[ck].get("key", ck),
                           sheet=sheet.facts[ck].get("value"), said={"starts": 0},
                           verdict="correct" if rec["starts"] == 0 else "wrong")
        return men

    def _pairs(self, units, toks, offs, sheet, taken, consumed):
        """'H , J' / 'H and J' / 'J , H' / 'H with J' (adjacent, no cue): correct only when J is exactly that runner's
        jockey or trainer in the sheet; any other pairing is no mention."""
        out = []
        for k, u in enumerate(units):
            if not u.code.startswith("J") or k in consumed or k in taken or not sheet:
                continue
            for d in (-2, -1, 1, 2):
                h = k + d
                if not 0 <= h < len(units) or not units[h].code.startswith("H"):
                    continue
                gap = [units[x].code for x in range(min(h, k) + 1, max(h, k))]
                if gap not in ([], [","], ["and"], ["with"]) or (gap == ["with"] and d > 0):
                    continue
                for role in ("jockey", "trainer"):
                    if units[h].val in sheet.horses_of(u.val, role):
                        key = fact_key("horse", units[h].val, role)
                        f = sheet.facts[key]
                        a, b = min(h, k), max(h, k)
                        out.append({"key": key, "sheet_key": f.get("key", key), "fact_id": f.get("id", key),
                                    "subject": "horse",
                                    "number": units[h].val, "field": role, "said": u.val, "sheet": f.get("value"),
                                    "verdict": "correct", "rule": f"{role}_pair",
                                    "span": [offs[int(toks[units[a].i0]["t"])][0],
                                             offs[int(toks[units[b].i1]["t"])][1]]})
                        consumed.add(k)
                        break
                if k in consumed:
                    break
        return out

    def _verdict(self, sheet, styp, ref, fld, said, shown, rule):
        """Look up the fact (trainer: the lowest saddle number of the trainer's runners that has it) and compare."""
        nums = ref if isinstance(ref, list) else [ref]
        if styp != "race" and not nums:
            return None
        keys = [fact_key(styp, n, fld) for n in nums] if styp != "race" else [fact_key("race", None, fld)]
        key = next((k for k in keys if sheet and k in sheet.facts), keys[0])
        f = sheet.facts.get(key) if sheet else None
        men = {"key": key, "sheet_key": f.get("key", key) if f else None, "fact_id": f.get("id", key) if f else key,
               "subject": styp,
               "number": None if styp == "race" else int(key.split(".")[1]), "field": fld,
               "said": jsonable(shown), "sheet": None if f is None else f.get("value"), "rule": rule}
        if f is None:
            men["verdict"] = "unconfirmed"
            return men
        c = compare(fld, said, f.get("value"))
        if c is None:
            return None
        men["verdict"] = "correct" if c else "wrong"
        return men

    def match_race_name(self, text, sheet):
        """Race name (stakes): its normalised words in sequence in the line -> a correct mention (never wrong)."""
        f = sheet.facts.get("race.name") if sheet else None
        if not f or not isinstance(f.get("value"), str):
            return []
        want = [N.norm(x) for x in re.split(r"[\s\-]+", f["value"]) if N.norm(x)]
        if len(want) < 2:
            return []
        toks, offs = self._tokens(text)
        ns = [t["n"] for t in toks]
        for i in range(len(ns) - len(want) + 1):
            if ns[i:i + len(want)] == want:
                return [{"key": "race.name", "sheet_key": f.get("key", "race.name"),
                         "fact_id": f.get("id", "race.name"), "subject": "race", "number": None,
                         "field": "name", "said": f["value"], "sheet": f["value"], "verdict": "correct",
                         "rule": "race_name", "span": [offs[int(toks[i]["t"])][0],
                                                       offs[int(toks[i + len(want) - 1]["t"])][1]]}]
        return []

    def mentions(self, race_key, text, sheet):
        return self.match(race_key, text, sheet) + self.match_race_name(text, sheet)


def jsonable(x):
    if isinstance(x, float) and x.is_integer():
        return int(x)
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    return x
