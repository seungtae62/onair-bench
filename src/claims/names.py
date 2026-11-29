"""Horse mention resolver: race-card names (fuzzy, field-restricted), "number N" and cap colours."""
import csv
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Words that never start or end a name window (names containing them keep them inside).
FUNCTION = set("""the a an and of in on to is was with by for at from then it its it's he she they they're
that this who as but so up out now back over into uh um are be will has have been came come goes gone
there here what were we we're you just still also not no his her their one two three four five six seven
eight nine ten""".split())
# Race-call vocabulary that a single-token partial match may never resolve to (on top of the DF list).
CALL_WORDS = set("""lead leads leader leading first second third fourth fifth last rail inside outside inner outer
front home straight line winner wins win race horse horses field length lengths half neck head nose furlong
furlongs turn bend favourite favorite pace gate start good well wide clear run running back time
power king star queen champ""".split())

CAP_WORDS = {  # cap colour (KRA saddle cloth / cap convention, data/processed/cap_colors.csv) -> saddle no.
    "white": 1, "yellow": 2, "red": 3, "black": 4, "blue": 5, "green": 6, "brown": 7, "pink": 8,
    "purple": 9, "light blue": 10, "pale blue": 10, "sky blue": 10,
}
NUM_WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven "
                                        "twelve thirteen fourteen".split())}
NUM_DIGITS = {str(v): w for w, v in NUM_WORDS.items()}
CONTEXT_SKIP = {"trainer", "owner", "owners", "jockey", "aboard", "rider"}  # people names follow


def norm(word):
    return re.sub(r"[^a-z0-9]", "", word.lower())


def phon(s):
    """Rough phonetic key for romanised Korean names heard by English ASR."""
    s = re.sub(r"[^a-z]", "", s.lower())
    for a, b in (("ph", "p"), ("ck", "k"), ("th", "t"), ("eo", "o"), ("ae", "e"), ("eu", "u"), ("oo", "u"),
                 ("ee", "i"), ("ou", "u"), ("ch", "j"), ("sh", "s"), ("y", "i"), ("c", "k"), ("q", "k"),
                 ("g", "k"), ("b", "p"), ("f", "p"), ("v", "p"), ("d", "t"), ("z", "j"), ("r", "l"), ("w", "")):
        s = s.replace(a, b)
    s = re.sub(r"(.)\1+", r"\1", s)
    return s


def sim(a, b):
    raw = SequenceMatcher(None, a, b).ratio()
    pa, pb = phon(a), phon(b)
    ph = SequenceMatcher(None, pa, pb).ratio() if pa and pb else 0.0
    return max(raw, ph)


def load_fields(path=ROOT / "data/processed/records/runners.csv"):
    """race_key -> {saddle_no: official English name}. Only race-card columns are read."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["race_key"], {})[int(r["chulNo"])] = r["hrNameEn"]
    return out


def load_video_ids(path=ROOT / "data/processed/video_index.csv"):
    with open(path, encoding="utf-8") as f:
        return {r["race_key"]: r["video_id"] for r in csv.DictReader(f)}


def load_words(video_id, root=ROOT / "data/interim/captions"):
    return json.loads((Path(root) / f"{video_id}.words.json").read_text())


def common_tokens(texts_by_race, fields, min_df=5):
    """Tokens used in >= min_df races where they are not part of a race-card name: generic vocabulary."""
    df = {}
    for rk, toks in texts_by_race.items():
        name_toks = {norm(t) for n in fields.get(rk, {}).values() for t in n.split()}
        for t in set(toks) - name_toks:
            df[t] = df.get(t, 0) + 1
    return {t for t, c in df.items() if c >= min_df}


class Mention:
    __slots__ = ("i0", "i1", "horse", "resolver", "score", "kind")

    def __init__(self, i0, i1, horse, resolver, score=1.0, kind="full"):
        self.i0, self.i1, self.horse, self.resolver, self.score, self.kind = i0, i1, horse, resolver, score, kind

    def __repr__(self):
        return f"M({self.i0}-{self.i1} #{self.horse} {self.resolver}/{self.kind} {self.score:.2f})"


class Resolver:
    """Finds horse mentions in one race's token list. tokens: list of dicts with 'n' (norm), 'end', 'comma'."""

    FULL_T, PART_T, MARGIN = 0.74, 0.86, 0.10

    def __init__(self, field, common):
        self.field = field
        self.forms = {h: norm(n) for h, n in field.items()}
        self.name_toks = {h: [norm(x) for x in n.split()] for h, n in field.items()}
        tok_count = {}
        for n in field.values():
            for t in {norm(x) for x in n.split()}:
                tok_count[t] = tok_count.get(t, 0) + 1
        self.edges = {norm(n.split()[0]) for n in field.values()} | {norm(n.split()[-1]) for n in field.values()}
        # ASR may turn a name's first/last word into a function word ("Too Bird Hit" -> "Two Bird Hit")
        self.edges |= {w for w in FUNCTION if len(w) >= 3 and
                       any(w[0] == e[0] and sim(w, e) >= 0.6 for e in set(self.edges) if len(e) <= 4)}
        self.parts = {}
        for h, n in field.items():
            ps = [norm(x) for x in n.split()]
            if len(ps) < 2:
                continue
            self.parts[h] = [p for p in ps if len(p) >= 4 and tok_count[p] == 1
                             and p not in common and p not in CALL_WORDS and p not in FUNCTION]

    def _full_ok(self, h, words, s, common, cap=True, cap_any=True):
        """Threshold by name length; windows made of generic words need a near-exact match, and a generic
        word at a window edge must sound like the name's edge word unless the whole window scores high."""
        form = self.forms[h]
        t = 0.88 if len(form) <= 5 else 0.80 if len(form) <= 7 else self.FULL_T
        if s < t:
            return False
        gen = [w in common or w in CALL_WORDS or w in FUNCTION for w in words]
        if all(gen):
            return s >= 0.92 and cap  # generic words make a name only when the ASR capitalised them
        if not cap_any and s < 0.9:
            return False  # an all-lower-case window ("perfect", "work", "either") needs a near-exact match
        ntoks = self.name_toks[h]
        for w, g, edge in ((words[0], gen[0], ntoks[0]), (words[-1], gen[-1], ntoks[-1])):
            if g and w != edge and sim(w, edge) < 0.6 and s < 0.78:
                return False
        return True

    def _score(self, comp, words, common, partial_ok=True, cap=True, cap_any=True):
        """Best (score, horse, kind) for one window, or None if below threshold or ambiguous."""
        cands, scores = [], {}
        for h, form in self.forms.items():
            s = scores[h] = sim(comp, form)
            if self._full_ok(h, words, s, common, cap, cap_any):
                cands.append((s, h, "full"))
            if len(words) <= 2 and partial_ok and len(comp) >= 4:
                for p in self.parts.get(h, []):
                    s2 = SequenceMatcher(None, comp, p).ratio()  # raw spelling only: phonetic keys are too loose
                    if s2 >= self.PART_T and abs(len(comp) - len(p)) <= 2:
                        cands.append((s2 - 0.04, h, "part"))
        if not cands:
            return None
        best = max(cands)
        other = max([c[0] for c in cands if c[1] != best[1]] + [v for h, v in scores.items() if h != best[1]]
                    + [0.0])
        if best[0] - other < self.MARGIN:
            return None
        return best

    def find(self, toks, common):
        n = len(toks)
        skip = set()
        def upto(i, k):  # the next k tokens, not past the end of the sentence
            out = []
            for x in range(i + 1, min(n, i + 1 + k)):
                if toks[x - 1]["end"]:
                    break
                out.append(x)
            return out

        for i, t in enumerate(toks):
            if t["n"] in CONTEXT_SKIP:
                skip.update(upto(i, 4))
            # sire / dam lines: "he's by X", "she is by X", "out of the great mare X"
            if t["n"] == "by" and i and toks[i - 1]["n"] in {"hes", "shes", "is", "colt", "filly", "gelding",
                                                               "mare", "horse"}:
                skip.update(upto(i, 3))
            if t["n"] == "of" and i and toks[i - 1]["n"] == "out" and i + 1 < n and \
                    (toks[i + 1]["n"] in {"the", "a", "an"} or toks[i + 1]["raw"][:1].isupper()):
                skip.update(upto(i, 5))
        cands = []
        for i in range(n):
            if i in skip or not toks[i]["n"] or toks[i]["n"] in FUNCTION and toks[i]["n"] not in self.edges:
                continue
            for L in range(1, 6):
                j = i + L - 1
                if j >= n or j in skip:
                    break
                if L > 1 and (toks[j - 1]["end"] or toks[j - 1]["comma"]):
                    break
                last = toks[j]["n"]
                if not last or last in FUNCTION and last not in self.edges:
                    continue
                words = [NUM_DIGITS.get(toks[x]["n"], toks[x]["n"]) for x in range(i, j + 1)]
                if L == 1 and (words[0] in common or words[0] in CALL_WORDS) and \
                        words[0] not in self.forms.values():
                    continue
                comp = "".join(words)
                if len(comp) < 3:
                    continue
                # partial names only for capitalised ASR tokens (the ASR capitalises proper nouns)
                partial_ok = toks[i]["raw"][:1].isupper() and not self._cap_neighbour(toks, i, j) and not any(w in common or w in CALL_WORDS or w in FUNCTION or w.isdigit() for w in words)
                r = self._score(comp, words, common, partial_ok, toks[i]["raw"][:1].isupper(),
                                any(toks[x]["raw"][:1].isupper() for x in range(i, j + 1)))
                if r:
                    cands.append(Mention(i, j, r[1], "name", r[0], r[2]))
        # full-name windows first (best score, then longer), partial single tokens only in what is left
        cands.sort(key=lambda m: (m.kind != "full", -(m.score + 0.01 * (m.i1 - m.i0)), m.i0))
        taken, out = set(), []
        for m in cands:
            if any(x in taken for x in range(m.i0, m.i1 + 1)):
                continue
            taken.update(range(m.i0, m.i1 + 1))
            out.append(m)
        out += self._numbers(toks, taken)
        out += self._caps(toks, taken)
        out.sort(key=lambda m: m.i0)
        return self._merge(out, toks)

    @staticmethod
    def _cap_neighbour(toks, i, j):
        """A capitalised word right before/after a partial hit suggests a longer, unmatched name."""
        before = i > 0 and not toks[i - 1]["end"] and not toks[i - 1]["comma"] and toks[i - 1]["raw"][:1].isupper()
        after = j + 1 < len(toks) and not toks[j]["end"] and not toks[j]["comma"] and \
            toks[j + 1]["raw"][:1].isupper()
        return before or after

    def _numbers(self, toks, taken):
        out = []
        for i in range(len(toks) - 1):
            if toks[i]["n"] != "number" or i in taken or i + 1 in taken or toks[i]["end"]:
                continue
            if i and toks[i - 1]["n"] in {"start", "win", "race", "gate", "barrier", "draw", "the"}:
                continue
            w = toks[i + 1]["n"]
            v = NUM_WORDS.get(w, int(w) if w.isdigit() else None)
            if v in self.field:
                out.append(Mention(i, i + 1, v, "number"))
                taken.update((i, i + 1))
        return out

    def _caps(self, toks, taken):
        out = []
        for i, t in enumerate(toks):
            if t["n"] not in {"cap", "caps"} or i in taken:
                continue
            prev = toks[i - 1]["n"] if i else ""
            prev2 = toks[i - 2]["n"] if i > 1 else ""
            if f"{prev2} {prev}" in CAP_WORDS:
                h, i0 = CAP_WORDS[f"{prev2} {prev}"], i - 2
            elif prev in CAP_WORDS and prev2 not in {"and", "light", "pale", "sky"}:
                h, i0 = CAP_WORDS[prev], i - 1
            else:
                continue
            if i0 > 0 and toks[i0 - 1]["n"] == "and":  # two-colour cap, e.g. "red and white cap"
                continue
            if h in self.field and not any(x in taken for x in range(i0, i + 1)):
                out.append(Mention(i0, i, h, "colour"))
                taken.update(range(i0, i + 1))
        return out

    def _merge(self, ms, toks):
        """Fold cap-colour phrases into the adjacent name of the same horse; drop conflicting colours."""
        verbs = {"is", "was", "are", "its", "s"}
        out = []
        for m in ms:
            if m.resolver != "colour":
                out.append(m)
                continue
            names = [x for x in ms if x.resolver == "name" and same_sentence(toks, x.i0, m.i0)
                     and abs(x.i0 - m.i0) <= 12]
            if not names:
                out.append(m)
                continue
            near = min(names, key=lambda x: abs(x.i0 - m.i0))
            if near.horse != m.horse:
                continue  # colour contradicts the nearest name: trust neither link, drop the colour
            if near.i0 > m.i1:  # "the pink cap of Camp Ma Wang": one span if no verb in between
                gap = [toks[x]["n"] for x in range(m.i1 + 1, near.i0)]
                if len(gap) <= 10 and not verbs & set(gap):
                    near.i0 = m.i0
            elif m.i0 - near.i1 <= 4:  # "Black Belt the pink cap"
                near.i1 = m.i1
        # merge consecutive mentions of the same horse ("Power Jju Jju", stutters)
        out.sort(key=lambda m: m.i0)
        merged = []
        for m in out:
            if merged and merged[-1].horse == m.horse and m.i0 <= merged[-1].i1 + 1 \
                    and not toks[merged[-1].i1]["end"]:
                merged[-1].i1 = max(merged[-1].i1, m.i1)
                continue
            merged.append(m)
        return merged


def same_sentence(toks, a, b):
    lo, hi = min(a, b), max(a, b)
    return not any(toks[x]["end"] for x in range(lo, hi))
