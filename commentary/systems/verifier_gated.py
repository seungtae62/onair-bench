"""B4: verifier-gated writer, training-free (Pitwall-style, 2607.06495 Sec. 6.1-6.2: write, extract typed claims,
verify against the current state, retry, template fallback). In Pitwall this generate-verify-retry-template loop builds
the fine-tuning corpus (Sec. 6.2: GPT-4o targets, retried twice, then template; 81.9% admitted); its serving generator
is a LoRA-tuned Phi-4-mini whose published cards keep only verified claims (Sec. 6.2, 7.7). B4 runs that loop online
with the zero-shot writer shared with B3 and ours, so no generator is fine-tuned here.

Same input, template event string and writer prompt as B3 (systems/writer_ungated.py). After each written line the
frozen src/claims extractor (--version v3.3, the scorer's headline rule set) pulls typed claims from it, and every
order claim is checked against the CURRENT STATE: the newest reading in ctx.feed (the system never sees the official
truth). Verification view of a reading: boxes front to back; unidentified boxes, repeated identities and unsure
identities (unit conf <= prompt.UNSURE_CONF, closer to Pitwall's calibrated state) are unknown runners. Per claim:
  leads / top_k / rank          pass if true whatever the unknown boxes ahead are (each counted as no runner or as
                                one), contradicted if false either way, else unsupported (depends_on_unknown)
  ahead_of                      the relative order of the two identified boxes
  last                          contradicted if an identified non-subject box is behind; pass only when every
                                runner of the field is identified; else unsupported
  wins / finish_rank            unsupported unless the newest reading has the finish line in view; then rank 1 / k
  gaining / fading              rank change from the previous reading: pass if it moved that way, contradicted if it
                                moved the other way, unsupported if unchanged (no_margin_in_state: no margins in a
                                stream) or if the unknown boxes decide it
  naming an unsure identity or a runner the reading does not place: unsupported; lateral / other / unresolved: skipped
With no unknown box these verdicts equal judge.holds_order / holds_trend on singleton groups (parity-tested), except
an unchanged rank. This is not the scorer itself: the extractor also gets the job's history lines from the last 8 s
(antecedents), uses a leave-one-out vocabulary, times the line at the dispatch time, and the state is a noisy stream
reading with unit confidences rather than the official checkpoint order.
Admission (Pitwall Sec. 6.2 corpus rule): a line passes when it makes at least one checkable claim (verdict pass or contradicted)
and zero contradicted claims; options require_checkable (default true) and fail_unsupported (default false: an
unsupported claim neither fails a line nor counts as checkable). A failed line, an empty retry included, is retried
with a feedback turn naming the failed claims, up to `retries` times (default 2 as in Pitwall's corpus loop; Pitwall
does not say what its retry prompt contains; 1 = sensitivity option). When every try fails the step emits a fallback: the safe order template from the confident front of the
newest reading (fallback.state_line; not the job's last emitted line again), else an unused inventory line
(systems/fallback.py, as in B3: user low-confidence lines with the estimated race phase first, then sheet lines with
participant lines only about runners confirmed in the current frames, then card lines), else nothing (used up).
An empty FIRST reply is the writer staying silent: no line. Step meta: outcome pass | retried_pass | fallback |
silent, per-attempt claim verdicts and failure reasons, running counts and rates (over pass + retried_pass +
fallback).
Deviations from Pitwall: (1) the verifier's extractor is the scorer's frozen rule-based extractor (Pitwall used an
LLM extractor), so B4 filters nearly the same claims the scorer will judge: this favours the baseline; (2) the state
is a noisy order stream with unit identity confidences, not Pitwall's exact official timing snapshot (Pitwall's
calibrated Monte Carlo engine forecasts outcomes; its verifier checks the observed snapshot); (3) finish calls are held
to a finish-line reading; (4) zero-shot writer instead of a gated LoRA fine-tune; (5) the retry turn names the failed
claims; (6) the fallback template names at most 2 confident front runners (Pitwall's is a deterministic generator over
the state; its content is not specified); (7) writer and retry requests carry max_tokens = request_max_tokens (default
1024, room for low-effort reasoning; B3's option; step meta length_rounds counts finish_reason "length").
Extractor vocabulary (the extractor's common-token set): read from prompts/systems/verifier_vocab.txt (snapshotted
with the prompts), one leave-one-out set per race = extract.build_common's rule over every OTHER race's captions.
Rebuild it offline with `python -I systems/verifier_gated.py build-vocab` (reads race-card names via
names.load_fields, video_index.csv and the caption files; never results). A plugin step opens no file.
Extractor code: <code dir>/claims/ when a run snapshot carries a copy, else <project>/src/claims (frozen, read-only).
"""

import functools
import hashlib
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # commentary/ (prompt, systems)
from systems import base, fallback
from systems import writer_ungated as W

HERE = Path(__file__).resolve()
VOCAB_FILE = HERE.parents[1] / "prompts" / "systems" / "verifier_vocab.txt"
EXTRACTOR_VERSION = "v3.3"
EXTRACTOR_SHA256 = {  # frozen v3.3 snapshot (results/20261120-2143-claims-v3.3/code_sha256.txt)
    "extract.py": "4d6a31e78a206d9321b80c3294a6801264fd31b3d6bb4821e8e79f1092d87680",
    "names.py": "38d4f4c097027395fdcf35e8d1262f960edf4a641ec4d8199b17fef01d7c1944"}
RETRIES = 2  # Pitwall Sec. 6.2 corpus loop; --sys-opt retries=1 = sensitivity
ORDER_PREDS = {"leads", "rank", "top_k", "ahead_of", "last"}
TREND_PREDS = {"gaining", "fading"}
FINISH_PREDS = {"wins", "finish_rank"}
NEEDS_K = {"rank", "top_k", "finish_rank"}
ANTECEDENT_S = 8.0  # history lines this recent go to the extractor too (pronoun antecedents, as extract.py uses)


def claims_dir():
    """Directory of the frozen extractor: a run snapshot's code/claims/ copy, else the first ancestor's src/claims
    (the project, also when this module runs from <project>/results/<run>/code/)."""
    for d in [HERE.parents[1] / "claims"] + [p / "src" / "claims" for p in HERE.parents[1:]]:
        if (d / "extract.py").is_file() and (d / "names.py").is_file():
            return d
    raise FileNotFoundError("src/claims/extract.py not found next to or above commentary/")


@functools.cache
def extractor():
    """extract.py of claims_dir() as a module (frozen code, imported read-only; it imports names from its dir)."""
    d = claims_dir()
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
    spec = importlib.util.spec_from_file_location("claims_extract", d / "extract.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def extractor_sha256():
    d = claims_dir()
    return {f: hashlib.sha256((d / f).read_bytes()).hexdigest() for f in ("extract.py", "names.py")}


def caption_tokens():
    """(fields, {race_key: caption tokens}) for every race with captions: the inputs of extract.build_common.
    Offline only (build-vocab); reads race-card names, video_index.csv and the caption files."""
    X = extractor()
    fields, vids = X.N.load_fields(), X.N.load_video_ids()
    texts = {}
    for rk in fields:
        p = X.N.ROOT / f"data/interim/captions/{vids.get(rk)}.words.json"
        if rk in vids and p.exists():
            texts[rk] = [t["n"] for t in X.tokenize(X.N.load_words(vids[rk]))]
    return fields, texts


def build_vocab(fields, texts):
    """{race_key: sorted common tokens without that race's captions, "*": over all races}."""
    N = extractor().N
    out = {"*": sorted(N.common_tokens(texts, fields))}
    for rk in sorted(texts):
        out[rk] = sorted(N.common_tokens({k: t for k, t in texts.items() if k != rk}, fields))
    return out


def write_vocab(path=VOCAB_FILE):
    fields, texts = caption_tokens()
    v = build_vocab(fields, texts)
    sums = extractor_sha256()
    head = ["# B4 extractor vocabulary: src/claims common tokens (extract.build_common rule), one line per race "
            "built without that race's captions; '*' = all races (for a race without a line)",
            f"# {len(texts)} caption files; extract.py {sums['extract.py']}; names.py {sums['names.py']}",
            "# rebuild: python -I systems/verifier_gated.py build-vocab"]
    Path(path).write_text("\n".join(head + [f"{k} {' '.join(t)}" for k, t in v.items()]) + "\n", encoding="utf-8")
    return v


@functools.cache
def load_vocab(path=VOCAB_FILE):
    out = {}
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        if ln.strip() and not ln.startswith("#"):
            k, *toks = ln.split()
            out[k] = frozenset(toks)
    if "*" not in out:
        raise ValueError(f"{path}: no '*' line")
    return out


def vocab(race_key):
    """Common-token set for race_key (leave-one-out line of the vocabulary file, else the all-race set)."""
    v = load_vocab()
    return v.get(race_key, v["*"])


def extract_line(race_key, field, text, t, history=()):
    """Claims of `text` spoken at t (recent history lines go first, for antecedents; only claims of `text` are
    returned). field = {saddle_no: card name}; history = [(t_video, text)]."""
    X = extractor()
    lines = [{"t_video": ht, "text": hx} for ht, hx in history if t - ANTECEDENT_S <= ht < t and str(hx).strip()]
    lines.append({"t_video": t, "text": text})
    claims, _ = X.extract_race(race_key, X.lines_to_words(lines), field, set(vocab(race_key)), "system:b4", False,
                               EXTRACTOR_VERSION)
    return [c for c in claims if c["t_video"] >= t - 1e-6]


# ---------------------------------------------------------------- checks against the state
def vstate(row):
    """Verification view of a reading: boxes front to back with unidentified boxes, repeats and unsure identities
    (conf <= prompt.UNSURE_CONF) as None (an unknown runner); the unsure saddle numbers; finish line in view."""
    conf, order, unsure = W.unit_conf(row), [], set()
    for n in W.positions(row):
        c = conf.get(n) if n is not None else None
        if c is not None and c <= W.prompt.UNSURE_CONF:
            unsure.add(n)
            n = None
        order.append(n)
    return {"order": order, "unsure": unsure, "finish_line": bool(row.get("finish_line"))}


def rank_span(order, s):
    """(best, worst) rank of s: unknown boxes ahead of it counted as no runner / as one runner each."""
    i = order.index(s)
    return sum(x is not None for x in order[:i]) + 1, i + 1


def _ints(x):
    if x is None:
        return []
    return [int(x)] if isinstance(x, (int, float)) else [int(v) for v in x]


def _trend(pred, subj, prev, cur):
    """gaining / fading from the previous reading to the newest one: pass if every subject's rank moved that way
    whatever the unknown boxes are, contradicted if one moved the other way, unsupported otherwise (unchanged rank:
    no_margin_in_state, the stream has no margins; else depends_on_unknown)."""
    out = []
    for s in subj:
        (a_lo, a_hi), (b_lo, b_hi) = rank_span(prev, s), rank_span(cur, s)
        better, worse = b_hi < a_lo, b_lo > a_hi
        if pred == "fading":
            better, worse = worse, better
        out.append("pass" if better else "contradicted" if worse else
                   "same" if a_lo == a_hi == b_lo == b_hi else "unknown")
    if "contradicted" in out:
        return "contradicted", "state_trend"
    if all(x == "pass" for x in out):
        return "pass", "state_trend"
    return "unsupported", "depends_on_unknown" if "unknown" in out else "no_margin_in_state"


def check_claim(c, cur, prev, field_size):
    """(verdict, reason) of one claim against the newest reading `cur` (and `prev` for trends), both vstate views:
    pass | contradicted (whatever the unknown boxes are) | unsupported (the state cannot settle it) | skipped (not
    checkable). Singleton positions: a stream reading has no abreast groups; with no unknown box the verdicts equal
    judge.holds_order / holds_trend on singleton groups (an unchanged rank excepted: unsupported here)."""
    pred, subj, obj, k = c.get("predicate"), _ints(c.get("subject")), _ints(c.get("object")), c.get("k")
    if pred not in ORDER_PREDS | TREND_PREDS | FINISH_PREDS:
        return "skipped", "not_checkable"
    if not subj or c.get("resolver") == "unresolved":
        return "skipped", "unresolved_subject"
    if pred in NEEDS_K and (k is None or int(k) < 1):
        return "skipped", "missing_k"
    if pred == "ahead_of" and (not obj or set(obj) & set(subj)):
        return "skipped", "bad_object"
    if cur is None:
        return "unsupported", "no_reading"
    named = subj + (obj if pred == "ahead_of" else [])
    if set(named) & cur["unsure"]:
        return "unsupported", "unsure_identity"
    if not set(named) <= set(cur["order"]) - {None}:
        return "unsupported", "not_in_state"
    if pred in FINISH_PREDS:  # a finish call needs a reading with the finish line in view
        if not cur["finish_line"]:
            return "unsupported", "finish_line_not_in_view"
        pred, k = "rank", 1 if pred == "wins" else int(k)
    if pred in TREND_PREDS:
        if prev is None:
            return "unsupported", "no_previous_reading"
        if set(subj) & prev["unsure"]:
            return "unsupported", "unsure_identity"
        if not set(subj) <= set(prev["order"]) - {None}:
            return "unsupported", "not_in_state"
        return _trend(pred, subj, prev["order"], cur["order"])
    order = cur["order"]
    if pred == "ahead_of":  # the relative order of two identified boxes does not depend on the unknown ones
        ok = all(order.index(s) < order.index(o) for s in subj for o in obj)
        return ("pass", "state") if ok else ("contradicted", "state")
    if pred == "last":
        behind = any(x is not None and x not in subj for s in subj for x in order[order.index(s) + 1:])
        if behind:
            return "contradicted", "state"
        known = sum(x is not None for x in order)
        return ("pass", "state") if known >= field_size else ("unsupported", "state_not_full_field")
    span = {s: rank_span(order, s) for s in subj}
    if pred in ("leads", "top_k"):
        kk = len(subj) if pred == "leads" else int(k)
        if all(hi <= kk for _, hi in span.values()):
            return "pass", "state"
        if any(lo > kk for lo, _ in span.values()):
            return "contradicted", "state"
        return "unsupported", "depends_on_unknown"
    k = int(k)  # rank
    if all(lo == hi == k for lo, hi in span.values()):
        return "pass", "state"
    if any(not lo <= k <= hi for lo, hi in span.values()):
        return "contradicted", "state"
    return "unsupported", "depends_on_unknown"


def verify(claims, cur, prev, field_size, require_checkable=True, fail_unsupported=False):
    """(verdicts [{text, predicate, subject, k, object, hedge, verdict, reason}], failure reasons). The line passes
    when the reasons are empty: contradicted (any contradicted claim), unsupported (fail_unsupported and any
    unsupported claim), no_checkable (require_checkable and no claim with verdict pass or contradicted)."""
    out = []
    for c in claims:
        v, r = check_claim(c, cur, prev, field_size)
        out.append({"text": c.get("text"), "predicate": c.get("predicate"), "subject": c.get("subject"),
                    "k": c.get("k"), "object": c.get("object"), "hedge": c.get("hedge"), "verdict": v, "reason": r})
    verdicts = {x["verdict"] for x in out}
    reasons = (["contradicted"] if "contradicted" in verdicts else []) + \
        (["unsupported"] if fail_unsupported and "unsupported" in verdicts else []) + \
        (["no_checkable"] if require_checkable and not verdicts & {"pass", "contradicted"} else [])
    return out, reasons


def problem_text(verdicts, reasons):
    """Feedback for a retry: the failed claims by text, or that the line confirms no position."""
    bad = [f'"{x["text"]}" (the order shows otherwise)' for x in verdicts if x["verdict"] == "contradicted"]
    unsup = [f'"{x["text"]}" (not shown in the order)' for x in verdicts if x["verdict"] == "unsupported"]
    out = []
    if "contradicted" in reasons or "unsupported" in reasons:
        out.append("The running order in the events above does not support: "
                   + "; ".join(bad + (unsup if "unsupported" in reasons else [])) + ".")
    if "no_checkable" in reasons:
        out.append("It states no running position that the events above confirm"
                   + (f"; not shown: {'; '.join(unsup)}" if unsup and "unsupported" not in reasons else "") + ".")
    return " ".join(out)


# ---------------------------------------------------------------- plugin
OUTCOMES = ("pass", "retried_pass", "fallback")


def fallback_line(rs, cap, last_text=None, phase=None):
    """(Line, source): the safe order template of the newest reading's confident front (two runners, else one, within
    the word cap, not the job's last emitted line again), else an unused inventory line (phase-preferred; sheet
    participant lines only about rs.confirmed(), see fallback.Inventory.next), else (None, "none")."""
    front = W.confident_front(rs.last)
    for n in (2, 1):
        text = fallback.state_line(front[:n], rs.names)
        if text and len(text.split()) <= cap and text != last_text:
            return base.Line(text, kind="fallback", state=rs.state()), "state_template"
    item = rs.inventory.next(about=W.identified(rs.last)[:3], max_words=cap, phase=phase, confirmed=rs.confirmed())
    if item is not None:
        return base.Line(item["text"], kind="fallback", state=rs.state()), f"inventory:{item['id']}"
    return None, "none"


class System(W.System):
    """B4 (see module docstring). Options: policy always (default: the writer every step) | prior | quiet25 | quiet5
    (colour policy of B3 before the gate), retries (default 2), require_checkable (default true), fail_unsupported
    (default false), seed, colour_p."""
    template_files = W.WRITER_FILES + ("verifier_retry.txt",)
    prompt_files = template_files + ("verifier_vocab.txt",)
    default_params = {**W.System.default_params, "policy": "always", "retries": RETRIES, "require_checkable": True,
                      "fail_unsupported": False}
    est_per_step = {**W.System.est_per_step, "calls": 1 + RETRIES}  # upper bound: every retry at every step

    def __init__(self, params=None):
        super().__init__(params)
        if not isinstance(self.params["retries"], int) or isinstance(self.params["retries"], bool) \
                or self.params["retries"] < 0:
            raise ValueError("retries must be an integer >= 0")
        for k in ("require_checkable", "fail_unsupported"):
            if not isinstance(self.params[k], bool):
                raise ValueError(f"{k} must be true or false")
        self.est_per_step = {**self.est_per_step, "calls": 1 + self.params["retries"]}
        if extractor_sha256() != EXTRACTOR_SHA256:
            raise SystemExit(f"{claims_dir()}: extractor code differs from the frozen v3.3 snapshot")
        load_vocab()
        extractor()

    def claim_lines(self, ctx, rs, prompts, cap, meta):
        system, context, turn = prompts
        mt = self.params["request_max_tokens"]
        res = ctx.call(system, turn, schema=W.SCHEMA, tag="writer", context=context, max_tokens=mt)
        text = W.reply_text(res)
        meta.update(json_ok=res.json_ok, flagged=res.flagged, length_rounds=W.length_rounds(res))
        if not text:
            rs.counts_v["silent"] += 1
            meta["verifier"] = {"outcome": "silent", "counts": dict(rs.counts_v), "rates": rates(rs.counts_v)}
            return []
        cur = vstate(rs.last) if rs.last is not None else None
        prev = vstate(rs.prev) if rs.prev is not None else None
        field = {int(n): rs.names.get(int(n), "") for n in ctx.race.field}
        hist = [(t, x) for t, x, _ in ctx.history]
        t_line = max([ctx.t_dispatch] + [t + 0.001 for t, _ in hist])
        attempts, outcome, lines, p = [], "fallback", [], self.params
        ask = ("state at least one position the events show and none they contradict" if p["require_checkable"]
               else "state only positions the events show, or name no position")
        for i in range(p["retries"] + 1):
            if text:
                claims = extract_line(ctx.race.race_key, field, text, t_line, hist)
                verdicts, reasons = verify(claims, cur, prev, len(field), p["require_checkable"],
                                           p["fail_unsupported"])
            else:  # an empty retry: the writer gave up
                verdicts, reasons = [], ["empty"]
            attempts.append({"text": text, "ok": not reasons, "reasons": reasons, "claims": verdicts})
            if not reasons:
                outcome = "pass" if i == 0 else "retried_pass"
                lines = [base.Line(text, kind="claim", state=rs.state())]
                break
            if i == p["retries"]:
                break
            problem = problem_text(verdicts, reasons) if text else "It was empty."
            retry = self.templates[3].substitute(line=text, problem=problem, ask=ask)
            res = ctx.call(system, turn + retry, schema=W.SCHEMA, tag=f"retry{i + 1}", context=context, max_tokens=mt)
            meta["length_rounds"] += W.length_rounds(res)
            text = W.reply_text(res)
        source = None
        if outcome == "fallback":
            line, source = fallback_line(rs, cap, ctx.history[-1][1] if ctx.history else None,
                                         meta["fallback"]["phase"])
            lines = [line] if line else []
            if source.startswith("inventory:sheet:"):
                meta["sheet_key"] = source[len("inventory:sheet:"):]
        rs.counts_v[outcome] += 1
        meta["verifier"] = {"outcome": outcome, "attempts": attempts, "fallback_source": source,
                            "order": cur and cur["order"], "unsure": cur and sorted(cur["unsure"]),
                            "prev_order": prev and prev["order"], "counts": dict(rs.counts_v),
                            "rates": rates(rs.counts_v)}
        return lines

    def race_state(self, ctx):
        rs = super().race_state(ctx)
        if not hasattr(rs, "counts_v"):
            rs.counts_v = dict.fromkeys(OUTCOMES + ("silent",), 0)
        return rs


def rates(counts):
    """Share of each outcome over the written (non-silent) lines so far; None before the first."""
    n = sum(counts[k] for k in OUTCOMES)
    return {k: (round(counts[k] / n, 4) if n else None) for k in OUTCOMES}


if __name__ == "__main__":
    if sys.argv[1:] != ["build-vocab"]:
        raise SystemExit("usage: python -I systems/verifier_gated.py build-vocab")
    v = write_vocab()
    print(f"wrote {VOCAB_FILE} ({len(v) - 1} races, {len(v['*'])} tokens in the all-race set)")
