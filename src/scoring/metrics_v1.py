"""ON-AIR metric suite v1 (notes/metrics_spec.md, pre-registered 2026-11-23; parameters below are fixed by it).

Usage:
    uv run python -I -B src/scoring/metrics_v1.py OUT_DIR --lines L1.jsonl ... [--claims C.jsonl ...]
        [--human-claims data/processed/claims/human_asr_v3.3.jsonl] [--provenance ANALYSIS/provenance.json]
        [--facts FACTS.jsonl] [--reference-scores score.py/metrics.json ...] [--embed | --no-embed | --embed-fake]
        [--embed-model2 M] [--embed-cache F] [--embed-cache-seed F ...] [--embed-budget-usd 0.05] [--gate-threshold X]
        [--sheets data/interim/sheets [--allow-partial-sheets]] [--ambiguity-stream DIR] [--gated SRC ...]

Inputs: commentary lines as written by commentary/run.py (or realtime_analyze virtual_run/), their claims from the
frozen extractor (run here with --version v3.3 when --claims is not given) and/or the human ASR claims (lines = the
human caption lines). Verdicts: score.apply_switch_rule + judge.judge_checkpoint (lag 3 s, lead 1 s), as score.py.
Order states (group 3a): a `state` list on the lines, or `<race>.*stream.jsonl` next to the line file / next to the
original line file named in --provenance. Realtime blocks (group 2) from metrics.json in the same run dirs.

Writes to OUT_DIR: metrics_v1.json (per source: groups 1-5, macro over races + race-cluster bootstrap 95% CI),
per_race.csv, fact_hits.csv, facts.jsonl, state_checkpoints.csv, heard_checkpoints.csv, manifest.json (code and input
SHA-256, environment, embedding spend). No caption text is written.

Amendment v1.3 (2026-11-28): the in-race order-fact recall CIR is reported as TOR (timely order-fact recall); every
cir* column / key gets a tor* twin with the same value (TOR_ALIASES; the cir* names stay readable). With --sheets the
confirmed-information group CIU is added (per source "ciu" block, ciu*/cf_* columns, ciu_mentions.csv): pre-race facts
of data/interim/sheets/<race>.json matched in each line by src/scoring/confirmed_facts.py.

Group 4 (amendment v1.3, user 2026-11-28): the similarity reference is the team's Whisper transcripts
(data/raw/krbc_whisper, one file per video, mapped by video_id from data/release/onair-v1/labels/videos.csv, each used
file checked against its SHA256SUMS); they cover 31 of the 52 eval races, and group 4 is scored on those only (the
others are n/a). The YouTube captions remain the human row's lines for groups 1-3 and CIU; the human row's group 4
(captions vs Whisper) is a descriptive ceiling. Per-race Whisper sha256 go to metrics_v1.json group4_reference.

Embeddings: the OpenRouter embeddings API (paid) is called only with --embed; by default (or --no-embed) only cached
vectors are used and missing ones are counted in the manifest; --embed-fake uses a deterministic hashed bag-of-words
embedder (no network; mock runs and tests only, recorded under its own model name).

Readings where the spec is ambiguous are marked "INTERPRETATION" in the code and listed in metrics_v1.json.
"""

from __future__ import annotations

import argparse
import base64
import bisect
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src/claims"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from facts import build_provisional, leads_set, load_facts, matches, positions, usable, write_facts  # noqa: E402
from judge import CON, EXC, FINISH_PREDS, ORDER_PREDS, SUP, TREND_PREDS, UNV, _ints, judge_checkpoint, spans  # noqa: E402
from score import apply_switch_rule, premature_finish_calls, read_claims  # noqa: E402
from truth import PROC, load_truth  # noqa: E402
import confirmed_facts as CF  # noqa: E402

METRICS_VERSION = "metrics-v1.3"  # spec amendments v1.1 + v1.2 (2026-11-23) + v1.3 (2026-11-28: TOR naming, CIU)
# ---- parameters fixed by notes/metrics_spec.md (do not change)
W_PRE, W_POST = 2.5, 2.0  # race window W_r = [t_start - 2.5, t_win + 2]
LAG_MAX, LEAD_MAX = 3.0, 1.0  # judge.py checkpoint window
IN_RACE_PAD = 2.0  # existing headline window (score.py)
CIR_LEAD, CIR_W, CIR_W_SENS = 1.0, 5.0, (3.0, 5.0, 8.0)
FINISH_EARLY_LEAD = 3.0  # v1.1 sensitivity: finish facts credited from a_f - 3 s
MARKED_KINDS = ("fallback", "colour")  # commentary/systems/base.py kinds; descriptive only (line shares)
TCR_W, TCR_H = 10.0, 5.0
ALPHA = 0.5  # TREC RTS gain-minus-pain weight
HEDGED_PAIN = 0.5  # sensitivity: a hedged contradicted claim costs half a contradiction
STATE_DELAYS = (0.0, 1.0, 2.0)
FAGIN_P = 0.5
TRACE_TAU, TRACE_PRUNE = 3.0, 5.0
REF_PAUSE, REF_MAX = 0.6, 4.0
ROUGE_BIN = 10.0
ECE_BINS = 10
BOOT_REPS = 10000
EMBED_MODEL = "sentence-transformers/all-mpnet-base-v2"  # id checked on GET /api/v1/embeddings/models 2026-11-23
EMBED_PRICE = {EMBED_MODEL: 5e-9, "openai/text-embedding-3-large": 1.3e-7,
               "openai/text-embedding-3-small": 2e-8}  # USD per token, listing 2026-11-23
EMBED_URL = "https://openrouter.ai/api/v1/embeddings"
WHISPER_DIR = ROOT / "data/raw/krbc_whisper"  # group-4 reference (spec section 4, amendment v1.3); data only
FAKE_EMBED_MODEL = "fake:hashbow-256"  # deterministic, no network; mock runs and tests only
EXTRACTOR_VERSION = "v3.3"
FROZEN_EXTRACTOR = ROOT / "results/20261120-2143-claims-v3.3/code_sha256.txt"
NLTK_DATA = ROOT / "data/external/nltk_data"
EPS = 1e-6
CHECKABLE = ORDER_PREDS | TREND_PREDS | FINISH_PREDS
NUMS = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                         "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
TOR_ALIASES = {"cir": "tor", **{f"cir_w{w:g}": f"tor_w{w:g}" for w in CIR_W_SENS}, "cir_assertive": "tor_assertive",
               "cir_v0_gated": "tor_v0_gated", "cir_finish_early": "tor_finish_early"}  # v1.3: CIR -> TOR
UNIT_PREDS = ORDER_PREDS | FINISH_PREDS  # a prompt-driven line without such a claim is an order-abstain unit
GATED_SYSTEMS = {"verifier_gated": "b4"}  # step row 'system' -> gate mapping; --gated SRC declares 'order_abstain'
B4_OUTCOME = {"pass": "order", "retried_pass": "order"}  # B4 fallback: by meta.verifier.fallback_source (step_state)
AMBIG_THRESHOLD = 0.5  # commentary/prompt.py UNSURE_CONF: identity conf <= 0.5 is unsure
BASE_DATA = ["records/runners.csv", "records/races.csv", "records/checkpoints.csv", "checkpoint_timeline.csv",
             "video_index.csv"]

INTERPRETATIONS = [
    "races (v1.2): every requested eval race is scored for every source; a race without lines scores CIR = U = "
    "heard order = 0, TRACE 0 (n_model 0) and counts in the macro (first-line latency / TTM stay empty there); "
    "races_without_lines and the analysis dir's failed runs are listed",
    "facts: position 1 at 4C / G1F is the leader fact (no duplicate); FIN gets winner + placings 2-3 and no separate "
    "leader@FIN; lead change = the top abreast groups of consecutive checkpoints share no runner (G1F -> FIN included)",
    "CIR matching is fact-centric: a claim earns credit when its statement is true for f under the tie-aware rules "
    "(the facts.py matcher) and e lies in [a_f - 1, a_f + W]; judge.py's nearest-checkpoint window would cap W at 3 s, "
    "so the judge-gated reading (v0 supported AND matched to f's checkpoint) is kept as column cir_v0_gated",
    "scope (v1.2): W_r applies to the content time b (line t_chunk_end; the human: b = e), so a line about in-race "
    "frames earns credit when emitted up to a_f + W; v1.1 sensitivity cir_finish_early opens the window to a_f - 3 s "
    "for every fact whose matcher has finish = true (winner, placings 2-3 and lead_change@FIN; lead decision)",
    "order predicates (leads / rank) may match finish facts (lead decision 2026-11-23: kept; e.g. 'X is well clear' "
    "at the line credits the winner); finish predicates (wins / finish_rank) match finish facts only; a multi-subject "
    "leads / top_k states a set: it matches leader@c / lead_change@c only when its subjects are exactly the abreast "
    "top group",
    "premature mentions (before a_f - 1 s) earn nothing and do not block a later timely mention; they are counted",
    "U uses binary c_f (W = 5 s) as primary; utility_tcr uses the decayed c_f; N_contradicted_assertive = contradicted "
    "assertive claims of the headline order + finish set selected on the content time b (as the gains); "
    "utility_hedged_pain adds 0.5 x contradicted hedged claims of that set. p_assert = the score.py pass-through "
    "(emission time); p_assert_b = the same set selected on b (v1.2); verdicts are judge.py's on e in both",
    "line classes (v1.1, lead decision): fallback / colour = lines a system marked with that kind "
    "(commentary/systems/base.py); kind is self-reported and descriptive only: every claim of every emitted line "
    "counts for CIR gain, U pain and P_assert whatever its kind (n_claims_on_fallback_or_colour is a diagnostic); "
    "confirmed = a claim of the line is a timely correct mention of a fact (first or repeat); neither = the rest; "
    "lines in scope by content time. non_checkable (style statistic) = no checkable claim, as filler_analyze. Human "
    "lines = human caption lines",
    "TTM median is pooled over uttered facts of all races (race-cluster bootstrap CI); miss rate = 1 - CIR",
    "first-line latency = first line with b >= W_r start: its e minus t_start; rtf = median latency / media seconds "
    "of the call window; emission lag p50/p90 pooled over the emitted lines with the realtime.py percentile rule "
    "(calls that returned no line are left out; the call-level lags per race are in realtime_passthrough)",
    "3a: stream rows must carry t_available; only rows marked stub or a stub / oracle stream fall back to t_video; "
    "line states are available at e_l; the source is recorded per race; a system with a state stream scores a race "
    "without one as empty states. Missing state at a checkpoint (no row available by t_c + D) scores as an empty "
    "list (top-1 0, top-3 0, Fagin 0, coverage 0), as realtime_stream.cmd_causal; tau_b (primary) only for full "
    "states (every ranked runner named; full_state_rate reported), tau_b_legacy = rankeval tie_tau_b on every state; "
    "top3 = rankeval tie_top3; top3_ordered = first three units each at a position its abreast group allows; truth "
    "groups from truth.py (G3F time ties, FIN strict)",
    "3a Fagin K^(p) on state lists (top-k list semantics): pairs tied in the official order cost 0 when both are "
    "named; a named runner ahead of an unnamed one costs 1 only if the unnamed one is strictly ahead officially; "
    "pairs with neither named cost p = 1/2; normalised value 1 - 2K / C(n, 2), n = runners ranked at the checkpoint; "
    "coverage = named / n",
    "3b (v1.2): claims matched to c = order claims whose judge.py checkpoint is c (supported or contradicted) plus "
    "finish claims at FIN with b in W_r and e in [t_win - 1, t_win + W]; implied statements = single positions "
    "(a later claim replaces earlier statements of its runners and positions; a multi-subject rank keeps its subjects "
    "tied), 'last' left out; heard Fagin is position-aware: stated x at k vs unstated y costs 1 iff (y's first "
    "possible official rank < k) differs from (y officially strictly ahead of x), 0 when x and y are abreast; two "
    "stated runners cost 1 when discordant, a stated tie p unless abreast; unstated pairs p; a supported "
    "'X and Y lead' naming exactly the abreast top group counts as top-1 stated",
    "4 (v1.3, user 2026-11-28): the reference is the team's Whisper transcripts (data/raw/krbc_whisper, one file per "
    "video, mapped by truth.py's video_id; file sha256 checked against its SHA256SUMS, its audio path must name the "
    "same video); reference lines = segments with end = min(end, seconds), start >= end skipped, kept when they "
    "overlap W_r (all words kept); TRACE / ROUGE timing = max(segment start, W_r start); same text normalisation; group 4 only for covered eval races "
    "(uncovered: n/a, listed, not 0; macro over the covered races); dTRACE floor = the next covered eval race's "
    "Whisper reference (cyclic over covered races in eval order). The YouTube captions stay the human row's lines "
    "for groups 1-3 and CIU; the human row's group 4 (captions vs Whisper, both the human commentary) is a "
    "descriptive ceiling, not ranked. Embeddings: the API is called only with --embed; --embed-fake = a "
    "deterministic hashed bag-of-words embedder (mock runs and tests only, recorded as its model name)",
    "4: model line time = emission time e_l, lines in scope by content time b; empty lines after normalisation are "
    "dropped; human caption lines split when the start-to-start gap between words is >= 0.6 s, at '>>', or when the "
    "line would span more than 4 s; horse token = horse<saddle no.>; number words zero..twenty as digits; ROUGE-L "
    "bins of 10 s from the W_r start, bins empty on both sides skipped; floor = model lines vs the next covered eval "
    "race's Whisper reference (cyclic), times shifted by the start offset difference; v1.1 primary dtrace = TRACE - floor TRACE "
    "per race (same lines, next race's reference), raw TRACE and the floor kept; words per second on raw whitespace "
    "words of the lines in scope. Late lines (content in W_r, emitted after the reference window ends) find no "
    "reference line within 5 s and lower F1_match: intended, time-aligned similarity includes latency (lead decision)",
    "5: claims inherit their line's confidence; sets selected on the content time b (v1.2); ACE uses min(10, n) "
    "equal-count bins (unweighted mean); AURC / AUGRC with tied confidences use the expected cumulative errors "
    "(random order inside a tie); E-AURC subtracts the discrete optimum (all errors ranked last); typed-question "
    "probabilities are not scored (no run carries them)",
    "v1.3 naming: TOR (timely order-fact recall) = the former CIR; every cir* per-race column and group1 key has a tor* "
    "twin with the identical value (column_aliases); definitions unchanged",
    "CIU units (v1.3): lines in scope by content time b in W_r. The mechanism is declared, not inferred: a source is "
    "confidence-gated when its step rows' 'system' or its line source 'sys:<system>:...' is in GATED_SYSTEMS "
    "(verifier_gated = B4) or it is named in "
    "--gated (contract: step meta order_abstain true|false); every other source and the human reference are "
    "prompt-driven. Prompt-driven unit: a line with no order (leads / rank / top_k / ahead_of / last) or finish "
    "(wins / finish_rank) claim of the frozen extractor, whatever the claim's verdict. Gated unit: every line of a "
    "step marked order-abstain; B4: pass / retried_pass -> not abstain; fallback -> abstain only when it emitted an "
    "inventory line (meta.verifier.fallback_source 'inventory:...', a confirmed fact or colour), not when it emitted "
    "the state order template ('state_template'); outcome silent -> silent; a colour-policy step (meta.action colour, "
    "no verifier verdict) -> abstain. Lines join steps by line.chunk = step k. Refused: a gated source without a "
    "calls file for a race with lines, a written step without its gate meta (incl. a B4 fallback without "
    "fallback_source), gate meta on a source not declared gated",
    "CIU silence share = silent steps / steps with t_chunk_end in W_r (calls/<job>.jsonl of the run; a step is silent "
    "when it logged silent, or, for rows without that flag, when no emitted line has its chunk); n/a without a calls "
    "file (the human). Silent steps are never units",
    "CIU_r = units with >= 1 correct confirmed-fact mention / units; a race with a sheet and no unit (silent races "
    "included) is n/a with its count; races without a sheet are n/a (listed). Confirmed-fact precision = correct / "
    "(correct + wrong) over every line in scope (cf_precision) and over units (cf_precision_units); distinct correct "
    "facts per race-minute = distinct sheet keys said correctly in scope / (W_r seconds / 60); relevance = correct "
    "participant mentions whose runner (trainer: the lowest saddle number of the trainer's runners that has the fact) "
    "has first possible rank <= 3 at the nearest checkpoint with t_c in [e - 3, e + 1], over the correct participant "
    "mentions that have such a checkpoint; interpretation share = units matching the descriptive lexicon "
    "(confirmed_facts.INTERP_RX) / units",
    "CIU fact identity = the sheet's own 'key' (distinct facts, cf_repeat_correct = correct mentions of a fact "
    "already said correctly earlier in the race; descriptive, the selection rule 'said at most once'); a trainer's "
    "runners_here without a sheet fact (sheets keep it only for >= 2) is checked against the count of the trainer's "
    "runners in the sheet's horse facts",
    "CIU matcher (confirmed_facts.py, review-ciu M2): a wrong / unconfirmed verdict needs a sure subject (saddle "
    "number, cap colour, names.py score >= 0.9; not a pronoun); jockey / trainer fields need the runner explicit or "
    "adjacent ('H , ridden by P', 'H is trained by P') unless the verdict is correct; spoken 'horse' / 'male' / "
    "'entire' give no sex (age kept); race numbers need race cues (runners: go to post / in the field / field of N; "
    "runners 'N in the field / line up / take part' correct-only (may count a group, not the field); a past debut "
    "('won on debut') is no mention; "
    "distance: over N metres / N-metre race or trip; race number: 'race N' [at Seoul], correct-only like the race "
    "name, since 'race N' may name another race); class and race number are "
    "dropped in a sentence with a form cue (last, won, from, drops); rating bands ('60 to 80', '60-80') are no "
    "mention; record qualifiers count only inside the match's clause, and today / on the card / this meeting / at a "
    "course make a record ambiguous (no mention); sheet numbers compare only as int / float or a named key",
    "CIU sheet-template-gap rules (lead decision 2026-11-28, added after the template self-check, not from system "
    "outputs): race.meeting 'race N' [at Seoul] (the first self-check missed all 52 'This is race N at Seoul.'), "
    "correct-only, never wrong ('Next up is race 2' is no mention); layoff '(previous | last) start N days ago' "
    "('X had its previous start N days ago.'); jockey with horse 'no previous rides on H | her | him' -> 0 previous "
    "rides ('Jockey J has no previous rides on H.')",
    "CIU going (KRA dirt going by moisture: 건조 dry 1-5 %, 양호 good 6-9, 다습 moist 10-14, 포화 sloppy 15-19, 불량 "
    "muddy 20+): spoken going words map to sets of KRA categories (fast / firm / good to firm -> dry or good; good -> "
    "good; good to soft -> good or moist; moist / damp / humid / wet fast -> moist; wet -> moist or sloppy; sloppy / "
    "saturated -> sloppy; soft / yielding -> moist, sloppy or muddy; muddy / heavy -> muddy) and are correct when the "
    "sheet's category is in the set; the sheet's going word decides its category (KRA English 'wet' = 다습 moist), "
    "else its moisture_pct; a spoken moisture percentage must equal moisture_pct",
    "CIU outside W_r (descriptive, not scored): fact mentions in lines with content time outside W_r per source "
    "(cfo_*); for the human the CIU path builds human caption lines over the whole caption (same pause rule) for "
    "this count only. Under --sheets the human's CIU lines are built separately, so the human's group 1-5 columns are "
    "the same as without --sheets",
    "CIU sensitivity: ambiguity windows from one shared order stream (--ambiguity-stream, <race>.*stream.jsonl, "
    "t_available rules as 3a): a row is ambiguous when its top-3 confidence (row top3_conf, else the minimum identity "
    "conf over the first three boxes; unidentified box 0, no conf recorded 1 as prompt.order_text) is <= the "
    "threshold; contiguous ambiguous rows form one window [first row's availability, next row's availability) clipped "
    "to W_r; per window: a line with content time in it carries a correct fact / a contradicted order or finish claim "
    "has content time in it / no line has content time in it (silence); n/a without a stream",
]


# ---------------------------------------------------------------- small helpers


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rnd(x, n=4):
    if x is None:
        return None
    try:
        if isinstance(x, float) and math.isnan(x):
            return None
    except TypeError:
        return x
    return round(float(x), n)


def pct(xs, q):
    """Same percentile rule as commentary/realtime._pct (lower element, no interpolation)."""
    xs = sorted(xs)
    return round(xs[int(q * (len(xs) - 1))], 3) if xs else None


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def nanmean(xs):
    v = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(v)) if v else None


# ---------------------------------------------------------------- bootstrap (race clusters)


def boot_macro(vals, reps=BOOT_REPS, seed=0):
    """Macro mean over races and its 95% race-cluster bootstrap CI (races with no value left out)."""
    v = np.asarray([x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    if not len(v):
        return {"value": None, "ci95": [None, None], "n_races": 0}
    idx = np.random.default_rng(seed).integers(0, len(v), size=(reps, len(v)))
    m = v[idx].mean(1)
    return {"value": rnd(v.mean()), "ci95": [rnd(np.quantile(m, 0.025)), rnd(np.quantile(m, 0.975))],
            "n_races": int(len(v))}


def boot_ratio(num, den, reps=BOOT_REPS, seed=0):
    """Pooled ratio sum(num) / sum(den) with a race-cluster bootstrap CI (resamples with den 0 dropped)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if not len(den) or den.sum() == 0:
        return {"value": None, "num": int(num.sum()) if len(num) else 0, "den": 0, "ci95": [None, None]}
    idx = np.random.default_rng(seed).integers(0, len(den), size=(reps, len(den)))
    s, d = num[idx].sum(1), den[idx].sum(1)
    r = s[d > 0] / d[d > 0]
    return {"value": rnd(num.sum() / den.sum()), "num": rnd(num.sum()), "den": rnd(den.sum()),
            "ci95": [rnd(np.quantile(r, 0.025)), rnd(np.quantile(r, 0.975))]}


def boot_pooled(groups, stat, reps=BOOT_REPS, seed=0):
    """stat over the pooled values of all races, CI by resampling races. groups: list of per-race value lists."""
    groups = [np.asarray(g, float) for g in groups]
    allv = np.concatenate(groups) if groups else np.array([])
    if not len(allv):
        return {"value": None, "n": 0, "ci95": [None, None]}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        pick = rng.integers(0, len(groups), size=len(groups))
        v = np.concatenate([groups[i] for i in pick])
        if len(v):
            out.append(stat(v))
    return {"value": rnd(stat(allv)), "n": int(len(allv)),
            "ci95": [rnd(np.quantile(out, 0.025)), rnd(np.quantile(out, 0.975))]}


# ---------------------------------------------------------------- races


RACE_SOURCE = {}


def load_eval_truth(proc=PROC, release=ROOT / "data/release/onair-v1"):
    """(race_key -> truth.RaceTruth, eval race keys). The eval split comes from the frozen release (src/dataset.py
    load_races("eval")) when it exists; its labels must equal truth.py's (checkpoints, orders, times, start offsets,
    abreast groups), which supplies the tie groups. Without a release: every aligned race, 1-20261108-03 excluded."""
    from truth import parse_groups
    truth = load_truth(Path(proc))
    if not (Path(release) / "manifest.json").is_file():
        RACE_SOURCE.update(source=f"{rel(proc)} (no release found)", manifest_sha256=None)
        return truth, sorted(k for k, rt in truth.items() if not rt.excluded and rt.checkpoints
                             and rt.start_offset_s is not None and rt.video_id)
    sys.path.insert(0, str(ROOT / "src"))
    from dataset import load_races
    bad = []
    races = load_races("eval", release)
    for r in races:
        rt = truth.get(r.race_key)
        sc = r.scored_checkpoints
        if rt is None or rt.excluded or [c.name for c in sc] != [c.name for c in rt.checkpoints] \
                or r.start_offset_s != rt.start_offset_s or r.video_id != rt.video_id:
            bad.append(r.race_key)
            continue
        for a, b in zip(sc, rt.checkpoints):
            s = r.order_string(a.name)
            if list(a.order) != b.order or a.t_race_first != b.t_race or \
                    (s and b.group_source == "order_string" and parse_groups(s) != b.groups):
                bad.append(f"{r.race_key} {a.name}")
    if bad:
        raise SystemExit(f"release labels differ from {proc}: {bad[:10]}")
    RACE_SOURCE.update(source=f"{rel(release)} via src/dataset.py load_races('eval'); labels checked against "
                              f"{rel(proc)}",
                       manifest_sha256=sha256(Path(release) / "manifest.json"))
    return truth, sorted(r.race_key for r in races)


def race_window(rt):
    return rt.start_offset_s - W_PRE, rt.start_offset_s + rt.win_time + W_POST


def cp_video(rt, cp):
    return rt.start_offset_s + cp.t_race


# ---------------------------------------------------------------- claims


def window_flags(pred, verdict, t_race, rt):
    """score.py's in-race window (0 <= t_race <= winner + 2 s), post-finish order gate and headline set."""
    ok = t_race is not None and rt is not None and bool(rt.checkpoints)
    in_win = bool(ok and 0 <= t_race <= rt.win_time + IN_RACE_PAD)
    pfo = bool(pred in ORDER_PREDS and ok and t_race >= rt.win_time - EPS)
    head = ""
    if in_win and verdict != EXC:
        head = "order" if pred in ORDER_PREDS and not pfo else "finish" if pred in FINISH_PREDS else ""
    return in_win, pfo, head


def set_content_time(c, b, rt):
    """Content time b of a claim (end of the newest frame its line could see; the human: b = e) and the headline
    flags on b (spec v1.2: W_r applies to b, not to the emission time)."""
    c["_b"] = b
    t = b - rt.start_offset_s if rt is not None and rt.start_offset_s is not None else None
    c["_in_win_b"], c["_pfo_b"], c["_head_b"] = window_flags(c.get("predicate"), c["_v"], t, rt)


def prepare_claims(claims, truth):
    """score.py's view of each claim: switch rule, v0 verdict (lag 3 / lead 1), in-race window, post-finish order gate,
    headline set (order / finish) on the emission time (_head, the pass-through) and on the content time (_head_b;
    b = e until a line gives t_chunk_end)."""
    out = []
    for c in apply_switch_rule(claims, truth):
        rt = truth.get(c["race_key"])
        if c.get("t_video") is None:
            continue
        v = judge_checkpoint(c, rt, LAG_MAX, LEAD_MAX)
        t_race = float(c["t_video"]) - rt.start_offset_s if rt is not None and rt.start_offset_s is not None else None
        in_win, pfo, head = window_flags(c.get("predicate"), v["verdict"], t_race, rt)
        c2 = {**c, "_e": float(c["t_video"]), "_v": v["verdict"], "_reason": v["reason"], "_cp": v["checkpoint"],
              "_t_race": t_race, "_in_win": in_win, "_pfo": pfo, "_head": head}
        set_content_time(c2, c2["_e"], rt)
        out.append(c2)
    return out


def prec_counts(cs):
    s = sum(c["_v"] == SUP for c in cs)
    k = sum(c["_v"] == CON for c in cs)
    return {"supported": s, "verifiable": s + k, "precision": rnd(s / (s + k)) if s + k else None}


def passthrough_premature(cs, truth):
    """score.premature_finish_calls on the same claims (same function as the headline)."""
    df = pd.DataFrame([{"predicate_orig": c["_predicate_orig"], "v0_reason": c["_reason"], "race_key": c["race_key"],
                        "t_video": c["_e"], "hedge": c.get("hedge", ""),
                        "subject": " ".join(map(str, _ints(c.get("subject")))), "k": c.get("k")} for c in cs],
                      columns=["predicate_orig", "v0_reason", "race_key", "t_video", "hedge", "subject", "k"])
    return premature_finish_calls(df, truth)


# ---------------------------------------------------------------- group 1 + TTM


def fact_hits(facts, cs, rt):
    """Per fact: first timely correct mention (W = 5 s primary, sensitivities), decayed credit, assertive-only,
    judge-gated, finish facts opened to a_f - 3 s, premature count. cs: prepared claims of one source and race
    (claims of every emitted line, whatever its kind). Scope: content time b in W_r; the emission time e only has to
    fall in the credit window, so a line about in-race frames may be emitted up to a_f + W (spec v1.2)."""
    lo_r, hi_r = race_window(rt)
    rows = []
    for f in facts:
        m = sorted([c for c in cs if lo_r - EPS <= c["_b"] <= hi_r + EPS and matches(f, c)], key=lambda c: c["_e"])

        def first(w, pred=lambda c: True, lead=CIR_LEAD):
            return next((c for c in m if f.a_f - lead - EPS <= c["_e"] <= f.a_f + w + EPS and pred(c)), None)

        c5 = first(CIR_W)
        ct = first(TCR_W)
        cp = f.matcher.get("checkpoint")
        gate = lambda c: c["_v"] == SUP and (c.get("predicate") in FINISH_PREDS or cp is None or c["_cp"] == cp)
        cg = first(CIR_W, gate)
        r = {"race_key": f.race_key, "fact_id": f.fact_id, "type": f.type, "a_f": f.a_f,
             "uttered": c5 is not None, "e_first": None if c5 is None else c5["_e"],
             "ttm": None if c5 is None else round(c5["_e"] - f.a_f, 3),
             "first_claim_id": None if c5 is None else c5.get("claim_id"),
             "first_hedge": None if c5 is None else c5.get("hedge"),
             "uttered_assertive": first(CIR_W, lambda c: c.get("hedge") == "assertive") is not None,
             "uttered_v0_gated": cg is not None,
             "uttered_finish_early": first(CIR_W, lead=FINISH_EARLY_LEAD if f.matcher.get("finish") else CIR_LEAD)
             is not None,
             "tcr_credit": 0.0 if ct is None else round(2 ** (-max(0.0, ct["_e"] - f.a_f) / TCR_H), 6),
             "n_mentions_in_window": sum(f.a_f - CIR_LEAD - EPS <= c["_e"] <= f.a_f + CIR_W + EPS for c in m),
             # premature finish calls only: an earlier "X leads" is a statement about an earlier moment
             "n_premature": sum(c["_e"] < f.a_f - CIR_LEAD - EPS and c.get("predicate") in FINISH_PREDS for c in m)}
        for w in CIR_W_SENS:
            r[f"uttered_w{w:g}"] = first(w) is not None
        rows.append(r)
    return rows


def classify_lines(lines, cs, facts, rt):
    """Per line in W_r: (class, non_checkable). class = the line's kind when a system marked it fallback / colour,
    else 'confirmed' (a claim is a timely correct mention of a fact) or 'neither'. non_checkable = no checkable
    claim (order / trend / finish predicate, not excluded), the style statistic of group 4."""
    lo_r, hi_r = race_window(rt)
    out = []
    for i, ln in enumerate(lines):
        if not (lo_r - EPS <= ln["_b"] <= hi_r + EPS):  # content time in W_r (spec v1.2)
            continue
        lc = [c for c in cs if c.get("_line") == i]
        non_checkable = not any(c.get("predicate") in CHECKABLE and c["_v"] != EXC for c in lc)
        if ln.get("kind") in MARKED_KINDS:
            out.append((ln["kind"], non_checkable))
            continue
        timely = any(f.a_f - CIR_LEAD - EPS <= c["_e"] <= f.a_f + CIR_W + EPS and matches(f, c)
                     for c in lc for f in facts)
        out.append(("confirmed" if timely else "neither", non_checkable))
    return out


# ---------------------------------------------------------------- CIU (amendment v1.3)


def has_gate(row):
    """A step carries gate meta: meta.order_abstain (bool) or B4's meta.verifier.outcome."""
    meta = row.get("meta") or {}
    return isinstance(meta.get("order_abstain"), bool) or bool((meta.get("verifier") or {}).get("outcome"))


def step_state(row, chunks_with_lines, mapping=None):
    """One logged step: 'silent' (logged silent; a GPU turn row with empty "text"; else no emitted line of its chunk
    for rows without either field), else for
    a gated source 'abstain' / 'order' / None (gate meta missing: refused by the caller), for a prompt-driven source
    (mapping None) 'written'. mapping 'order_abstain': meta.order_abstain true|false. mapping 'b4'
    (systems/verifier_gated.py): pass / retried_pass -> order; fallback -> abstain when it emitted an inventory line
    (meta.verifier.fallback_source 'inventory:...'), order when it emitted the state order template ('state_template');
    outcome silent -> silent; a colour-policy step (meta.action colour, no verifier verdict) -> abstain."""
    meta = row.get("meta") or {}
    if "silent" in row:
        silent = row["silent"] is True
    elif "text" in row:  # GPU turn rows (gpu_baselines/core.py): "text" = spoken words, "" = silent turn
        silent = not str(row.get("text") or "").strip()
    else:
        silent = row.get("k") not in chunks_with_lines
    if silent:
        return "silent"
    if mapping is None:
        return "written"
    if mapping == "order_abstain":
        v = meta.get("order_abstain")
        return None if not isinstance(v, bool) else "abstain" if v else "order"
    ver = meta.get("verifier") or {}
    out = ver.get("outcome")
    if out == "silent":
        return "silent"
    if out in B4_OUTCOME:
        return B4_OUTCOME[out]
    if out == "fallback":
        src = str(ver.get("fallback_source") or "")
        return "abstain" if src.startswith("inventory") else "order" if src == "state_template" else None
    return "abstain" if out is None and meta.get("action") == "colour" else None


def source_mechanism(src, steps_by_race, races_with_lines, declared):
    """('prompt' | 'gated', gate mapping or None) of one source, declared rather than inferred: the step rows'
    'system' field (GATED_SYSTEMS) or --gated. Refuses a gated source without logged steps for a race with lines, and
    gate meta on a source that is not declared gated."""
    systems = {r.get("system") for rows in steps_by_race.values() for r in rows}
    if src.startswith("sys:"):  # run.py sys line sources are 'sys:<system>:<model>:<input>' (write_sys_step)
        systems.add(src.split(":")[1])
    maps = {GATED_SYSTEMS[x] for x in systems if x in GATED_SYSTEMS}
    if len(maps) > 1:
        raise SystemExit(f"{src}: steps of several gated systems {sorted(systems)}")
    mapping = maps.pop() if maps else "order_abstain" if declared else None
    if mapping is None:
        if any(has_gate(r) for rows in steps_by_race.values() for r in rows):
            raise SystemExit(f"{src}: gate meta in its steps but the source is not declared gated (--gated)")
        return "prompt", None
    missing = [rk for rk in races_with_lines if not steps_by_race.get(rk)]
    if missing:
        raise SystemExit(f"{src}: declared gated ({mapping}) but no calls file for {missing[:5]}")
    return "gated", mapping


def top3_conf(row):
    """Top-3 confidence of a stream row: row top3_conf, else min identity conf of the first three boxes (unidentified
    box 0, no conf recorded 1)."""
    if row.get("top3_conf") is not None:
        return float(row["top3_conf"])
    conf = {u.get("saddle_no"): u.get("conf") for u in row.get("units") or [] if u.get("saddle_no") is not None}
    front = list(row.get("order") or [])[:3]
    if len(front) < 3:
        return 0.0
    return min(0.0 if n is None else 1.0 if conf.get(n) is None else float(conf[n]) for n in front)


def ambiguity_windows(rows, threshold, lo, hi):
    """[(a, b)]: contiguous rows with top-3 confidence <= threshold, from the first row's availability to the next
    row's (the last row: to hi), clipped to [lo, hi]."""
    rows = sorted(rows, key=lambda r: r["_avail"])
    out = []
    for i, r in enumerate(rows):
        if top3_conf(r) > threshold:
            continue
        a, b = max(lo, r["_avail"]), min(hi, rows[i + 1]["_avail"] if i + 1 < len(rows) else hi)
        if b <= a:
            continue
        if out and abs(out[-1][1] - a) < EPS:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


CIU_KEYS = ("ciu", "ciu_n_units", "ciu_n_units_correct", "cf_correct", "cf_wrong", "cf_unconfirmed", "cf_precision",
            "cf_correct_units", "cf_wrong_units", "cf_precision_units", "cf_distinct_correct", "cf_distinct_per_min",
            "cf_repeat_correct", "cfo_lines", "cfo_correct", "cfo_wrong", "cfo_unconfirmed",
            "cf_rel_num", "cf_rel_den", "cf_relevance", "interp_units", "interp_share", "silence_steps",
            "silence_n_steps", "silence_share", "amb_n_windows", "amb_correct_fact", "amb_wrong_order", "amb_silence",
            "amb_share_correct_fact", "amb_share_wrong_order", "amb_share_silence")


def ciu_race(rt, lines, cs, sheet, matcher, mech, steps, windows, human=False, mapping=None, lines_all=None):
    """Per-race CIU columns and the fact mentions (audit rows) of one source (INTERPRETATIONS, v1.3). lines_all: the
    human's caption lines over the whole caption (outside-W_r count only); for other sources the lines themselves."""
    lo_r, hi_r = race_window(rt)
    row = {"ciu_mechanism": mech, "ciu_sheet": sheet is not None, **dict.fromkeys(CIU_KEYS)}
    chunks = {ln.get("chunk") for ln in lines}
    tab = None
    if steps is not None:
        tab = {r["k"]: (float(r["t_chunk_end"]), step_state(r, chunks, mapping if mech == "gated" else None))
               for r in steps}
        sc = [st for t, st in tab.values() if lo_r - EPS <= t <= hi_r + EPS]
        row.update(silence_n_steps=len(sc), silence_steps=sum(st == "silent" for st in sc),
                   silence_share=sum(st == "silent" for st in sc) / len(sc) if sc else None)
    if sheet is None:
        return row, []
    by_line = {}
    starts = [ln["_e"] for ln in lines]
    for c in cs:
        if human:  # the CIU path's own human caption lines (same rule as eval_source; group-1 lines untouched)
            ok = starts and starts[0] - EPS <= c["_e"] <= hi_r + EPS
            li = bisect.bisect_right(starts, c["_e"] + EPS) - 1 if ok else None
        else:
            li = c.get("_line")
        if li is not None:
            by_line.setdefault(li, []).append(c)
    scope = [i for i, ln in enumerate(lines) if lo_r - EPS <= ln["_b"] <= hi_r + EPS]
    units, line_ms, mrows = [], {}, []
    for i in scope:
        ln = lines[i]
        if mech == "gated":
            if tab is None or ln.get("chunk") not in tab:
                raise SystemExit(f"{rt.race_key}: line at {ln['_e']} has no logged step (chunk {ln.get('chunk')})")
            st = tab[ln["chunk"]][1]
            if st is None:
                raise SystemExit(f"{rt.race_key}: step {ln['chunk']} has no {mapping} gate meta (order_abstain / "
                                 "verifier outcome and fallback_source)")
            unit = st == "abstain"
        else:
            unit = not any(c.get("predicate") in UNIT_PREDS for c in by_line.get(i, []))
        text = (ln.get("raw") if human else ln.get("text")) or ""
        ms = matcher.mentions(rt.race_key, text, sheet)
        line_ms[i] = ms
        if unit:
            units.append(i)
        for m in ms:
            mrows.append({"race_key": rt.race_key, "line": i, "e": ln["_e"], "b": ln["_b"], "unit": unit,
                          "in_wr": True, "fact": m.get("sheet_key") or m["key"],
                          **{k: m[k] for k in ("key", "fact_id", "subject", "number", "field", "verdict", "rule")},
                          "said": json.dumps(m["said"], ensure_ascii=False, sort_keys=True),
                          "sheet": json.dumps(m["sheet"], ensure_ascii=False, sort_keys=True),
                          "span_c0": m["span"][0], "span_c1": m["span"][1],
                          "span_text": None if human else text[m["span"][0]:m["span"][1]]})  # no caption text
    allm = [m for i in scope for m in line_ms[i]]
    um = [m for i in units for m in line_ms[i]]
    cnt = lambda ms, v: sum(m["verdict"] == v for m in ms)
    nu, nuc = len(units), sum(any(m["verdict"] == "correct" for m in line_ms[i]) for i in units)
    co, wr, cu, wu = cnt(allm, "correct"), cnt(allm, "wrong"), cnt(um, "correct"), cnt(um, "wrong")
    rel_num = rel_den = 0
    for i in scope:
        e = lines[i]["_e"]
        cps = [c for c in rt.checkpoints if e - LAG_MAX - EPS <= cp_video(rt, c) <= e + LEAD_MAX + EPS]
        if not cps:
            continue
        cp = min(cps, key=lambda c: abs(cp_video(rt, c) - e))
        sp = spans(cp.groups)
        for m in line_ms[i]:
            if m["verdict"] == "correct" and m["subject"] != "race":
                rel_den += 1
                rel_num += m["number"] in sp and sp[m["number"]][0] <= 3
    interp = sum(bool(CF.interpretation((lines[i].get("raw") if human else lines[i].get("text")) or ""))
                 for i in units)
    seen, repeats = set(), 0  # fact identity = the sheet's key ('said at most once' is descriptive)
    for i in sorted(scope, key=lambda i: lines[i]["_e"]):
        for m in line_ms[i]:
            if m["verdict"] == "correct":
                fid = m.get("sheet_key") or m["key"]
                repeats += fid in seen
                seen.add(fid)
    distinct = len(seen)
    row.update(ciu=nuc / nu if nu else None, ciu_n_units=nu, ciu_n_units_correct=nuc, cf_correct=co, cf_wrong=wr,
               cf_unconfirmed=cnt(allm, "unconfirmed"), cf_precision=co / (co + wr) if co + wr else None,
               cf_correct_units=cu, cf_wrong_units=wu, cf_precision_units=cu / (cu + wu) if cu + wu else None,
               cf_distinct_correct=distinct, cf_distinct_per_min=distinct / ((hi_r - lo_r) / 60.0),
               cf_repeat_correct=repeats,
               cf_rel_num=rel_num, cf_rel_den=rel_den, cf_relevance=rel_num / rel_den if rel_den else None,
               interp_units=interp, interp_share=interp / nu if nu else None)
    out_lines = [ln for ln in (lines_all if human else lines) if not lo_r - EPS <= ln["_b"] <= hi_r + EPS]
    om = []
    for ln in out_lines:  # descriptive only: facts said outside W_r (not scored)
        for m in matcher.mentions(rt.race_key, (ln.get("raw") if human else ln.get("text")) or "", sheet):
            om.append(m)
            mrows.append({"race_key": rt.race_key, "line": None, "e": ln["_e"], "b": ln["_b"], "unit": None,
                          "in_wr": False, "fact": m.get("sheet_key") or m["key"],
                          **{k: m[k] for k in ("key", "fact_id", "subject", "number", "field", "verdict", "rule")},
                          "said": json.dumps(m["said"], ensure_ascii=False, sort_keys=True),
                          "sheet": json.dumps(m["sheet"], ensure_ascii=False, sort_keys=True),
                          "span_c0": m["span"][0], "span_c1": m["span"][1],
                          "span_text": None if human else (ln.get("text") or "")[m["span"][0]:m["span"][1]]})
    row.update(cfo_lines=len(out_lines), cfo_correct=cnt(om, "correct"), cfo_wrong=cnt(om, "wrong"),
               cfo_unconfirmed=cnt(om, "unconfirmed"))
    if windows is not None:
        n_cf = n_wo = n_si = 0
        for a, b in windows:
            inw = [i for i in scope if a - EPS <= lines[i]["_b"] < b - EPS]
            n_si += not inw
            n_cf += any(m["verdict"] == "correct" for i in inw for m in line_ms[i])
            n_wo += any(c["_v"] == CON and c.get("predicate") in UNIT_PREDS and a - EPS <= c["_b"] < b - EPS
                        for c in cs)
        nw = len(windows)
        row.update(amb_n_windows=nw, amb_correct_fact=n_cf, amb_wrong_order=n_wo, amb_silence=n_si,
                   amb_share_correct_fact=n_cf / nw if nw else None, amb_share_wrong_order=n_wo / nw if nw else None,
                   amb_share_silence=n_si / nw if nw else None)
    return row, mrows


def ciu_block(per_race, mrows, mech, reps):
    """Source-level CIU group: macro CIU over races with a value (n/a races listed with counts), pooled ratios with
    race-cluster bootstrap CIs. mech: (prompt | gated, gate mapping or None)."""
    mech, mapping = mech
    col = lambda k: [r.get(k) for r in per_race]
    s = lambda k: [r.get(k) or 0 for r in per_race]
    den = [a + b for a, b in zip(s("cf_correct"), s("cf_wrong"))]
    den_u = [a + b for a, b in zip(s("cf_correct_units"), s("cf_wrong_units"))]
    blk = {"mechanism": mech, "gate_mapping": mapping, "ciu": boot_macro(col("ciu"), reps),
           "ciu_pooled": boot_ratio(s("ciu_n_units_correct"), s("ciu_n_units"), reps),
           "n_units": sum(s("ciu_n_units")), "n_units_with_correct": sum(s("ciu_n_units_correct")),
           "races_na": {r["race_key"]: {"n_units": r["ciu_n_units"], "has_lines": r["has_lines"],
                                        "reason": "no sheet" if not r["ciu_sheet"] else "no order-abstain unit"}
                        for r in per_race if r.get("ciu") is None},
           "cf_precision": boot_ratio(s("cf_correct"), den, reps), "cf_precision_macro": boot_macro(col("cf_precision"),
                                                                                                    reps),
           "cf_precision_units": boot_ratio(s("cf_correct_units"), den_u, reps),
           "counts": {v: sum(s(f"cf_{v}")) for v in ("correct", "wrong", "unconfirmed")},
           "repeat_correct_mentions": sum(s("cf_repeat_correct")),
           "outside_wr": {"n_lines": sum(s("cfo_lines")), **{v: sum(s(f"cfo_{v}")) for v in ("correct", "wrong",
                                                                                                "unconfirmed")},
                          "note": "descriptive, not scored: mentions in lines with content time outside W_r (the "
                                  "human: caption lines over the whole caption)"},
           "distinct_correct_per_min": boot_macro(col("cf_distinct_per_min"), reps),
           "relevance": boot_ratio(s("cf_rel_num"), s("cf_rel_den"), reps),
           "unconfirmed_per_race": boot_macro(col("cf_unconfirmed"), reps),
           "interpretation_share": boot_ratio(s("interp_units"), s("ciu_n_units"), reps),
           "silence_share": boot_macro(col("silence_share"), reps),
           "silence_share_pooled": boot_ratio(s("silence_steps"), s("silence_n_steps"), reps),
           "by_field": {f: {v: sum(m["field"] == f and m["verdict"] == v and m["in_wr"] for m in mrows)
                            for v in ("correct", "wrong", "unconfirmed")}
                        for f in sorted({m["field"] for m in mrows if m["in_wr"]})},
           "note": "CIU compares behaviour at each system's own operating point: read it with TOR, P_assert and the "
                   "silence share (amendment v1.3)"}
    if any(r.get("amb_n_windows") is not None for r in per_race):
        nw = s("amb_n_windows")
        blk["ambiguity"] = {"n_windows": sum(nw), "n_races_with_stream": sum(r.get("amb_n_windows") is not None
                                                                            for r in per_race),
                            **{k: boot_ratio(s(f"amb_{k}"), nw, reps) for k in ("correct_fact", "wrong_order",
                                                                                 "silence")}}
    else:
        blk["ambiguity"] = "n/a: no shared order stream given"
    return blk


# ---------------------------------------------------------------- order scoring (3a / 3b)


def _tau(a, b):
    """rankeval._tau: scipy kendalltau variant b, 0 when either side is constant or NaN."""
    from scipy.stats import kendalltau
    if len(set(b)) < 2 or len(set(a)) < 2:
        return 0.0
    t = kendalltau(a, b, variant="b")[0]
    return 0.0 if np.isnan(t) else float(t)


def fagin(named, groups, p=FAGIN_P):
    """Normalised Fagin distance 1 - 2 K^(p) / C(n, 2) of a partial list (front first) vs the official order with
    abreast groups (Fagin, Kumar, Sivakumar 2003, section 3.1; tie handling in INTERPRETATIONS). Returns (value, K)."""
    g = {r: gi for gi, grp in enumerate(groups) for r in grp}
    dom = sorted(g)
    n = len(dom)
    if n < 2:
        return None, None
    pos = {}
    for s in named:
        if s in g and s not in pos:
            pos[s] = len(pos)
    k = 0.0
    for a in range(n):
        for b in range(a + 1, n):
            i, j = dom[a], dom[b]
            pi, pj = i in pos, j in pos
            if pi and pj:
                k += (pos[i] - pos[j]) * (g[i] - g[j]) < 0
            elif pi or pj:
                x, y = (i, j) if pi else (j, i)  # x named, so x is stated ahead of y
                k += g[y] < g[x]
            else:
                k += p
    return 1 - 2 * k / (n * (n - 1) / 2), k


def fagin_stated(stated, groups, p=FAGIN_P):
    """Fagin-style distance for heard order: stated = {runner: stated position}. Two stated runners cost 1 when their
    stated positions and the official order disagree (0 when officially abreast; a stated tie costs p unless they are
    abreast). A stated runner x at position k vs an unstated y costs 1 iff (y's first possible official rank < k)
    differs from (y officially strictly ahead of x), 0 when x and y are abreast; two unstated runners cost p.
    Returns (1 - 2 K / C(n, 2), K)."""
    g = {r: gi for gi, grp in enumerate(groups) for r in grp}
    sp = spans(groups)
    dom = sorted(g)
    n = len(dom)
    if n < 2:
        return None, None
    st = {r: k for r, k in stated.items() if r in g}
    k_sum = 0.0
    for a in range(n):
        for b in range(a + 1, n):
            i, j = dom[a], dom[b]
            if i in st and j in st:
                if st[i] == st[j]:
                    k_sum += 0.0 if g[i] == g[j] else p
                else:
                    k_sum += (st[i] - st[j]) * (g[i] - g[j]) < 0
            elif i in st or j in st:
                x, y = (i, j) if i in st else (j, i)
                if g[x] != g[y]:
                    k_sum += (sp[y][0] < st[x]) != (g[y] < g[x])
            else:
                k_sum += p
    return 1 - 2 * k_sum / (n * (n - 1) / 2), k_sum


def ordered_top3(pred_ids, groups):
    n = sum(len(x) for x in groups)
    m = min(3, n)
    sp = spans(groups)
    head = list(pred_ids[:m])
    if len(head) < m or any(s is None or s not in sp for s in head) or len(set(head)) < m:
        return False
    return all(sp[s][0] <= i + 1 <= sp[s][1] for i, s in enumerate(head))


def score_state(pred_ids, official, groups=None):
    """rankeval.score_frame (same semantics; parity-tested) plus coverage, Fagin K^(1/2), full-state tau-b and the
    ordered top-3. pred_ids: saddle numbers front to back, None for an unidentified unit."""
    official = [int(s) for s in official]
    n = len(pred_ids)
    pos = {}
    for i, s in enumerate(pred_ids):
        if s is not None and s not in pos:
            pos[s] = i
    pred_rank = [pos.get(s, n) for s in official]
    m = {"n_units": n, "n_ranked": len(official), "n_identified": sum(s is not None for s in pred_ids),
         "n_ranked_found": sum(s in pos for s in official),
         "top1": bool(n and pred_ids[0] == official[0]),
         "top3": len({s for s in pred_ids[:3] if s is not None} & set(official[:3])) / 3,
         "tau_b": _tau(list(range(len(official))), pred_rank)}
    if groups:
        grank = {s: gi for gi, g in enumerate(groups) for s in g}
        orank = [grank.get(s, len(groups)) for s in official]
        m["tie_top1"] = bool(n and pred_ids[0] is not None and grank.get(pred_ids[0], 99) == 0)
        top3_ext = {s for s in official if grank.get(s, 99) <= grank.get(official[min(2, len(official) - 1)], 99)}
        m["tie_top3"] = min(1.0, len({s for s in pred_ids[:3] if s is not None} & top3_ext) / 3)
        m["tie_tau_b"] = _tau(orank, pred_rank)
    else:
        m["tie_top1"], m["tie_top3"], m["tie_tau_b"] = m["top1"], m["top3"], m["tau_b"]
    g = groups or [[s] for s in official]
    named = [s for s in dict.fromkeys(pred_ids) if s is not None and s in set(official)]
    m["coverage"] = len(named) / len(official) if official else None
    m["fagin"], m["fagin_k"] = fagin(named, g)
    m["full_state"] = bool(official) and len(named) == len(official)
    m["tau_b_full"] = m["tie_tau_b"] if m["full_state"] else None
    m["top3_ordered"] = ordered_top3(pred_ids, g)
    return m


def pick_state(rows, target, d):
    """Last state available at or before target + d (realtime_stream.pick_rows asof_D); ties: later row."""
    ok = [(r["_avail"], i) for i, r in enumerate(rows) if r["_avail"] <= target + d + EPS]
    return rows[max(ok)[1]] if ok else None


LINE_CLASSES = ("confirmed", "fallback", "colour", "neither")
STATE_KEYS = ["top1", "top3", "top3_ordered", "tau_b", "tau_b_legacy", "fagin", "coverage", "top1_strict",
              "top3_strict_set", "tau_b_legacy_strict"]


def state_rows(rt, rows):
    out = []
    for cp in rt.checkpoints:
        t = cp_video(rt, cp)
        for d in STATE_DELAYS:
            r = pick_state(rows, t, d)
            pred = list(r["order"]) if r else []
            m = score_state(pred, cp.order, cp.groups)
            out.append({"race_key": rt.race_key, "checkpoint": cp.name, "delay_s": d, "t_target": round(t, 3),
                        "has_state": r is not None, "state_t_available": None if r is None else rnd(r["_avail"], 3),
                        "top1": float(m["tie_top1"]), "top3": m["tie_top3"], "top3_ordered": float(m["top3_ordered"]),
                        "tau_b": m["tau_b_full"], "tau_b_legacy": m["tie_tau_b"], "fagin": m["fagin"],
                        "coverage": m["coverage"], "top1_strict": float(m["top1"]), "top3_strict_set": m["top3"],
                        "tau_b_legacy_strict": m["tau_b"], "full_state": m["full_state"],
                        "pred": " ".join("?" if x is None else str(x) for x in pred)})
    return out


def heard_rows(rt, cs):
    """3b per checkpoint from the claims matched to it (all hedges: what a listener heard). Order claims: judge.py's
    checkpoint. Finish claims at FIN: content time b in W_r and e in [t_win - 1, t_win + W] (spec v1.2)."""
    t_win = rt.start_offset_s + rt.win_time
    lo_r, hi_r = race_window(rt)
    out = []
    for cp in rt.checkpoints:
        mc = []
        for c in cs:
            if c["_v"] not in (SUP, CON) or not usable(c):
                continue
            if c.get("predicate") in ORDER_PREDS and c["_cp"] == cp.name:
                mc.append(c)
            elif c.get("predicate") in FINISH_PREDS and cp.name == "FIN" and lo_r - EPS <= c["_b"] <= hi_r + EPS \
                    and t_win - LEAD_MAX - EPS <= c["_e"] <= t_win + CIR_W + EPS:
                mc.append(c)
        mc.sort(key=lambda c: c["_e"])
        stated_ok = {k for c in mc if c["_v"] == SUP for _, k, _ in positions(c)}
        if any(c["_v"] == SUP and leads_set(c) == set(cp.groups[0]) for c in mc):
            stated_ok.add(1)  # "X and Y lead" naming exactly the abreast top group
        n = sum(len(g) for g in cp.groups)
        top = range(1, min(3, n) + 1)
        implied = {}  # runner -> stated position; a later claim replaces earlier statements of its runners/positions
        for c in mc:
            ps = positions(c)
            rs, ks = {s for s, _, _ in ps}, {k for _, k, _ in ps}
            implied = {r: k for r, k in implied.items() if r not in rs and k not in ks}
            implied.update({s: k for s, k, _ in ps})  # a multi-subject rank keeps its subjects tied
        lst = [r for r, _ in sorted(implied.items(), key=lambda x: (x[1], x[0]))]
        fg, _ = fagin_stated(implied, cp.groups)
        ranked = {r for g in cp.groups for r in g}
        out.append({"race_key": rt.race_key, "checkpoint": cp.name, "n_claims": len(mc),
                    "top1": float(1 in stated_ok), "recall3": sum(k in stated_ok for k in top) / len(top),
                    "top1_wrong": float(any(c["_v"] == CON and any(k == 1 for _, k, _ in positions(c)) for c in mc)),
                    "fagin": fg, "coverage": len([r for r in lst if r in ranked]) / n if n else None,
                    "implied": " ".join(f"{r}@{implied[r]}" for r in lst)})
    return out


# ---------------------------------------------------------------- group 4: text


class TextNorm:
    """Lower case, number words as digits, horse mentions (names.py resolver: names, saddle numbers, cap colours) as
    one token horse<saddle no.> per mention. Same tokenizer and resolver as the frozen extractor."""

    def __init__(self, proc=PROC):
        import extract as EX
        import names as N
        self.EX, self.N = EX, N
        self.fields = N.load_fields(Path(proc) / "records/runners.csv")
        self.vids = N.load_video_ids(Path(proc) / "video_index.csv")
        self.common = EX.build_common(self.fields, self.vids)

    def tokens(self, race_key, words):
        toks = self.EX.tokenize(words)
        ms = self.N.Resolver(self.fields[race_key], self.common).find(toks, self.common)
        starts = {}
        for m in ms:
            starts.setdefault(m.i0, m)
        out, i = [], 0
        while i < len(toks):
            if i in starts:
                out.append((toks[i]["t"], f"horse{starts[i].horse}"))
                i = max(starts[i].i1 + 1, i + 1)
                continue
            n = toks[i]["n"]
            if n:
                out.append((toks[i]["t"], NUMS.get(n, n)))
            i += 1
        return out

    def model_lines(self, race_key, lines):
        """Normalised text per line (lines carry distinct t_video; every word gets its line's time)."""
        toks = self.tokens(race_key, self.EX.lines_to_words(lines))
        by_t = {}
        for t, w in toks:
            by_t.setdefault(round(t, 3), []).append(w)
        return [" ".join(by_t.get(round(float(ln["t_video"]), 3), [])) for ln in lines]

    def reference(self, race_key, rt, cap_dir, window=None):
        """Human caption lines in W_r: [{'t', 't_end', 'text', 'n_words', 'raw'}] ('raw' = caption words, for
        the CIU matcher only; never written), plus the raw word count."""
        words = self.N.load_words(self.vids[race_key], cap_dir)
        lo, hi = window or race_window(rt)  # window (-inf, inf): the whole caption (CIU outside-W_r count only)
        raw = sorted((w for w in words if lo - EPS <= float(w["t"]) <= hi + EPS), key=lambda w: float(w["t"]))
        bounds = []
        for j, w in enumerate(raw):
            t = float(w["t"])
            new = (not bounds or t - float(raw[j - 1]["t"]) >= REF_PAUSE - EPS or str(w["w"]).startswith(">>")
                   or t - bounds[-1][0] > REF_MAX + EPS)
            if new:
                bounds.append([t, t, 0, []])
            bounds[-1][1] = t
            bounds[-1][2] += 1
            bounds[-1][3].append(str(w["w"]))
        starts = [b[0] for b in bounds]
        texts = [[] for _ in bounds]
        for t, tok in self.tokens(race_key, words):
            if lo - EPS <= t <= hi + EPS and bounds:
                texts[max(0, bisect.bisect_right(starts, t + EPS) - 1)].append(tok)
        lines = [{"t": b[0], "t_end": b[1], "text": " ".join(x), "n_words": b[2], "raw": " ".join(b[3])}
                 for b, x in zip(bounds, texts)]
        return lines, len(raw)

    def whisper_reference(self, race_key, rt, path):
        """Whisper reference lines overlapping W_r: [{'t' (max(segment start, W_r start)), 't_end', 'text'
        (normalised, every word of the segment), 'n_words'}] and the raw word count; end = min(end, seconds), segments
        with start >= end skipped (README)."""
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        secs = float(d["seconds"])
        lo, hi = race_window(rt)
        segs = []
        for sg in d["segments"]:
            a, b = float(sg["start"]), min(float(sg["end"]), secs)
            if a >= b or b < lo - EPS or a > hi + EPS:
                continue
            segs.append((a, b, str(sg.get("text") or "")))
        words = self.EX.lines_to_words([{"t_video": float(i), "text": x} for i, (_, _, x) in enumerate(segs)])
        by = {}
        for t, w in self.tokens(race_key, words):
            by.setdefault(int(round(t)), []).append(w)
        lines = [{"t": max(a, lo), "t_end": b, "text": " ".join(by.get(i, [])), "n_words": len(x.split())}
                 for i, (a, b, x) in enumerate(segs)]
        return lines, sum(ln["n_words"] for ln in lines)


def whisper_files(eval_keys, truth, root=WHISPER_DIR):
    """race_key -> Whisper transcript file for the eval races it covers (file name R<nn>_<video_id>.json, video_id =
    truth.py's). Refuses a video with two files, a file whose sha256 differs from root/SHA256SUMS, and a file whose
    'audio' path names another video than its file name; refuses as well when root/SHA256SUMS is missing or no eval
    race has a transcript (the team's transcripts are not part of the public repository)."""
    def absent(why):
        return SystemExit(f"group 4 needs the team's Whisper transcripts in {rel(root)}/out/ ({why}); see "
                          "docs/data.md, or score without group 4 with --no-text")
    vid = {rk: truth[rk].video_id for rk in eval_keys}
    by_vid = {}
    for q in sorted((Path(root) / "out").glob("*/*.json")):
        m = re.fullmatch(r"R\d{2}_(.+)\.json", q.name)
        if m:
            by_vid.setdefault(m.group(1), []).append(q)
    if not (Path(root) / "SHA256SUMS").is_file():
        raise absent(f"{rel(root)}/SHA256SUMS is missing")
    sums = {}
    for line in (Path(root) / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2:
            sums[parts[1].strip().lstrip("./")] = parts[0]
    out = {}
    for rk in eval_keys:
        fs = by_vid.get(vid[rk], [])
        if len(fs) > 1:
            raise SystemExit(f"{rk}: several Whisper files for video {vid[rk]}: {fs}")
        if fs:
            relp = str(fs[0].relative_to(root))
            if sums.get(relp) != sha256(fs[0]):
                raise SystemExit(f"{fs[0]}: sha256 differs from {root}/SHA256SUMS")
            audio = Path(str(json.loads(fs[0].read_text(encoding="utf-8")).get("audio") or "")).stem
            if audio != fs[0].stem:
                raise SystemExit(f"{fs[0]}: audio {audio!r} names another video than the file name")
            out[rk] = fs[0]
    if not out:
        raise absent("no eval race has a transcript there")
    return out


def build_embedders(args, cache, texts):
    """(emb, emb2) with vectors for texts. The API only with --embed; the robustness embedder gets what the primary
    left of --embed-budget-usd (built after the primary has spent), so their total spend stays within the budget."""
    if args.embed_fake:
        emb = FakeEmbedder()
        emb.ensure(texts)
        emb2 = FakeEmbedder(FAKE_EMBED_MODEL + ":2") if args.embed_model2 else None
        if emb2:
            emb2.ensure(texts)
        return emb, emb2
    emb = Embedder(args.embed_model, cache, args.embed_cache_seed, args.embed, args.embed_budget_usd)
    emb.ensure(texts)
    emb2 = None
    if args.embed_model2:
        emb2 = Embedder(args.embed_model2, cache, args.embed_cache_seed, args.embed,
                        args.embed_budget_usd - emb.stats["cost_usd"])
        emb2.ensure(texts)
    return emb, emb2


def next_covered(eval_keys, covered):
    """dTRACE floor pairing: each covered eval race -> the next covered eval race (cyclic, eval order)."""
    cov = [rk for rk in eval_keys if rk in covered]
    return {rk: cov[(i + 1) % len(cov)] for i, rk in enumerate(cov)}


class FakeEmbedder:
    """Deterministic hashed bag-of-words vectors (256 dims, sha256 of each token): no network, mock runs and tests
    only; recorded under its own model name so it is never mixed with a real embedder."""

    def __init__(self, model=FAKE_EMBED_MODEL, dim=256):
        self.model, self.dim = model, dim
        self.stats = {"model": model, "fetched": 0, "cached_hits": 0, "missing": 0, "calls": 0, "prompt_tokens": 0,
                      "cost_usd": 0.0, "cost_source": "fake (no API)"}

    def ensure(self, texts):
        self.stats["cached_hits"] += len({t for t in texts if t})

    def get(self, text):
        v = np.zeros(self.dim, np.float32)
        for w in str(text).split():
            v[int(hashlib.sha256(f"{self.model}\n{w}".encode()).hexdigest()[:8], 16) % self.dim] += 1.0
        return v


class Embedder:
    """OpenRouter embeddings with an on-disk cache keyed by sha256(model + text). enabled=False never calls the API
    (cached vectors are still used). Spend is capped by budget_usd (estimate before each call, usage after)."""

    def __init__(self, model, cache_path, seeds=(), enabled=True, budget_usd=0.05, batch=64):
        self.model, self.cache_path, self.enabled, self.budget, self.batch = model, Path(cache_path), enabled, \
            budget_usd, batch
        self.vec, self.stats = {}, {"model": model, "fetched": 0, "cached_hits": 0, "missing": 0, "calls": 0,
                                     "prompt_tokens": 0, "cost_usd": 0.0, "cost_source": None}
        for p in [*seeds, self.cache_path]:
            if Path(p).is_file():
                for r in read_jsonl(p):
                    if r["model"] == model:
                        self.vec[r["key"]] = np.frombuffer(base64.b64decode(r["vec_b64"]), dtype=np.float32)

    def key(self, text):
        return hashlib.sha256(f"{self.model}\n{text}".encode()).hexdigest()

    @staticmethod
    def _api_key(env_file=None):
        """OPENROUTER_API_KEY from the environment, else a KEY=VALUE line of ~/.env when that file exists. Never
        printed."""
        key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if key:
            return key
        path = Path(env_file) if env_file else Path.home() / ".env"
        if path.is_file():
            for line in path.read_text().splitlines():
                if line.startswith("OPENROUTER_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if key:
                        return key
        raise SystemExit("OPENROUTER_API_KEY is not set (environment or ~/.env): --embed needs it; nothing sent")

    def ensure(self, texts):
        import requests
        todo = sorted({t for t in texts if t and self.key(t) not in self.vec})
        self.stats["cached_hits"] += len({t for t in texts if t}) - len(todo)
        if not todo:
            return
        if not self.enabled:
            self.stats["missing"] += len(todo)
            return
        price = EMBED_PRICE.get(self.model)
        if price is None:
            raise SystemExit(f"no price on record for {self.model}; add it to EMBED_PRICE")
        key = self._api_key()
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        for b in range(0, len(todo), self.batch):
            chunk = todo[b:b + self.batch]
            est = sum(len(t) for t in chunk) / 3 * price  # chars / 3 over-estimates tokens
            if self.stats["cost_usd"] + est > self.budget:
                raise SystemExit(f"embedding budget ${self.budget} would be exceeded "
                                 f"(spent {self.stats['cost_usd']:.6f})")
            r = requests.post(EMBED_URL, headers={"Authorization": f"Bearer {key}"},
                              json={"model": self.model, "input": chunk}, timeout=120)
            if r.status_code != 200:
                raise SystemExit(f"embeddings HTTP {r.status_code}: {r.text[:300]}")
            d = r.json()
            usage = d.get("usage") or {}
            self.stats["calls"] += 1
            self.stats["prompt_tokens"] += int(usage.get("prompt_tokens") or usage.get("total_tokens") or 0)
            if usage.get("cost") is not None:
                self.stats["cost_usd"] += float(usage["cost"])
                self.stats["cost_source"] = "usage.cost"
            else:
                self.stats["cost_usd"] += int(usage.get("prompt_tokens") or 0) * price
                self.stats["cost_source"] = "tokens x listed price"
            data = sorted(d["data"], key=lambda x: x["index"])
            if len(data) != len(chunk):
                raise SystemExit(f"embeddings returned {len(data)} vectors for {len(chunk)} inputs")
            with open(self.cache_path, "a", encoding="utf-8") as f:
                for t, e in zip(chunk, data):
                    v = np.asarray(e["embedding"], dtype=np.float32)
                    self.vec[self.key(t)] = v
                    f.write(json.dumps({"key": self.key(t), "model": self.model, "dim": int(v.size),
                                        "vec_b64": base64.b64encode(v.tobytes()).decode()}) + "\n")
            self.stats["fetched"] += len(chunk)

    def get(self, text):
        return self.vec.get(self.key(text))


def cos(a, b):
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if na and nb else 0.0


def trace_match(m_times, r_times):
    """One-to-one matching by start-time proximity: maximise sum exp(-|ds| / 3 s) over pairs with |ds| <= 5 s."""
    from scipy.optimize import linear_sum_assignment
    if not len(m_times) or not len(r_times):
        return []
    ds = np.abs(np.subtract.outer(np.asarray(m_times, float), np.asarray(r_times, float)))
    w = np.where(ds <= TRACE_PRUNE + EPS, np.exp(-ds / TRACE_TAU), 0.0)
    ri, ci = linear_sum_assignment(-w)
    return [(int(i), int(j), float(ds[i, j])) for i, j in zip(ri, ci) if ds[i, j] <= TRACE_PRUNE + EPS]


def trace_score(m_times, r_times, sim):
    """TRACE-style score (2505.11326 App. B): sim(i, j) -> S_ij in [0, 1] or None (no embeddings)."""
    pairs = trace_match(m_times, r_times)
    nm, nr, k = len(m_times), len(r_times), len(pairs)
    p, r = (k / nm if nm else 0.0), (k / nr if nr else 0.0)
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    s_time = float(np.mean([math.exp(-d) for _, _, d in pairs])) if pairs else 0.0
    out = {"n_model": nm, "n_ref": nr, "n_matched": k, "f1_match": f1, "s_time": s_time, "s_sem": None, "trace": None}
    sims = [sim(i, j) for i, j, _ in pairs]
    if pairs and any(s is None for s in sims):
        return out
    s_sem = f1 * float(np.mean(sims)) if pairs else 0.0
    out.update(s_sem=s_sem, trace=math.sqrt(s_sem * s_time) if pairs else 0.0)
    return out


class Lexical:
    def __init__(self):
        import nltk
        from rouge_score import rouge_scorer
        if str(NLTK_DATA) not in nltk.data.path:
            nltk.data.path.insert(0, str(NLTK_DATA))
        from nltk.translate.meteor_score import meteor_score
        import sacrebleu
        self.rouge = rouge_scorer.RougeScorer(["rougeL"])
        self.meteor_fn, self.sacrebleu = meteor_score, sacrebleu

    def rouge_bins(self, m_items, r_items, lo, hi):
        """ROUGE-L F per 10 s bin from lo; bins empty on both sides skipped; mean over scored bins."""
        nb = max(1, math.ceil((hi - lo) / ROUGE_BIN - EPS))
        hyp, ref = [[] for _ in range(nb)], [[] for _ in range(nb)]
        for t, x in m_items:
            if x:
                hyp[min(nb - 1, max(0, int((t - lo) // ROUGE_BIN)))].append(x)
        for t, x in r_items:
            if x:
                ref[min(nb - 1, max(0, int((t - lo) // ROUGE_BIN)))].append(x)
        sc = []
        for h, r in zip(hyp, ref):
            if not h and not r:
                continue
            sc.append(self.rouge.score(" ".join(r), " ".join(h))["rougeL"].fmeasure if h and r else 0.0)
        return float(np.mean(sc)) if sc else None

    def bleu(self, hyp, ref):
        return self.sacrebleu.sentence_bleu(hyp, [ref]).score / 100 if hyp and ref else 0.0

    def meteor(self, hyp, ref):
        return float(self.meteor_fn([ref.split()], hyp.split())) if hyp and ref else 0.0


def text_metrics(m_items, refl, lo, hi, emb, emb2, lex):
    """m_items: [(t, text)] model lines in W_r (times already on this reference's clock); refl: reference lines."""
    m_items = [(t, x) for t, x in m_items if x]
    refl = [r for r in refl if r["text"]]
    mt, rt_ = [t for t, _ in m_items], [r["t"] for r in refl]

    def sim_fn(e):
        def f(i, j):
            if e is None:
                return None
            a, b = e.get(m_items[i][1]), e.get(refl[j]["text"])
            return None if a is None or b is None else (1 + cos(a, b)) / 2
        return f

    out = trace_score(mt, rt_, sim_fn(emb))
    if emb2 is not None:
        out["trace_emb2"] = trace_score(mt, rt_, sim_fn(emb2))["trace"]
    hyp = " ".join(x for _, x in m_items)
    ref = " ".join(r["text"] for r in refl)
    out["rougeL_10s"] = lex.rouge_bins(m_items, [(r["t"], r["text"]) for r in refl], lo, hi)
    out["bleu4"] = lex.bleu(hyp, ref)
    out["meteor"] = lex.meteor(hyp, ref)
    out["_hyp"], out["_ref"] = hyp, ref
    return out


# ---------------------------------------------------------------- group 5: calibration


def _cum_err_expected(conf, y):
    """Expected cumulative errors at each coverage i = 1..n (confidence descending, random order inside ties)."""
    order = np.argsort(-np.asarray(conf, float), kind="stable")
    c, e = np.asarray(conf, float)[order], 1 - np.asarray(y, float)[order]
    out, done, i = np.zeros(len(c)), 0.0, 0
    while i < len(c):
        j = i
        while j + 1 < len(c) and c[j + 1] == c[i]:
            j += 1
        blk = e[i:j + 1].sum()
        m = j - i + 1
        out[i:j + 1] = done + blk * np.arange(1, m + 1) / m
        done += blk
        i = j + 1
    return out


def _calib_core(conf, y, bins=ECE_BINS):
    """Brier, ECE (equal width; the last bin includes 1.0), AURC (expected under ties) and the risk curve."""
    n = len(conf)
    brier = float(np.mean((conf - y) ** 2))
    b = np.minimum((conf * bins).astype(int), bins - 1)
    ece = sum(abs(y[b == i].mean() - conf[b == i].mean()) * (b == i).sum() / n for i in range(bins) if (b == i).any())
    cum = _cum_err_expected(conf, y)
    risk = cum / np.arange(1, n + 1)
    return brier, float(ece), float(risk.mean()), cum, risk, b


def calibration(conf, y, bins=ECE_BINS):
    conf, y = np.asarray(conf, float), np.asarray(y, float)
    n = len(conf)
    if not n:
        return {"n": 0}
    brier, ece, aurc, cum, risk, b = _calib_core(conf, y, bins)
    rel = [{"bin": f"{i / bins:.1f}-{(i + 1) / bins:.1f}", "n": int((b == i).sum()),
            "mean_confidence": rnd(conf[b == i].mean()) if (b == i).any() else None,
            "accuracy": rnd(y[b == i].mean()) if (b == i).any() else None} for i in range(bins)]
    parts = np.array_split(np.argsort(conf, kind="stable"), min(bins, n))
    ace = float(np.mean([abs(y[p].mean() - conf[p].mean()) for p in parts if len(p)]))
    cov = np.arange(1, n + 1)
    opt = float(np.mean(np.maximum(0, cov - int(y.sum())) / cov))
    srt = np.sort(conf)[::-1]
    ends = [i for i in range(n) if i == n - 1 or srt[i + 1] != srt[i]]
    return {"n": n, "accuracy": rnd(y.mean()), "mean_confidence": rnd(conf.mean()), "brier": rnd(brier),
            "ece": rnd(ece), "ace": rnd(ace), "aurc": rnd(aurc), "e_aurc": rnd(aurc - opt),
            "augrc": rnd(float((cum / n).mean())), "reliability": rel,
            "risk_coverage": [[rnd((i + 1) / n), rnd(risk[i])] for i in ends]}


def calibration_block(pairs, gate, reps):
    """pairs: [(race, conf, y)]. Point metrics pooled; race-cluster bootstrap CI for Brier, ECE, AURC."""
    if not pairs:
        return {"n": 0}
    races = sorted({p[0] for p in pairs})
    by = {r: [(c, y) for rr, c, y in pairs if rr == r] for r in races}
    out = calibration([c for _, c, _ in pairs], [y for _, _, y in pairs])
    rng = np.random.default_rng(0)
    acc = {"brier": [], "ece": [], "aurc": []}
    arr = {r: (np.array([c for c, _ in v], float), np.array([y for _, y in v], float)) for r, v in by.items()}
    for _ in range(reps):
        pick = [arr[races[i]] for i in rng.integers(0, len(races), size=len(races))]
        br, ec, au = _calib_core(np.concatenate([p[0] for p in pick]), np.concatenate([p[1] for p in pick]))[:3]
        acc["brier"].append(br)
        acc["ece"].append(ec)
        acc["aurc"].append(au)
    for k, v in acc.items():
        out[f"{k}_ci95"] = [rnd(np.quantile(v, 0.025)), rnd(np.quantile(v, 0.975))]
    if gate is not None:
        kept = [(c, y) for _, c, y in pairs if c >= gate - 1e-12]
        out["gate"] = {"threshold": gate, "coverage": rnd(len(kept) / len(pairs)),
                       "precision": rnd(np.mean([y for _, y in kept])) if kept else None}
    return out


# ---------------------------------------------------------------- inputs


def load_line_files(paths):
    """source -> race -> lines (sorted by t_video); each line keeps its file path."""
    out = {}
    for p in paths:
        for ln in read_jsonl(p):
            ln["_file"] = str(p)
            out.setdefault(ln["source"], {}).setdefault(ln["race_key"], []).append(ln)
    for src in out.values():
        for rk, ls in src.items():
            ls.sort(key=lambda x: float(x["t_video"]))
            ts = [round(float(x["t_video"]), 3) for x in ls]
            if len(set(ts)) != len(ts):
                raise SystemExit(f"duplicate line t_video in {rk}: claims cannot be joined to lines")
            for x in ls:
                x["_e"] = float(x["t_video"])
                x["_b"] = float(x["t_chunk_end"]) if x.get("t_chunk_end") is not None else x["_e"]  # content time
    return out


def original_line_file(line_file, prov):
    """The line file as run.py wrote it: the file itself, or its 'from' path in realtime_analyze provenance."""
    name = Path(line_file).name
    return ROOT / prov[name] if prov and name in prov else Path(line_file)


def find_run_dir(line_file, prov):
    """Original run dir of a line file (the dir of original_line_file)."""
    return original_line_file(line_file, prov).parent


def load_states(src, rk, lines, run_dir):
    """Order states -> (rows with _avail, state source text, stream file or None). Lines with a `state` list are
    available when the line is emitted (state_t_available if given, else e_l). Stream rows (<race>.*stream.jsonl in
    the run dir) must carry t_available; only rows marked `stub` or a stream named stub / oracle fall back to t_video
    (spec v1.2); any other row without t_available is refused."""
    if any("state" in ln for ln in lines):
        # sys lines write the state as {"order": [...], ...} (commentary Line.to_dict); older lines wrote the list
        def order_of(st):
            return st.get("order") if isinstance(st, dict) else st
        return ([{"order": order_of(ln["state"]), "_avail": float(ln.get("state_t_available", ln["t_video"]))}
                 for ln in lines if ln.get("state") is not None and order_of(ln["state"]) is not None],
                "lines.state (available at e_l)", None)
    files = sorted(run_dir.glob(f"{rk}.*stream.jsonl")) if run_dir and run_dir.is_dir() else []
    if len(files) > 1:
        raise SystemExit(f"{src} {rk}: several stream files in {run_dir}: {[f.name for f in files]}")
    if not files:
        return None, None, None
    marked = any(m in files[0].name for m in ("stub", "oracle"))
    rows, n_fb = [r for r in read_jsonl(files[0]) if r.get("race_key", rk) == rk], 0
    for r in rows:
        if r.get("t_available") is not None:
            r["_avail"] = float(r["t_available"])
        elif r.get("stub") or marked:
            r["_avail"], n_fb = float(r["t_video"]), n_fb + 1
        else:
            raise SystemExit(f"{src} {rk}: stream row at t_video {r.get('t_video')} has no t_available ({files[0]})")
    how = (f"stream {files[0].name}: t_available" if not n_fb else
           f"stream {files[0].name}: stub/oracle rows, t_video as availability ({n_fb} of {len(rows)} rows)")
    return rows, how, str(files[0])


def realtime_job(run_dir, job):
    """Realtime block of one job of run.py's metrics.json, matched by job name = the line file's stem (a run dir may
    hold several jobs, e.g. ticker and masked)."""
    f = run_dir / "metrics.json" if run_dir else None
    if not f or not f.is_file():
        return None, None
    jobs = [j for j in json.loads(f.read_text()).get("jobs", []) if j.get("job") == job]
    if len(jobs) != 1 or not jobs[0].get("realtime"):
        return None, str(f)
    keep = ("policy", "chunk_s", "n_calls", "n_flagged", "lag_s", "lag_from_window_start_s", "lag_at_g1f",
            "lag_at_finish", "final_lag_s", "backlog_bounded", "coverage", "latency_s", "history_staleness_s",
            "replay_wall_s")
    return {k: jobs[0]["realtime"].get(k) for k in keep}, str(f)


def resolve_source(name, sources):
    """A source named exactly or by a unique substring (--gated)."""
    if name in sources:
        return name
    hits = [s for s in sources if name in s]
    if len(hits) != 1:
        raise SystemExit(f"--gated {name!r} matches {len(hits)} sources: {hits or sorted(sources)}")
    return hits[0]


def claims_without_lines(prepared, lines_all, races):
    """{source: {race: n claims}} for requested races where a source has claims but no lines."""
    out = {}
    for c in prepared:
        src, rk = c["source"], c["race_key"]
        if rk in races and not lines_all.get(src, {}).get(rk):
            out.setdefault(src, {}).setdefault(rk, 0)
            out[src][rk] += 1
    return out


def run_extractor(line_files, out):
    argv = [sys.executable, "-I", "-B", str(ROOT / "src/claims/extract.py"), "--version", EXTRACTOR_VERSION,
            "--lines", *map(str, line_files), "--out", str(out)]
    r = subprocess.run(argv, capture_output=True, text=True, check=False)
    if r.returncode:
        raise SystemExit(f"extractor failed: {r.stderr[-2000:]}")
    return ["python", *argv[1:]]


def frozen_extractor_check():
    rows = dict(reversed(x.split(None, 1)) for x in FROZEN_EXTRACTOR.read_text().splitlines() if x.strip())
    got = {f: sha256(ROOT / "src/claims" / f) for f in ("extract.py", "names.py")}
    return {"frozen_list": str(FROZEN_EXTRACTOR.relative_to(ROOT)), "sha256": got,
            "match": all(rows.get(f) == h for f, h in got.items())}


# ---------------------------------------------------------------- one source


def eval_source(src, races, lines_by_race, cs_by_race, truth, facts_by_race, states, rt_jobs, refs, ctx):
    args, lex = ctx["args"], ctx["lex"]
    reps = args.boot_reps
    per_race, hits_all, st_all, hd_all = [], [], [], []
    calib = {"order": [], "all_checkable": []}
    lag_lines, rtf, ttm_groups = [], [], []
    p_num, p_den, pb_num, pb_den, h_order, h_finish, all_cs = [], [], [], [], [], [], []
    text_rows, ciu_rows, cc = {}, [], ctx.get("ciu")
    for rk in races:
        rt = truth[rk]
        lo_r, hi_r = race_window(rt)
        lines, cs, facts = lines_by_race.get(rk, []), cs_by_race.get(rk, []), facts_by_race[rk]
        all_cs += cs
        # claims -> lines
        if src == "human_asr":
            starts = [ln["_e"] for ln in lines]  # human caption lines cover W_r only
            for c in cs:
                inside = starts and starts[0] - EPS <= c["_e"] <= hi_r + EPS
                c["_line"] = bisect.bisect_right(starts, c["_e"] + EPS) - 1 if inside else None
        else:
            idx = {round(ln["_e"], 3): i for i, ln in enumerate(lines)}
            for c in cs:
                c["_line"] = idx.get(round(c["_e"], 3))
                c["_kind"] = None if c["_line"] is None else lines[c["_line"]].get("kind")
                set_content_time(c, c["_e"] if c["_line"] is None else lines[c["_line"]]["_b"], rt)
        row = {"source": src, "race_key": rk, "has_lines": bool(lines), "n_lines": len(lines),
               "n_lines_in_wr": sum(lo_r - EPS <= ln["_b"] <= hi_r + EPS for ln in lines),
               "n_claims": len(cs), "n_facts": len(facts), "facts_origin": ctx["facts_origin"].get(rk)}
        # group 1
        hits = fact_hits(facts, cs, rt)
        hits_all += [{"source": src, **h} for h in hits]
        nf = len(facts)
        utt = sum(h["uttered"] for h in hits)
        head = [c for c in cs if c["_head"]]  # pass-through set (emission time, score.py)
        head_b = [c for c in cs if c["_head_b"]]  # same set on the content time (spec v1.2): P_assert_b and U pain
        con_a = sum(c["_v"] == CON and c.get("hedge") == "assertive" for c in head_b)
        con_h = sum(c["_v"] == CON and c.get("hedge") != "assertive" for c in head_b)
        pa = [c for c in head if c.get("hedge") == "assertive"]
        ps, pv = sum(c["_v"] == SUP for c in pa), sum(c["_v"] in (SUP, CON) for c in pa)
        pab = [c for c in head_b if c.get("hedge") == "assertive"]
        psb, pvb = sum(c["_v"] == SUP for c in pab), sum(c["_v"] in (SUP, CON) for c in pab)
        p_num.append(ps)
        p_den.append(pv)
        pb_num.append(psb)
        pb_den.append(pvb)
        tcr = sum(h["tcr_credit"] for h in hits)
        row.update({
            "cir": utt / nf if nf else None,
            **{f"cir_w{w:g}": sum(h[f"uttered_w{w:g}"] for h in hits) / nf if nf else None for w in CIR_W_SENS},
            "cir_assertive": sum(h["uttered_assertive"] for h in hits) / nf if nf else None,
            "cir_v0_gated": sum(h["uttered_v0_gated"] for h in hits) / nf if nf else None,
            "cir_finish_early": sum(h["uttered_finish_early"] for h in hits) / nf if nf else None,
            "tcr": tcr / nf if nf else None,
            "utility": (ALPHA * utt - ALPHA * con_a) / nf if nf else None,
            "utility_tcr": (ALPHA * tcr - ALPHA * con_a) / nf if nf else None,
            "utility_hedged_pain": (ALPHA * utt - ALPHA * (con_a + HEDGED_PAIN * con_h)) / nf if nf else None,
            "n_contradicted_assertive": con_a, "n_contradicted_hedged": con_h,
            "n_contradicted_assertive_emission_window": sum(c["_v"] == CON and c.get("hedge") == "assertive"
                                                            for c in head),
            "p_assert_supported": ps, "p_assert_verifiable": pv, "p_assert": ps / pv if pv else None,
            "p_assert_b_supported": psb, "p_assert_b_verifiable": pvb, "p_assert_b": psb / pvb if pvb else None,
            "n_premature_fact_mentions": sum(h["n_premature"] for h in hits),
            "n_premature_finish_fact_mentions": sum(h["n_premature"] for h in hits if h["type"] == "finish_position"),
            "n_claims_on_fallback_or_colour": sum(c.get("_kind") in MARKED_KINDS for c in cs)})
        row.update({new: row[old] for old, new in TOR_ALIASES.items()})  # v1.3 names, same values
        if cc is not None:  # CIU (amendment v1.3)
            hu = src == "human_asr"
            mech, mapping = cc["mech"][src]
            r_ciu, ms = ciu_race(rt, cc["human_lines"][rk] if hu else lines, cs, cc["sheets"].get(rk), cc["matcher"],
                                 mech, cc["steps"].get(src, {}).get(rk), cc["windows"].get(rk), hu, mapping,
                                 cc["human_lines_all"][rk] if hu else None)
            row.update(r_ciu)
            ciu_rows += [{"source": src, **m} for m in ms]
        h_order.append(prec_counts([c for c in head if c["_head"] == "order"]))
        h_finish.append(prec_counts([c for c in head if c["_head"] == "finish"]))
        cls = classify_lines(lines, cs, facts, rt)
        for k in LINE_CLASSES:
            row[f"lines_{k}"] = sum(x[0] == k for x in cls)
        row["lines_non_checkable"] = sum(x[1] for x in cls)
        row["share_fallback"] = row["lines_fallback"] / len(cls) if cls else None
        row["share_non_checkable"] = row["lines_non_checkable"] / len(cls) if cls else None
        # group 2
        ttm = [h["ttm"] for h in hits if h["uttered"]]
        ttm_groups.append(ttm)
        row["ttm_median"] = float(np.median(ttm)) if ttm else None
        row["miss_rate"] = 1 - utt / nf if nf else None
        in_wr = [ln for ln in lines if ln["_b"] >= lo_r - EPS]
        row["first_line_latency"] = (in_wr[0]["_e"] - rt.start_offset_s) if in_wr else None
        lags = [ln["_e"] - float(ln["t_chunk_end"]) for ln in lines if ln.get("t_chunk_end") is not None]
        lag_lines += lags
        row["emission_lag_p50"] = pct(lags, 0.5)
        rtf += [float(ln["latency_s"]) / (float(ln["t_chunk_end"]) - float(ln["t_chunk_start"])) for ln in lines
                if ln.get("latency_s") is not None and ln.get("t_chunk_start") is not None
                and float(ln["t_chunk_end"]) > float(ln["t_chunk_start"])]
        rj = rt_jobs.get(rk)
        if rj:
            row["rt_lag_p50"] = (rj.get("lag_s") or {}).get("p50")
            row["rt_backlog_bounded"] = rj.get("backlog_bounded")
            row["rt_history_staleness_mean"] = (rj.get("history_staleness_s") or {}).get("mean")
        # group 3a
        st = states.get(rk, [] if states else None)  # a system with a state stream: a race without one is empty
        if st is not None:
            sr = state_rows(rt, st)
            st_all += [{"source": src, **r} for r in sr]
            for k in STATE_KEYS:
                row[f"state_{k}"] = nanmean([r[k] for r in sr if r["delay_s"] == 0.0 and r[k] is not None])
            d0 = [r for r in sr if r["delay_s"] == 0.0]
            row["state_full_rate"] = sum(r["full_state"] for r in d0) / len(d0) if d0 else None
        # group 3b
        hr = heard_rows(rt, cs)
        hd_all += [{"source": src, **r} for r in hr]
        for k in ("top1", "recall3", "fagin", "coverage", "top1_wrong"):
            row[f"heard_{k}"] = nanmean([r[k] for r in hr])
        # group 4 (covered races only; an uncovered race stays n/a)
        if refs is not None and rk in refs:
            if src == "human_asr":
                m_items = [(ln["_e"], ln["text"]) for ln in lines]
                n_words = sum(ln["n_words"] for ln in lines)
            else:
                scope = [ln for ln in lines if lo_r - EPS <= ln["_b"] <= hi_r + EPS]  # content time in W_r
                m_items = [(ln["_e"], ln["_norm"]) for ln in scope]
                n_words = sum(len(str(ln.get("text") or "").split()) for ln in scope)
            ref, n_ref_words = refs[rk]
            tm = text_metrics(m_items, ref, lo_r, hi_r, ctx["emb"], ctx["emb2"], lex)
            other = ctx["next_race"][rk]
            ort = truth[other]
            shift = ort.start_offset_s - rt.start_offset_s
            olo, ohi = race_window(ort)
            fl = text_metrics([(t + shift, x) for t, x in m_items], refs[other][0], olo, ohi, ctx["emb"], ctx["emb2"],
                              lex)
            text_rows[rk] = (tm["_hyp"], tm["_ref"])
            dur = hi_r - lo_r
            row.update({f"text_{k}": tm[k] for k in ("trace", "s_sem", "s_time", "f1_match", "n_model", "n_ref",
                                                     "n_matched", "rougeL_10s", "bleu4", "meteor")})
            dt = lambda a, b: None if a is None or b is None else a - b
            row["text_dtrace"] = dt(tm["trace"], fl["trace"])  # v1.1 primary: paired per race
            if ctx["emb2"] is not None:
                row["text_trace_emb2"] = tm["trace_emb2"]
                row["text_dtrace_emb2"] = dt(tm["trace_emb2"], fl["trace_emb2"])
                row["floor_trace_emb2"] = fl["trace_emb2"]
            row.update({f"floor_{k}": fl[k] for k in ("trace", "rougeL_10s", "bleu4", "meteor")})
            row["floor_reference_race"] = other
            row["wps_model"], row["wps_human"] = n_words / dur, n_ref_words / dur
            row["wps_ratio"] = n_words / n_ref_words if n_ref_words else None
        # group 5
        for c in cs:
            ln = lines[c["_line"]] if c.get("_line") is not None and src != "human_asr" else None
            conf = None if ln is None else ln.get("confidence")
            if conf is None or c["_v"] not in (SUP, CON):
                continue
            y = 1.0 if c["_v"] == SUP else 0.0
            if c["_head_b"] == "order":  # content-time window (spec v1.2)
                calib["order"].append((rk, float(conf), y))
            if c["_in_win_b"] and c.get("predicate") in CHECKABLE and not c["_pfo_b"]:
                calib["all_checkable"].append((rk, float(conf), y))
        per_race.append(row)

    # ---- aggregate
    col = lambda k: [r.get(k) for r in per_race]
    g1 = {k: boot_macro(col(k), reps) for k in ("cir", *(f"cir_w{w:g}" for w in CIR_W_SENS), "cir_assertive",
                                                 "cir_v0_gated", "cir_finish_early", "tcr", "utility", "utility_tcr",
                                                 "utility_hedged_pain")}
    g1.update({new: g1[old] for old, new in TOR_ALIASES.items()})  # v1.3 names, same values
    g1["p_assert"] = boot_ratio(p_num, p_den, reps)
    g1["p_assert_macro"] = boot_macro(col("p_assert"), reps)
    g1["p_assert_b"] = boot_ratio(pb_num, pb_den, reps)  # content-time window (spec v1.2); p_assert = pass-through
    g1["races_without_lines"] = [r["race_key"] for r in per_race if not r["has_lines"]]
    sumc = lambda xs: {"supported": sum(x["supported"] for x in xs), "verifiable": sum(x["verifiable"] for x in xs)}
    ho, hf = sumc(h_order), sumc(h_finish)
    for x in (ho, hf):
        x["precision"] = rnd(x["supported"] / x["verifiable"]) if x["verifiable"] else None
    g1["headline_passthrough"] = {"order": ho, "finish": hf, "premature_finish_calls": passthrough_premature(all_cs,
                                                                                                            truth)}
    by_type = {}
    for t in sorted({h["type"] for h in hits_all}):
        hs = [h for h in hits_all if h["type"] == t]
        by_type[t] = {"n": len(hs), "uttered": sum(h["uttered"] for h in hs),
                      "uttered_finish_early": sum(h["uttered_finish_early"] for h in hs),
                      "cir_pooled": rnd(sum(h["uttered"] for h in hs) / len(hs)),
                      "tor_pooled": rnd(sum(h["uttered"] for h in hs) / len(hs)),
                      "ttm_median": rnd(np.median([h["ttm"] for h in hs if h["uttered"]]))
                      if any(h["uttered"] for h in hs) else None,
                      "n_premature_mentions": sum(h["n_premature"] for h in hs)}
    g1["by_fact_type"] = by_type
    tot = {k: sum(r[f"lines_{k}"] for r in per_race) for k in LINE_CLASSES}
    n_l = sum(tot.values())
    g1["line_shares"] = {"n_lines_in_wr": n_l, **{k: rnd(v / n_l) if n_l else None for k, v in tot.items()},
                         "non_checkable": rnd(sum(r["lines_non_checkable"] for r in per_race) / n_l) if n_l else None,
                         "fallback_macro": boot_macro(col("share_fallback"), reps),
                         "note": "fallback / colour = lines a system marked with that kind; lines without a kind and "
                                 "without a timely fact are 'neither'; non_checkable = no checkable claim"}
    g1["n_claims_on_fallback_or_colour"] = sum(r["n_claims_on_fallback_or_colour"] for r in per_race)  # diagnostic
    g2 = {"ttm_median": boot_pooled(ttm_groups, np.median, reps), "miss_rate": boot_macro(col("miss_rate"), reps),
          "miss_rate_pooled": rnd(1 - sum(len(g) for g in ttm_groups) / max(1, sum(r["n_facts"] for r in per_race))),
          "first_line_latency": boot_macro(col("first_line_latency"), reps),
          "emission_lag_lines": {"p50": pct(lag_lines, 0.5), "p90": pct(lag_lines, 0.9),
                                 "max": rnd(max(lag_lines), 3) if lag_lines else None, "n": len(lag_lines)},
          "rtf_median": rnd(np.median(rtf)) if rtf else None,
          "realtime_passthrough": {rk: rt_jobs.get(rk) for rk in races if rt_jobs.get(rk)} or None,
          "hardware": ctx["hardware"].get(src),
          "note": "TTM / miss rate censored at W = 5 s; the human reference latency is reported, not ranked"}
    g3a = None
    if st_all:
        g3a = {"delays": {}, "n_races_with_state": sum(1 for rk in races if states.get(rk) is not None),
               "state_source": {rk: ctx["state_src"].get(src, {}).get(rk, "none (scored as empty states)")
                                for rk in races},
               "full_state_rate_D0": boot_macro(col("state_full_rate"), reps)}
        for d in STATE_DELAYS:
            blk = {}
            for k in STATE_KEYS:
                vals = []
                for rk in races:
                    xs = [r[k] for r in st_all if r["race_key"] == rk and r["delay_s"] == d and r[k] is not None]
                    vals.append(float(np.mean(xs)) if xs else None)
                blk[k] = boot_macro(vals, reps)
            blk["n_checkpoints"] = sum(r["delay_s"] == d for r in st_all)
            blk["n_missing_state"] = sum(r["delay_s"] == d and not r["has_state"] for r in st_all)
            blk["n_full_states"] = sum(r["delay_s"] == d and r["full_state"] for r in st_all)
            g3a["delays"][f"D{d:g}"] = blk
        g3a["by_checkpoint_D0"] = {cp: {k: rnd(nanmean([r[k] for r in st_all if r["checkpoint"] == cp
                                                        and r["delay_s"] == 0.0 and r[k] is not None]))
                                        for k in ("top1", "top3", "fagin", "coverage", "tau_b_legacy")}
                                   for cp in dict.fromkeys(r["checkpoint"] for r in st_all)}
    g3b = {k: boot_macro(col(f"heard_{k}"), reps) for k in ("top1", "recall3", "fagin", "coverage", "top1_wrong")}
    g3b["n_checkpoints"] = len(hd_all)
    g3b["by_checkpoint"] = {cp: {k: rnd(nanmean([r[k] for r in hd_all if r["checkpoint"] == cp]))
                                 for k in ("top1", "recall3", "fagin", "coverage")}
                            for cp in dict.fromkeys(r["checkpoint"] for r in hd_all)}
    g3b["claim_precision_passthrough"] = "group1.headline_passthrough (order, finish, premature_finish_calls)"
    g4 = None
    if refs is not None:
        keys = ["dtrace", "trace", "s_sem", "s_time", "f1_match", "rougeL_10s", "bleu4", "meteor"]
        fkeys = ["trace", "rougeL_10s", "bleu4", "meteor"]
        if ctx["emb2"] is not None:
            keys += ["dtrace_emb2", "trace_emb2"]
            fkeys.append("trace_emb2")
        g4 = {k: boot_macro(col(f"text_{k}"), reps) for k in keys}
        g4["primary"] = "dtrace = TRACE - shuffled-race floor TRACE, paired per race (spec amendment v1.1)"
        g4["reference"] = "Whisper transcripts (spec section 4, amendment v1.3)"
        g4["n_races_with_reference"] = sum(rk in refs for rk in races)
        g4["races_without_reference"] = [rk for rk in races if rk not in refs]
        g4["floor_shuffled_race"] = {k: boot_macro(col(f"floor_{k}"), reps) for k in fkeys}
        hy, rf = [text_rows[rk][0] for rk in races if rk in text_rows], [text_rows[rk][1] for rk in races
                                                                         if rk in text_rows]
        g4["bleu4_corpus"] = None if not rf else rnd(lex.sacrebleu.corpus_bleu(hy, [rf]).score / 100) if any(hy) \
            else 0.0  # n/a without a scored race that has a reference
        g4["wps_model"] = boot_macro(col("wps_model"), reps)
        g4["wps_human"] = boot_macro(col("wps_human"), reps)
        g4["wps_ratio"] = boot_macro(col("wps_ratio"), reps)
        g4["share_non_checkable_lines"] = g1["line_shares"]["non_checkable"]
        g4["embedder"] = ctx["emb"].model if ctx["emb"] is not None else None
        g4["embedder2"] = ctx["emb2"].model if ctx["emb2"] is not None else None
        if src == "human_asr":
            g4["note"] = ("descriptive ceiling, not ranked: YouTube captions (the human row's lines) vs the "
                          "Whisper reference, both the human commentary")
    g5 = None
    if calib["all_checkable"] or calib["order"]:
        g5 = {k: calibration_block(v, args.gate_threshold, reps) for k, v in calib.items()}
        g5["n_unverifiable_excluded"] = sum(1 for rk in races for c in cs_by_race.get(rk, []) if c["_v"] == UNV
                                            and c["_in_win"] and c.get("predicate") in CHECKABLE)
        g5["typed_questions"] = "not scored: no line carries typed-question probabilities"
    agg = {"races": races, "n_races": len(races), "n_facts": sum(r["n_facts"] for r in per_race),
           "group1": g1, "group2": g2, "group3a": g3a, "group3b": g3b, "group4": g4, "group5": g5,
           "ciu": ciu_block(per_race, ciu_rows, cc["mech"][src], reps) if cc is not None else None}  # (mech, map)
    return agg, per_race, hits_all, st_all, hd_all, ciu_rows


# ---------------------------------------------------------------- CLI


def env_info():
    import importlib.metadata as md
    vers = {}
    for p in ("numpy", "pandas", "scipy", "sacrebleu", "rouge-score", "nltk", "requests"):
        try:
            vers[p] = md.version(p)
        except md.PackageNotFoundError:
            vers[p] = None
    lock = ROOT / "uv.lock"
    return {"python": sys.version, "platform": platform.platform(), "packages": vers,
            "uv_lock_sha256": sha256(lock) if lock.exists() else None,
            "wordnet_zip_sha256": sha256(NLTK_DATA / "corpora/wordnet.zip")
            if (NLTK_DATA / "corpora/wordnet.zip").exists() else None}


def rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out_dir")
    ap.add_argument("--lines", nargs="+", default=[], help="commentary line JSONL files")
    ap.add_argument("--claims", nargs="+", default=[], help="claims of the line sources (default: run the frozen "
                                                             f"extractor --version {EXTRACTOR_VERSION})")
    ap.add_argument("--human-claims", help="human ASR claims (adds source human_asr; lines = human caption lines)")
    ap.add_argument("--provenance", help="realtime_analyze provenance.json (maps virtual line files to run dirs)")
    ap.add_argument("--facts", help="user facts JSONL (replaces the provisional facts race by race)")
    ap.add_argument("--races", nargs="+", help="restrict to these race keys")
    ap.add_argument("--reference-scores", nargs="+", default=[], help="score.py metrics.json files to check the "
                                                                       "headline pass-through against")
    eg = ap.add_mutually_exclusive_group()
    eg.add_argument("--embed", action="store_true", help="call the embeddings API (paid) for texts without a cached "
                                                         "vector; without it only cached vectors are used")
    eg.add_argument("--no-embed", action="store_true", help="never call the embeddings API (the default; kept for old "
                                                            "commands)")
    eg.add_argument("--embed-fake", action="store_true", help="deterministic hashed bag-of-words embedder (mock runs "
                                                              "and tests; no network)")
    ap.add_argument("--no-text", action="store_true", help="skip group 4")
    ap.add_argument("--embed-model", default=EMBED_MODEL)
    ap.add_argument("--embed-model2", help="robustness embedder (e.g. openai/text-embedding-3-large)")
    ap.add_argument("--embed-cache", help="cache file (default OUT_DIR/embed_cache.jsonl)")
    ap.add_argument("--embed-cache-seed", nargs="+", default=[], help="read-only extra cache files")
    ap.add_argument("--embed-budget-usd", type=float, default=0.05)
    ap.add_argument("--gate-threshold", type=float)
    ap.add_argument("--hardware", nargs="+", default=[], help="SOURCE=TEXT, reported with the latency rows")
    ap.add_argument("--boot-reps", type=int, default=BOOT_REPS)
    ap.add_argument("--allow-partial-facts", action="store_true", help="keep provisional facts for races the --facts "
                                                                        "file does not cover")
    ap.add_argument("--allow-claims-without-lines", action="store_true",
                    help="score claims of races where their source has no lines (listed as claims_without_lines)")
    ap.add_argument("--allow-extractor-mismatch", action="store_true", help="run although src/claims is not the frozen "
                                                                             "extractor")
    ap.add_argument("--sheets", help="confirmed-fact sheets dir (data/interim/sheets): adds the CIU group (v1.3)")
    ap.add_argument("--allow-partial-sheets", action="store_true", help="score races without a sheet as CIU n/a")
    ap.add_argument("--ambiguity-stream", help="dir holding the shared order stream <race>.*stream.jsonl (CIU "
                                               "sensitivity windows; n/a for races without one)")
    ap.add_argument("--ambiguity-threshold", type=float, default=AMBIG_THRESHOLD)
    ap.add_argument("--gated", nargs="+", default=[], help="sources (exact or unique substring) declared confidence-"
                                                           "gated via step meta order_abstain (B4 is declared by its "
                                                           "step 'system' field)")
    ap.add_argument("--proc", default=str(PROC))
    args = ap.parse_args(argv)
    t0 = time.time()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    truth, eval_keys = load_eval_truth(args.proc)
    inputs, commands = {}, []
    fx = frozen_extractor_check()
    if not fx["match"] and not args.allow_extractor_mismatch:
        raise SystemExit(f"src/claims differs from the frozen extractor {fx['frozen_list']}; refusing "
                         "(--allow-extractor-mismatch to override)")

    # claims
    lines_all = load_line_files(args.lines)
    for p in args.lines:
        inputs[rel(p)] = sha256(p)
    claims = []
    if args.lines and not args.claims:
        cpath = out / f"claims.{EXTRACTOR_VERSION}.jsonl"
        commands.append(run_extractor(args.lines, cpath))
        args.claims = [str(cpath)]
    for p in args.claims:
        claims += read_claims(p)
        inputs[rel(p)] = sha256(p)
    if args.human_claims:
        hc = read_claims(args.human_claims)
        if {c.get("source") for c in hc} != {"human_asr"}:
            raise SystemExit("--human-claims must hold source human_asr only")
        claims += hc
        inputs[rel(args.human_claims)] = sha256(args.human_claims)
    prepared = prepare_claims(claims, truth)
    sources = sorted(set(lines_all) | ({"human_asr"} if args.human_claims else set()))
    unknown = sorted({c["source"] for c in prepared} - set(sources))
    if unknown:
        raise SystemExit(f"claims of sources without lines: {unknown}")

    # races: every requested eval race is scored for every source (spec v1.2); a race without lines scores 0
    if args.races and set(args.races) - set(eval_keys):
        raise SystemExit(f"--races not in the eval split: {sorted(set(args.races) - set(eval_keys))}")
    requested = [rk for rk in eval_keys if not args.races or rk in set(args.races)]
    races_of, dropped, missing = {}, {}, {}
    for src in sources:
        have = set(lines_all.get(src, {})) if src != "human_asr" else set(eval_keys)
        races_of[src] = list(requested)
        missing[src] = [rk for rk in requested if rk not in have]
        dropped[src] = sorted(have - set(eval_keys))
        lines_all.setdefault(src, {})
    all_races = list(requested)
    orphan = claims_without_lines([c for c in prepared if c["source"] != "human_asr"], lines_all, set(all_races))
    if orphan and not args.allow_claims_without_lines:
        raise SystemExit(f"claims for races without lines of their source: {orphan}; refusing "
                         "(--allow-claims-without-lines scores them and lists them)")
    for src, d in orphan.items():
        print(f"warning: {src} has claims but no lines for {d}", flush=True)

    # facts
    prov_facts = build_provisional(truth, all_races)
    facts_by_race = {rk: [f for f in prov_facts if f.race_key == rk] for rk in all_races}
    facts_origin = {rk: "provisional" for rk in all_races}
    if args.facts:
        user = load_facts(args.facts)
        inputs[rel(args.facts)] = sha256(args.facts)
        uncovered = sorted(set(all_races) - {f.race_key for f in user})
        if uncovered and not args.allow_partial_facts:
            raise SystemExit(f"{args.facts} has no facts for {len(uncovered)} scored races ({uncovered[:5]} ...); "
                             "refusing (--allow-partial-facts keeps the provisional facts there)")
        for rk in {f.race_key for f in user} & set(all_races):
            facts_by_race[rk] = [f for f in user if f.race_key == rk]
            facts_origin[rk] = "user"
    write_facts([f for rk in all_races for f in facts_by_race[rk]], out / "facts.jsonl")

    # confirmed-fact sheets (CIU, amendment v1.3); every sheet in the dir feeds the known-person index
    sheets, all_sheets, amb_sha = {}, {}, {}
    if args.sheets:
        sdir = Path(args.sheets)
        all_sheets = CF.load_sheets(sdir, CF.sheet_races(sdir))
        sheets = {rk: all_sheets[rk] for rk in all_races if rk in all_sheets}
        no_sheet = [rk for rk in all_races if rk not in sheets]
        if no_sheet and not args.allow_partial_sheets:
            raise SystemExit(f"{sdir} has no sheet for {len(no_sheet)} scored races ({no_sheet[:5]} ...); refusing "
                             "(--allow-partial-sheets scores them as CIU n/a)")
        for rk in sorted(all_sheets):
            inputs[rel(sdir / f"{rk}.json")] = sha256(sdir / f"{rk}.json")

    # provenance / states / realtime blocks
    prov, failed_runs = {}, []
    if args.provenance:
        pj = json.loads(Path(args.provenance).read_text())
        prov = {e["file"]: e["from"] for e in pj.get("line_files", [])}
        failed_runs = [{"run": e.get("name"), "status": e.get("status"), "verify": e.get("verify"),
                        "race_key": (re.match(r"\d+-\d{8}-\d{2}", e.get("name", "")) or [None])[0]}
                       for e in pj.get("excluded", [])]
        inputs[rel(args.provenance)] = sha256(args.provenance)
    states, rt_jobs, state_src, steps = {}, {}, {}, {}
    for src in sources:
        states[src], rt_jobs[src], steps[src] = {}, {}, {}
        if src == "human_asr":
            continue
        for rk in races_of[src]:
            ls = lines_all[src].get(rk, [])
            if not ls:
                continue
            files = {ln["_file"] for ln in ls}
            run_dir = find_run_dir(sorted(files)[0], prov) if len(files) == 1 else None
            st, how, sfile = load_states(src, rk, ls, run_dir)
            if st is not None:
                states[src][rk] = st
                state_src.setdefault(src, {})[rk] = how
                if sfile:
                    inputs[rel(sfile)] = sha256(sfile)
            job = original_line_file(sorted(files)[0], prov).stem  # run.py job name = line file stem
            rj, mf = realtime_job(run_dir, job) if run_dir else (None, None)
            if rj:
                rt_jobs[src][rk] = rj
            if mf:
                inputs[rel(mf)] = sha256(mf)
            cf = run_dir / "calls" / f"{job}.jsonl" if args.sheets and run_dir else None
            if cf is not None and cf.is_file():  # logged steps: CIU gate meta and silence share
                steps[src][rk] = read_jsonl(cf)
                inputs[rel(cf)] = sha256(cf)

    # group 4 setup
    tn = lex = emb = emb2 = None
    refs = None
    next_race = {}
    cap_refs, wfiles = None, {}
    if not args.no_text:
        tn, lex = TextNorm(args.proc), Lexical()
        cap_dir = ROOT / "data/interim/captions"
        wfiles = whisper_files(eval_keys, truth)
        next_race = next_covered(eval_keys, wfiles)
        ref_races = {rk for rk in all_races if rk in wfiles} | {next_race[rk] for rk in all_races if rk in wfiles}
        refs = {rk: tn.whisper_reference(rk, truth[rk], wfiles[rk]) for rk in sorted(ref_races)}
        for rk in sorted(ref_races):
            inputs[rel(wfiles[rk])] = sha256(wfiles[rk])
        if args.human_claims:  # the human row's lines stay the human caption lines (groups 1-3, CIU as before)
            cap_refs = {rk: tn.reference(rk, truth[rk], cap_dir) for rk in races_of["human_asr"]}
        for src in sources:
            if src == "human_asr":
                continue
            for rk in races_of[src]:
                ls = lines_all[src].get(rk, [])
                for ln, txt in zip(ls, tn.model_lines(rk, ls)):
                    ln["_norm"] = txt
        texts = {r["text"] for rk in ref_races for r in refs[rk][0] if r["text"]}
        texts |= {ln["_norm"] for src in sources if src != "human_asr" for rk in races_of[src]
                  for ln in lines_all[src].get(rk, []) if ln.get("_norm")}
        texts |= {r["text"] for v in (cap_refs or {}).values() for r in v[0] if r["text"]}
        cache = Path(args.embed_cache) if args.embed_cache else out / "embed_cache.jsonl"
        for p in args.embed_cache_seed:
            inputs[rel(p)] = sha256(p)
        emb, emb2 = build_embedders(args, cache, sorted(texts))

    # the human row's lines = human caption lines (groups 1-3; group-4 hypothesis); the CIU path builds its own below
    if args.sheets and tn is None:
        tn = TextNorm(args.proc)
    if tn is not None:  # every caption file is read for the common-token list
        for p in sorted((ROOT / "data/interim/captions").glob("*.words.json")):
            inputs[rel(p)] = sha256(p)
    if args.human_claims:
        lines_all["human_asr"] = {rk: [{"_e": r["t"], "_b": r["t"], **r} for r in cap_refs[rk][0]]
                                  for rk in races_of["human_asr"]} \
            if cap_refs is not None else {rk: [] for rk in races_of["human_asr"]}

    # CIU context: declared mechanism per source, the human's CIU lines, ambiguity windows of the shared stream
    ciu = None
    if args.sheets:
        gated_decl = {resolve_source(x, sources) for x in args.gated}
        mech = {src: ("prompt", None) if src == "human_asr" else
                source_mechanism(src, steps[src], [rk for rk in races_of[src] if lines_all[src].get(rk)],
                                 src in gated_decl) for src in sources}
        cap_dir = ROOT / "data/interim/captions"
        hl = lambda rk, w=None: [{"_e": r["t"], "_b": r["t"], **r} for r in tn.reference(rk, truth[rk], cap_dir, w)[0]]
        hraces = races_of.get("human_asr", []) if args.human_claims else []
        windows = {}
        if args.ambiguity_stream:
            for rk in all_races:
                rows_, _, sfile = load_states("ambiguity stream", rk, [], Path(args.ambiguity_stream))
                windows[rk] = None if rows_ is None else ambiguity_windows(rows_, args.ambiguity_threshold,
                                                                            *race_window(truth[rk]))
                if sfile:
                    inputs[rel(sfile)] = amb_sha[rk] = sha256(sfile)
        ciu = {"sheets": sheets, "matcher": CF.Matcher(tn.fields, tn.common, all_sheets.values()), "mech": mech,
               "steps": steps, "windows": windows, "human_lines": {rk: hl(rk) for rk in hraces},
               "human_lines_all": {rk: hl(rk, (-math.inf, math.inf)) for rk in hraces}}

    ctx = {"args": args, "lex": lex, "emb": emb, "emb2": emb2, "next_race": next_race,
           "facts_origin": facts_origin, "state_src": state_src, "ciu": ciu,
           "hardware": dict(h.split("=", 1) for h in args.hardware)}
    res, per_race, hits, st, hd, ciu_rows = {}, [], [], [], [], []
    for src in sources:
        cs_by = {}
        for c in prepared:
            if c["source"] == src:
                cs_by.setdefault(c["race_key"], []).append(c)
        agg, pr, h, s, d, cm = eval_source(src, races_of[src], lines_all.get(src, {}), cs_by, truth, facts_by_race,
                                           states[src], rt_jobs[src], refs, ctx)
        ciu_rows += cm
        agg["dropped_races_not_in_eval"] = dropped[src]
        agg["races_without_lines"] = missing[src]
        res[src] = agg
        per_race += pr
        hits += h
        st += s
        hd += d
        print(f"{src}: races {len(races_of[src])} TOR (formerly CIR) {agg['group1']['tor']['value']} P_assert "
              f"{agg['group1']['p_assert']['value']} TTM {agg['group2']['ttm_median']['value']} heard top1 "
              f"{agg['group3b']['top1']['value']}"
              + (f" TRACE {agg['group4']['trace']['value']}" if agg["group4"] else "")
              + (f" CIU {agg['ciu']['ciu']['value']} ({agg['ciu']['mechanism']}, units {agg['ciu']['n_units']}, "
                 f"n/a races {len(agg['ciu']['races_na'])}) cf_precision {agg['ciu']['cf_precision']['value']}"
                 if agg["ciu"] else ""), flush=True)

    # pass-through check against score.py runs
    checks = []
    for p in args.reference_scores:
        ref = json.loads(Path(p).read_text())["sources"]
        inputs[rel(p)] = sha256(p)
        for src, m in ref.items():
            if src not in res:
                continue
            got = res[src]["group1"]["headline_passthrough"]
            exp = m["headline"]
            row = {"reference": rel(p), "source": src}
            for k in ("order", "finish"):
                row[k] = {"got": f"{got[k]['supported']}/{got[k]['verifiable']}",
                          "expected": f"{exp[k]['supported']}/{exp[k]['verifiable']}"}
            row["premature_finish_calls_match"] = got["premature_finish_calls"] == exp["premature_finish_calls"]
            row["match"] = all(row[k]["got"] == row[k]["expected"] for k in ("order", "finish")) and \
                row["premature_finish_calls_match"]
            checks.append(row)

    metrics = {"metrics_version": METRICS_VERSION,
               "spec": "notes/metrics_spec.md v1 + amendments v1.1, v1.2 (2026-11-23) + v1.3 (2026-11-28)",
               "params": {"race_window": [-W_PRE, W_POST], "judge_window": [LAG_MAX, LEAD_MAX], "cir_lead": CIR_LEAD,
                          "cir_w": CIR_W, "cir_w_sensitivity": list(CIR_W_SENS), "tcr": {"w": TCR_W, "h": TCR_H},
                          "finish_early_lead": FINISH_EARLY_LEAD, "line_kinds_descriptive": list(MARKED_KINDS),
                          "alpha": ALPHA, "hedged_pain": HEDGED_PAIN, "state_delays": list(STATE_DELAYS),
                          "fagin_p": FAGIN_P, "trace": {"tau_s": TRACE_TAU, "prune_s": TRACE_PRUNE},
                          "human_caption_lines": {"pause_s": REF_PAUSE, "max_s": REF_MAX}, "rouge_bin_s": ROUGE_BIN,
                          "ece_bins": ECE_BINS, "boot_reps": args.boot_reps, "boot_seed": 0,
                          "extractor": EXTRACTOR_VERSION, "text_reference": "whisper (v1.3, data/raw/krbc_whisper)",
                          "ciu": {"unit_predicates": sorted(UNIT_PREDS), "b4_outcome": B4_OUTCOME,
                                  "gated_systems": GATED_SYSTEMS,
                                  "relevance_window": [LAG_MAX, LEAD_MAX], "relevance_top": 3,
                                  "ambiguity_threshold": args.ambiguity_threshold,
                                  "matcher_sha256": sha256(HERE / "confirmed_facts.py")}},
               "interpretations": INTERPRETATIONS,
               "column_aliases": {"tor (v1.3 name)": "cir (v1.2 name)", **{new: old for old, new in TOR_ALIASES.items()}},
               "groups_v1_3": "confirmed-information group = per-source 'ciu' block (needs --sheets); TOR = "
                              "group1.tor* (formerly cir*, same values), read with groups 2-3",
               "group4_reference": {"source": "whisper", "dir": rel(WHISPER_DIR),
                                    "whisper_sha256": {rk: sha256(wfiles[rk]) if rk in wfiles else None
                                                       for rk in sorted(set(all_races) | {next_race[r] for r in
                                                                                          all_races if r in next_race})}
                                    if not args.no_text else None,
                                    "floor": {rk: {"race": next_race[rk], "sha256": sha256(wfiles[next_race[rk]])}
                                              for rk in all_races if rk in next_race} if not args.no_text else None,
                                    "files": {rk: rel(wfiles[rk]) for rk in all_races if rk in wfiles},
                                    "races_without_reference": [rk for rk in all_races if rk not in wfiles]
                                    if not args.no_text else None},
               "ciu_inputs": {"sheets": rel(args.sheets) if args.sheets else None,
                              "n_sheets": len(sheets), "races_without_sheet": [rk for rk in all_races
                                                                               if args.sheets and rk not in sheets],
                              "ambiguity_stream": rel(args.ambiguity_stream) if args.ambiguity_stream else None,
                              "mechanism": {k: list(v) for k, v in ciu["mech"].items()} if ciu else None,
                              "declared_gated": args.gated,
                              "sheet_sha256": {rk: sha256(Path(args.sheets) / f"{rk}.json") if rk in sheets else None
                                               for rk in all_races} if args.sheets else None,
                              "ambiguity_stream_sha256": {rk: amb_sha.get(rk) for rk in all_races}
                              if args.ambiguity_stream else None},
               "facts": {"origin": {o: sum(v == o for v in facts_origin.values()) for o in ("provisional", "user")},
                         "n": sum(len(v) for v in facts_by_race.values()),
                         "by_type": pd.Series([f.type for v in facts_by_race.values() for f in v]).value_counts()
                         .to_dict()},
               "races": {"requested": all_races, "n": len(all_races),
                         **({"claims_without_lines": orphan} if orphan else {}),
                         "without_lines": {s: m for s, m in missing.items() if m}, "failed_runs": failed_runs},
               "passthrough_check": checks, "sources": res}
    (out / "metrics_v1.json").write_text(json.dumps(metrics, indent=1, ensure_ascii=False, default=str) + "\n")
    pd.DataFrame(per_race).to_csv(out / "per_race.csv", index=False)
    pd.DataFrame(hits).to_csv(out / "fact_hits.csv", index=False)
    pd.DataFrame(st).to_csv(out / "state_checkpoints.csv", index=False)
    pd.DataFrame(hd).to_csv(out / "heard_checkpoints.csv", index=False)
    if ciu is not None:
        pd.DataFrame(ciu_rows, columns=["source", "race_key", "line", "e", "b", "in_wr", "unit", "fact", "key",
                                        "fact_id", "subject", "number", "field", "verdict", "rule", "said", "sheet",
                                        "span_c0", "span_c1", "span_text"]).to_csv(out / "ciu_mentions.csv",
                                                                                  index=False)

    code = {rel(p): sha256(p) for p in [HERE / "metrics_v1.py", HERE / "facts.py", HERE / "judge.py", HERE / "truth.py",
                                         HERE / "confirmed_facts.py",
                                         HERE / "score.py", ROOT / "src/claims/extract.py",
                                         ROOT / "src/claims/names.py", ROOT / "src/dataset.py"]}
    for f in BASE_DATA:
        inputs[rel(Path(args.proc) / f)] = sha256(Path(args.proc) / f)
    outputs = {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file() and p.name not in
               ("manifest.json", "embed_cache.jsonl") and p.suffix in (".json", ".csv", ".jsonl")}
    manifest = {"metrics_version": METRICS_VERSION, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "invocation": ["python", "-I", "-B", rel(__file__), *(argv if argv is not None else sys.argv[1:])],
                "races": {**RACE_SOURCE, "n_eval": len(eval_keys)},
                "extractor_commands": commands, "frozen_extractor": fx, "code_sha256": code,
                "inputs_sha256": dict(sorted(inputs.items())), "env": env_info(),
                "embeddings": {"model": emb.stats if emb else None, "model2": emb2.stats if emb2 else None,
                               "cache": rel(args.embed_cache) if args.embed_cache else "embed_cache.jsonl",
                               "cache_sha256_after_run": sha256(args.embed_cache) if args.embed_cache and
                               Path(args.embed_cache).is_file() else None,
                               "endpoint": EMBED_URL},
                "outputs_sha256": outputs, "wall_s": round(time.time() - t0, 1),
                "notice": "outputs hold no caption text; claim ids only; ciu_mentions.csv span_text is empty for the "
                          "human, and its 'said' column holds closed-vocabulary values only (numbers, sheet person "
                          "names normalised, rule words)"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    for c in checks:
        print(f"pass-through {c['source']}: order {c['order']['got']} vs {c['order']['expected']}, finish "
              f"{c['finish']['got']} vs {c['finish']['expected']}, premature calls match "
              f"{c['premature_finish_calls_match']} -> {'OK' if c['match'] else 'MISMATCH'}")
    if emb:
        print(f"embeddings {emb.model}: fetched {emb.stats['fetched']} cached {emb.stats['cached_hits']} "
              f"missing {emb.stats['missing']} cost ${emb.stats['cost_usd']:.6f}")
    if emb2:
        print(f"embeddings {emb2.model}: fetched {emb2.stats['fetched']} cost ${emb2.stats['cost_usd']:.6f}")
    print(f"wrote {out} in {time.time() - t0:.1f} s")
    return metrics


if __name__ == "__main__":
    main()
