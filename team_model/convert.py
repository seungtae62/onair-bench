"""Adapter for a team model that runs outside the harness: validate its per-race output and convert it into the line
and step files src/scoring/metrics_v1.py reads (the same files commentary/run.py writes for sys:<name> jobs).

Usage (from the repository root):
    uv run python -I -B team_model/convert.py validate IN.jsonl [IN2.jsonl ...] [--gated]
    uv run python -I -B team_model/convert.py convert IN.jsonl [...] --out OUT_DIR --name NAME --model MODEL
        [--condition masked|ticker] [--gated] [--force]

Input: JSONL, one row per spoken line or per silent step (format: team_model/README.md, "Adapter line format").
Every problem is reported with its file and line number; any problem refuses the whole input (exit 1, nothing written).
Output in OUT_DIR:
    <race>.team-<name>.<condition>.jsonl         lines: race_key, source, t_video (= t_emit), text, input, chunk (= step),
                                                 t_chunk_start, t_chunk_end (= t_content), latency_s, kind[, confidence]
                                                 [, state]
    calls/<race>.team-<name>.<condition>.jsonl   steps: k, t_chunk_start, t_chunk_end, system, silent, lines, meta
    manifest.json                                input / output sha256, converter sha256, arguments, counts
Source name: team:<name>:<model>:<condition>. With --gated every step must carry order_abstain (true | false) and the
source must be scored with metrics_v1.py --gated team:<name>; without --gated order_abstain is refused (the scorer
declares the mechanism, it never infers it). Equal emission times within a race are moved apart by 1 ms, in input
order, as commentary/run.py does (the scorer joins claims to lines by time); the count is in the manifest.
Optional `state` (state-order accuracy, metrics_v1 group 3a): the running order when the line is emitted, saddle numbers
front to back, null for a place the model cannot name; a line without one keeps the last state. Kept on spoken lines
only, so a silent row may not carry one. metrics_v1 reads a race's states from its lines once any line has one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))

import dataset  # noqa: E402

CONVERTER_VERSION = "team-adapter-v1"
NAME_RE = re.compile(r"[a-z][a-z0-9_]{0,40}")
MODEL_RE = re.compile(r"[A-Za-z0-9._/+-]{1,80}")  # no ':' (the scorer splits sources on it)
KINDS = ("claim", "fallback", "colour")
FIELDS = {"race_key", "t_emit", "t_content", "text", "kind", "step", "t_content_start", "order_abstain", "confidence",
          "meta", "state"}
SCORE_ARGS = "--sheets data/interim/sheets --embed"  # baselines
RESERVED = {"verifier_gated"}  # system names the scorer maps to a built-in gate (metrics_v1.GATED_SYSTEMS)
RESERVED_META = {"verifier"}  # meta.verifier is B4's gate record in metrics_v1 (has_gate, step_state)
EPS = 1e-6


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def race_table():
    """race_key -> (split, excluded, video duration s) from the frozen release."""
    return {r.race_key: (r.split, r.excluded, r.duration_s) for r in dataset.load_races("all", include_excluded=True)}


def read_rows(paths):
    """[(where, row or None, problem or None)] in input order."""
    out = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for i, raw in enumerate(f, 1):
                where = f"{p}:{i}"
                if not raw.strip():
                    continue
                try:
                    row = json.loads(raw)
                except ValueError as e:
                    out.append((where, None, f"not JSON ({e})"))
                    continue
                out.append((where, row, None) if isinstance(row, dict) else (where, None, "not a JSON object"))
    return out


def check_row(row, races, gated):
    """Problems of one row on its own (types, ranges, causality)."""
    bad = []
    extra = sorted(set(row) - FIELDS)
    if extra:
        bad.append(f"unknown field(s) {extra}")
    rk = row.get("race_key")
    if not isinstance(rk, str) or rk not in races:
        bad.append(f"race_key {rk!r} is not a race of the release")
    elif races[rk][1]:
        bad.append(f"race_key {rk} is excluded from scoring")
    for k in ("t_emit", "t_content"):
        if not number(row.get(k)):
            bad.append(f"{k} must be a finite number (video-clock seconds), got {row.get(k)!r}")
    if not isinstance(row.get("text"), str):
        bad.append(f"text must be a string ('' for a silent step), got {row.get('text')!r}")
    if row.get("kind", "claim") not in KINDS:
        bad.append(f"kind must be one of {KINDS}, got {row.get('kind')!r}")
    if "step" in row and (not isinstance(row["step"], int) or isinstance(row["step"], bool) or row["step"] < 0):
        bad.append(f"step must be an integer >= 0, got {row['step']!r}")
    if "t_content_start" in row and not number(row["t_content_start"]):
        bad.append(f"t_content_start must be a finite number, got {row['t_content_start']!r}")
    if "confidence" in row and not (number(row["confidence"]) and 0.0 <= row["confidence"] <= 1.0):
        bad.append(f"confidence must be a number in [0, 1], got {row['confidence']!r}")
    if "state" in row:
        st = row["state"]
        if not isinstance(st, list) or any(x is not None and (not isinstance(x, int) or isinstance(x, bool) or x < 1)
                                           for x in st):
            bad.append(f"state must be a list of saddle numbers (int >= 1) and nulls (unnamed places), got {st!r}")
        elif isinstance(row.get("text"), str) and not row["text"].strip():
            bad.append("state on a silent row: states are kept on spoken lines only (a silent step writes no line)")
    if "meta" in row:
        if not isinstance(row["meta"], dict):
            bad.append("meta must be a JSON object")
        elif "order_abstain" in row["meta"]:
            bad.append("order_abstain belongs at the top level of the row, not in meta")
        elif RESERVED_META & set(row["meta"]):
            bad.append(f"meta keys {sorted(RESERVED_META & set(row['meta']))} are reserved (the scorer reads them as "
                       "B4's gate meta)")
    if gated and not isinstance(row.get("order_abstain"), bool):
        bad.append("--gated: every row needs order_abstain true | false")
    if not gated and "order_abstain" in row:
        bad.append("order_abstain given but the source is not declared gated (use --gated)")
    if bad:
        return bad
    if row["t_content"] > row["t_emit"] + EPS:
        bad.append(f"non-causal: t_content {row['t_content']} is after t_emit {row['t_emit']} (a line cannot be "
                   "spoken before the frames it describes were seen)")
    if row["t_emit"] < 0 or row["t_content"] < 0:
        bad.append("times must be >= 0 (video clock)")
    dur = races[rk][2]
    if dur is not None and row["t_content"] > dur + EPS:
        bad.append(f"t_content {row['t_content']} is after the end of the race video ({dur} s)")
    if "t_content_start" in row and row["t_content_start"] < 0:
        bad.append(f"t_content_start {row['t_content_start']} must be >= 0 (video clock)")
    if "t_content_start" in row and row["t_content_start"] > row["t_content"] + EPS:
        bad.append(f"t_content_start {row['t_content_start']} is after t_content {row['t_content']}")
    return bad


def build_steps(rows):
    """Per race: steps in order [{k, rows, t_content, ...}] and problems across rows (step consistency, ordering)."""
    by_race, bad = {}, []
    for where, row in rows:
        by_race.setdefault(row["race_key"], []).append((where, row))
    steps = {}
    for rk, items in by_race.items():
        last_e = None
        for where, row in items:
            if last_e is not None and row["t_emit"] < last_e - EPS:
                bad.append(f"{where}: t_emit {row['t_emit']} is before the previous row's {last_e} ({rk}); rows of a "
                           "race must be in speaking order")
            last_e = row["t_emit"]
        order, cur = [], {}
        for n, (where, row) in enumerate(items):
            k = row.get("step", None)
            key = ("auto", n) if k is None else ("step", k)
            if key not in cur:
                cur[key] = {"k": k, "where": where, "rows": [], "t_content": row["t_content"],
                            "t_content_start": row.get("t_content_start"), "order_abstain": row.get("order_abstain")}
                order.append(cur[key])
            st = cur[key]
            if order[-1] is not st:
                bad.append(f"{where}: rows of step {k} are not contiguous ({rk})")
            for f in ("t_content", "t_content_start", "order_abstain"):
                if row.get(f) != st[f]:
                    bad.append(f"{where}: {f} {row.get(f)!r} differs from the step's first row {st[f]!r} "
                               f"(step {k}, {rk}, first at {st['where']})")
            st["rows"].append((where, row))
        ks = [st["k"] for st in order if st["k"] is not None]
        if ks and (len(ks) != len(order) or ks != sorted(ks)):
            bad.append(f"{rk}: steps must be all numbered in increasing order or all unnumbered")
        elif ks and ks != list(range(ks[0], ks[0] + len(ks))):
            gaps = sorted(set(range(ks[0], ks[-1] + 1)) - set(ks))[:5]
            bad.append(f"{rk}: step numbers skip {gaps}: write one row per decision step (a silent row when it said "
                       "nothing)")
        for prev, st in zip(order, order[1:]):
            if st["t_content"] < prev["t_content"] - EPS:
                bad.append(f"{st['where']}: t_content {st['t_content']} goes back from the previous step's "
                           f"{prev['t_content']} ({rk})")
        for st in order:
            texts = [r["text"].strip() for _, r in st["rows"]]
            if any(texts) and not all(texts):
                bad.append(f"{st['where']}: step {st['k']} mixes spoken lines and a silent row ({rk})")
        for i, st in enumerate(order):
            st["k"] = i if st["k"] is None else st["k"]
        steps[rk] = order
    return steps, bad


def validate(paths, gated):
    """(steps by race, problems, n rows)."""
    races = race_table()
    good, bad = [], []
    rows = read_rows(paths)
    for where, row, problem in rows:
        if problem:
            bad.append(f"{where}: {problem}")
            continue
        errs = check_row(row, races, gated)
        bad += [f"{where}: {e}" for e in errs]
        if not errs:
            good.append((where, row))
    steps, more = build_steps(good)
    return steps, bad + more, len(rows)


def convert(steps, out, name, model, condition, gated):
    """Write the line and step files; returns counts and output sha256."""
    source, job = f"team:{name}:{model}:{condition}", f"team-{name}.{condition}"
    (out / "calls").mkdir(parents=True, exist_ok=True)
    counts = {"races": 0, "steps": 0, "silent_steps": 0, "lines": 0, "tie_shifts": 0}
    files = []
    for rk in sorted(steps):
        prev_b, used, lines_out, steps_out = None, set(), [], []
        for st in steps[rk]:
            b = round(float(st["t_content"]), 3)
            a = st["t_content_start"]
            a = round(float(a), 3) if a is not None else (prev_b if prev_b is not None else b)
            spoken = [r for _, r in st["rows"] if r["text"].strip()]
            step_lines = []
            for r in spoken:
                t = round(float(r["t_emit"]), 3)
                while t in used:
                    t = round(t + 0.001, 3)
                    counts["tie_shifts"] += 1
                used.add(t)
                line = {"race_key": rk, "source": source, "t_video": t, "text": r["text"].strip(), "input": "external",
                        "chunk": st["k"], "t_chunk_start": a, "t_chunk_end": b, "latency_s": round(t - b, 3),
                        "kind": r.get("kind", "claim")}
                if "confidence" in r:
                    line["confidence"] = r["confidence"]
                if "state" in r:
                    line["state"] = r["state"]
                lines_out.append(line)
                step_lines.append({"text": line["text"], "kind": line["kind"]})
            meta = {}
            for _, r in st["rows"]:
                meta.update(r.get("meta") or {})
            if gated:
                meta["order_abstain"] = st["order_abstain"]
            steps_out.append({"k": st["k"], "t_chunk_start": a, "t_chunk_end": b, "t_dispatch": b, "system": name,
                              "silent": not step_lines, "lines": step_lines, "meta": meta})
            counts["steps"] += 1
            counts["silent_steps"] += not step_lines
            counts["lines"] += len(step_lines)
            prev_b = b
        counts["races"] += 1
        for path, rows in ((out / f"{rk}.{job}.jsonl", lines_out), (out / "calls" / f"{rk}.{job}.jsonl", steps_out)):
            with open(path, "w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            files.append(path)
    return source, counts, {str(p.relative_to(out)): sha256(p) for p in files}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    v = sp.add_parser("validate", help="check the input, write nothing")
    c = sp.add_parser("convert", help="check the input, then write the scorer's line and step files")
    for p in (v, c):
        p.add_argument("inputs", nargs="+")
        p.add_argument("--gated", action="store_true", help="confidence-gated source: order_abstain on every row")
    c.add_argument("--out", required=True)
    c.add_argument("--name", required=True, help="system name, lower case ([a-z][a-z0-9_]*)")
    c.add_argument("--model", required=True, help="model id for the source name (no ':')")
    c.add_argument("--condition", default="masked", choices=("masked", "ticker"))
    c.add_argument("--force", action="store_true", help="write into a non-empty OUT_DIR")
    a = ap.parse_args(argv)
    if a.cmd == "convert":
        if not NAME_RE.fullmatch(a.name) or a.name in RESERVED:
            raise SystemExit(f"bad --name {a.name!r}: lower case [a-z][a-z0-9_]*, not {sorted(RESERVED)}")
        if not MODEL_RE.fullmatch(a.model):
            raise SystemExit(f"bad --model {a.model!r}: letters, digits and . _ / + - only")
    steps, bad, n = validate(a.inputs, a.gated)
    if bad:
        print(f"REFUSED: {len(bad)} problem(s) in {n} row(s)", file=sys.stderr)
        for b in bad[:200]:
            print("  " + b, file=sys.stderr)
        return 1
    eval_keys = [r.race_key for r in dataset.load_races("eval")]
    missing = [rk for rk in eval_keys if rk not in steps]
    print(f"OK: {n} rows, {len(steps)} races, {sum(len(s) for s in steps.values())} steps"
          + (f"; {len(missing)} eval races have no rows (scored as silent races): {missing[:5]}..." if missing else ""))
    if a.cmd == "validate":
        return 0
    out = Path(a.out)
    if out.exists() and any(out.iterdir()) and not a.force:
        raise SystemExit(f"{out} is not empty (--force to write into it)")
    source, counts, outputs = convert(steps, out, a.name, a.model, a.condition, a.gated)
    man = {"converter": CONVERTER_VERSION, "converter_sha256": sha256(__file__), "source": source,
           "gated": a.gated, "condition": a.condition,
           "inputs": {str(Path(p)): sha256(p) for p in a.inputs}, "counts": counts,
           "eval_races_without_rows": missing, "outputs_sha256": outputs,
           "score": f"uv run python -I -B src/scoring/metrics_v1.py SCORE_DIR --lines {out}/*.jsonl {SCORE_ARGS}"
                    + (f" --gated {source}" if a.gated else ""),
           "score_note": "the baseline scoring command; replace --embed with --embed-fake for mock runs only, or with "
                         "--no-text without the team's Whisper transcripts (docs/data.md section 5)"}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {counts['lines']} lines, {counts['steps']} steps ({counts['silent_steps']} silent), "
          f"{counts['races']} races to {out} as source {source}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
