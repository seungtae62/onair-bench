"""One-command, reproducible scoring of a commentary run.

Usage:
    uv run python -I -B src/scoring/score_run.py RUN_DIR [--lines FILE ...]   # score -> RUN_DIR/scoring/<ts>/
    uv run python -I -B src/scoring/score_run.py --verify RUN_DIR/scoring/<ts>  # replicate, re-run, compare

Extractor labels (rule sets), headline first: <primary> = src/claims --version <primary> (--primary, default
PRIMARY), v2 = src/claims --version v2, v1a = commentary/_v1a_snapshot; written to inputs/run_config.json. Human and
model claims are always compared within one label. summary.* also reports premature finish calls (assertive wins /
finish_rank before G1F / before the official finish, with how many named the right horse), same rule for every source.

Paths: every path inside the outputs is relative to the scoring dir, so the scoring dir can be moved or renamed.
Provenance paths in manifest.json and verify_report.json are relative to the project root; fields ending in _abs
are informational absolute paths. The captions symlink and the human reference runs need the project in place.
Every step runs as `python -I -B` from the snapshot with cwd = the scoring dir:
  code/            snapshot of src/claims (code/claims, used by v3 and v2), commentary/_v1a_snapshot
                   (code/claims_v1a) and src/scoring (+ code/SHA256SUMS; the manifest holds the authoritative hashes)
  inputs/lines/    copies of the commentary line files
  data/processed/  copies of the 8 processed files the steps read (records, timeline, video index, human claims)
  data/interim/captions -> <project>/data/interim/captions   symlink (YouTube ASR text, not copied); the extractor
                   reads every caption file for its common-token list, so each one is hashed in the manifest
  claims/<label>/{live,content}.claims.jsonl   live = t_video as given (chunk end + latency), content = t_chunk_end
  scores/<label>/{live,content}/, scores/human_<label>/   score.py outputs (human = frozen claims, same scorer)
  summary.json / summary.csv   per label x timing x source: order / finish / trend = in-race window (0 <= t_race <=
                   winner + 2 s, v0; order is the headline), inrace_all_predicates = all checkable predicates in that
                   window, alltimes_all_predicates = checkpoint v0 over all claim times (= all_v0 of the 1828 smoke run)
  sweep_order.csv  in-race order / all-predicate precision by lag_max 0-10 s (Wilson 95%); finish_claims_timing.csv;
                   commands.txt; logs/ (stdout and file-access audit per step)
  NOTICE.txt       the copied human claims and their verdicts contain KRA broadcast caption excerpts
  manifest.json    status, rule sets, code / input / output SHA-256, every file read (external reads listed),
                   environment, human reference check; its own SHA-256 is written next to the dir as <ts>.sha256
--verify checks code (against the manifest; unlisted files fail), inputs and the reference hashes, rebuilds a
replica (code, inputs, data) in <ts>/verify/<vts>/, re-runs every step there and compares each output byte for byte
(exit status 1 on any difference); it prints the manifest SHA-256 to compare with results/runs.md.
"""

import argparse
import hashlib
import json
import os
import platform
import re
import runpy
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
LINE_RE = re.compile(r"^\d+-\d{8}-\d{2}\.(?!.*-stream\.jsonl$).+\.jsonl$")  # skip stub-oracle streams (review S1)
SNAP_SOURCES = {"claims": "src/claims", "claims_v1a": "commentary/_v1a_snapshot"}  # code/<key>/ <- project path
PRIMARY = "v3.3"  # headline label (--primary); v3 / v3.1 / v3.2 are superseded
REF_RUNS = {"v3.3": "results/20261120-2157-score-human-v3.3-s1", "v2": "results/20261120-2157-score-human-v2-s1",
            "v1a": "results/20261120-2157-score-human-v1a-s1"}  # human reference runs, scorer-v1 (None if missing)
FROZEN_SNAPSHOTS = {"v3.3": "results/20261120-2143-claims-v3.3/code_sha256.txt",  # frozen src/claims snapshots
                    "v3.4": "results/20261120-2157-claims-v3.4/code_sha256.txt"}  # (v3.4 reproduces v3.3)
RUN_CONFIG = "inputs/run_config.json"  # labels used by the pipeline (written by create, replayed by --verify)
NOTICE = ("This scoring dir contains KRA broadcast caption excerpts (human claim texts copied from data/processed/claims "
          "and repeated in verdicts / examples, and a symlink to the YouTube ASR captions). Not for redistribution.")
BASE_DATA = ["data/processed/records/runners.csv", "data/processed/records/races.csv",
             "data/processed/records/checkpoints.csv", "data/processed/checkpoint_timeline.csv",
             "data/processed/video_index.csv"]


def human_claims(label):
    return f"data/processed/claims/human_asr_{label}.jsonl"


def labels(primary=PRIMARY):
    """label -> {code, args, human_claims, reference_run}, headline first: <primary> = src/claims --version <primary>,
    v2 = src/claims --version v2, v1a = commentary/_v1a_snapshot (predates --version)."""
    spec = {primary: ("claims", ["--version", primary])}
    spec.update({k: v for k, v in {"v2": ("claims", ["--version", "v2"]), "v1a": ("claims_v1a", [])}.items()
                 if k not in spec})
    return {lab: {"code": code, "args": args, "human_claims": human_claims(lab), "reference_run": REF_RUNS.get(lab)}
            for lab, (code, args) in spec.items()}


def load_config():
    return json.loads(Path(RUN_CONFIG).read_text())
DATA_LINK = "data/interim/captions"
SCORING_FILES = ["truth.py", "judge.py", "score.py", "content_time.py", "compare.py", "score_run.py",
                 "test_scoring.py", "fixtures/claims_fixture.jsonl"]
STAGED = {"code", "inputs", "data", "verify", "manifest.json", "NOTICE.txt"}  # not outputs
TIMINGS = ["live", "content"]
SWEEP_LAGS = [0, 1, 2, 3, 4, 5, 6, 8, 10]
ORDER = ["leads", "rank", "top_k", "ahead_of", "last"]
TREND = ["gaining", "fading"]
FINISH = ["wins", "finish_rank"]
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def access(mode, flags):
    """'r' or 'w' for an audit 'open' event; os.open passes mode None and the os.O_* flags."""
    if mode is None:
        return "w" if isinstance(flags, int) and flags & WRITE_FLAGS else "r"
    return "w" if any(ch in str(mode) for ch in "wax+") else "r"


# ------------------------------------------------------------------ step wrapper (runs inside the snapshot)


def cmd_exec(audit, script, args):
    """Run SCRIPT as __main__ and log the files it opens: paths below the cwd relative to it (code/ and bytecode
    skipped), anything else outside the Python installation as EXTERNAL with its absolute path."""
    cwd = os.getcwd()
    prefixes = tuple({os.path.abspath(p) + os.sep for p in (sys.prefix, sys.base_prefix, sys.exec_prefix)})
    opened = []

    def hook(event, a):
        if event == "open" and isinstance(a[0], (str, bytes, os.PathLike)):
            opened.append((os.fsdecode(a[0]), access(a[1], a[2] if len(a) > 2 else None)))

    sys.addaudithook(hook)
    sys.argv = [script, *args]
    code = 0
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    seen, rows = set(), []
    for p, rw in opened:
        ap = os.path.abspath(p)
        if ap.startswith(cwd + os.sep):
            rel = os.path.relpath(ap, cwd)
            row = None if rel.startswith("code" + os.sep) or "__pycache__" in rel else f"{rw}\t{rel}"
        elif ap.startswith((*prefixes, "/dev/", "/proc/")):
            row = None
        else:
            row = f"{rw}\tEXTERNAL\t{ap}"
        if row and row not in seen:
            seen.add(row)
            rows.append(row)
    Path(audit).write_text("".join(r + "\n" for r in rows))
    sys.exit(code)


def cmd_pipeline():
    """All scoring steps, run from code/ with cwd = the scoring dir (or a verify replica); relative paths only."""
    lines = [str(p) for p in sorted(Path("inputs/lines").glob("*.jsonl"))]
    Path("logs").mkdir(exist_ok=True)
    done = []

    def step(name, script, args):
        argv = ["-I", "-B", "code/scoring/score_run.py", "_exec", f"logs/{name}.audit", script, *args]
        with open(f"logs/{name}.log", "w") as log:
            rc = subprocess.run([sys.executable, *argv], stdout=log, stderr=subprocess.STDOUT, check=False).returncode
        done.append("python " + " ".join(argv))
        if rc:
            raise SystemExit(f"step {name} failed (rc {rc}), see logs/{name}.log")

    for ver, lab in load_config()["labels"].items():
        Path(f"claims/{ver}").mkdir(parents=True, exist_ok=True)
        live, content = f"claims/{ver}/live.claims.jsonl", f"claims/{ver}/content.claims.jsonl"
        step(f"extract_{ver}", f"code/{lab['code']}/extract.py", [*lab["args"], "--lines", *lines, "--out", live])
        step(f"content_{ver}", "code/scoring/content_time.py", [live, *lines, content])
        for timing, path in (("live", live), ("content", content)):
            if Path(path).stat().st_size:
                step(f"score_{ver}_{timing}", "code/scoring/score.py",
                     [path, f"scores/{ver}/{timing}", "--proc", "data/processed"])
        step(f"score_human_{ver}", "code/scoring/score.py",
             [lab["human_claims"], f"scores/human_{ver}", "--no-sweep", "--proc", "data/processed"])
    step("summarize", "code/scoring/score_run.py", ["_summarize"])
    Path("commands.txt").write_text("# cwd = the scoring dir; python = the interpreter recorded in manifest.json\n"
                                    + "".join(c + "\n" for c in done))


# ------------------------------------------------------------------ summary (runs inside the snapshot)


def load_scored_claims(path, truth):
    """Claims as score.py scores them: read, then the phase-switch rule (same function, same defaults)."""
    sys.path.insert(0, str(HERE.parent))
    from score import apply_switch_rule, read_claims
    return apply_switch_rule(read_claims(path), truth) if Path(path).stat().st_size else []


def cmd_summarize():
    sys.path.insert(0, str(HERE.parent))
    import pandas as pd
    from judge import judge_checkpoint
    from score import wilson
    from truth import load_truth

    truth = load_truth(Path("data/processed"))

    def pr(x):
        s, c = int((x == "supported").sum()), int((x == "contradicted").sum())
        lo, hi = wilson(s, s + c)
        return {"supported": s, "verifiable": s + c, "precision": round(s / (s + c), 4) if s + c else None,
                "wilson95": [lo, hi]}

    cfg = load_config()
    rows, sweep, fin = [], [], []
    for ver in cfg["labels"]:
        races = set()
        for timing in TIMINGS:
            path = Path(f"claims/{ver}/{timing}.claims.jsonl")
            claims = load_scored_claims(path, truth)
            races |= {c["race_key"] for c in claims}
            mfile = Path(f"scores/{ver}/{timing}/metrics.json")
            srcs = json.loads(mfile.read_text())["sources"] if mfile.exists() else {}
            if not srcs:
                rows.append({"version": ver, "timing": timing, "source": "(no claims)", "n_claims": 0})
            for src, s in srcs.items():
                h, w = s["headline"], s["in_race_window"]
                rows.append({"version": ver, "timing": timing, "source": src, "n_claims": s["n_claims_total"],
                             "order": h["order"], "finish": h["finish"], "trend": h["trend"],
                             "trend_chance": h["trend_chance"],
                             "order_strict": h["sensitivity"]["order_strict_no_ties"],
                             "order_excl_align_not_ok": h["sensitivity"]["order_excl_align_not_ok"],
                             "order_excl_post_switch": h["sensitivity"]["order_excl_post_switch"],
                             "post_finish_placing_calls": h["post_finish_placing_calls"],
                             "order_incl_post_finish": h["sensitivity"]["order_incl_post_finish"],
                             "premature_finish_calls": h["premature_finish_calls"],
                             "post_switch_rule": h["post_switch_rule"], "switch_times": s["switch_times"],
                             "inrace_all_predicates": w["checkpoint_v0"]["all"],
                             "alltimes_all_predicates": s["checkpoint_v0"],
                             "order_continuous_upper_bound": w["continuous_window"]["order"]})
            for c in claims:
                rt = truth.get(c["race_key"])
                c["_t"] = c["t_video"] - rt.start_offset_s if rt and rt.start_offset_s is not None else None
            for src in sorted({c["source"] for c in claims}):
                cs = [c for c in claims if c["source"] == src]
                for lag in SWEEP_LAGS:
                    vd = [judge_checkpoint(c, truth.get(c["race_key"]), lag, 1.0)["verdict"] for c in cs]
                    for name, preds in (("order", ORDER), ("inrace_all_predicates", ORDER + TREND + FINISH)):
                        sel = pd.Series([v for v, c in zip(vd, cs) if c["predicate"] in preds and c["_t"] is not None
                                         and 0 <= c["_t"] <= truth[c["race_key"]].win_time + 2.0
                                         and not (c["predicate"] in ORDER and c["_t"] >= truth[c["race_key"]].win_time - 1e-6)],
                                        dtype=object)
                        p = pr(sel)
                        sweep.append({"version": ver, "timing": timing, "source": src, "lag_max": lag,
                                      "lead_max": 1.0, "set": name,
                                      **{k: p[k] for k in ("supported", "verifiable", "precision")},
                                      "wilson95": f"{p['wilson95'][0]}-{p['wilson95'][1]}"})
                for c in cs:
                    if c["predicate"] in FINISH:
                        rt = truth[c["race_key"]]
                        v = judge_checkpoint(c, rt)
                        fin.append({"version": ver, "timing": timing, "source": src, "race_key": c["race_key"],
                                    "t_video": c["t_video"], "t_race": round(c["_t"], 2),
                                    "official_finish_t_race": rt.win_time,
                                    "before_official_finish": c["_t"] < rt.win_time, "predicate": c["predicate"],
                                    "subject": c["subject"], "k": c.get("k"), "text": c["text"],
                                    "verdict": v["verdict"], "reason": v["reason"]})
        hv = pd.read_csv(f"scores/human_{ver}/verdicts.csv")
        hm = json.loads(Path(f"scores/human_{ver}/metrics.json").read_text())["sources"]["human_asr"]["headline"]
        same = hv[hv.race_key.isin(races) & hv.in_race_window]
        rows.append({"version": ver, "timing": "human caption time", "source": "human_asr (all races)",
                     "order": hm["order"], "finish": hm["finish"], "trend": hm["trend"],
                     "trend_chance": hm["trend_chance"], "order_strict": hm["sensitivity"]["order_strict_no_ties"],
                     "order_excl_align_not_ok": hm["sensitivity"]["order_excl_align_not_ok"],
                     "order_excl_post_switch": hm["sensitivity"]["order_excl_post_switch"],
                     "post_finish_placing_calls": hm["post_finish_placing_calls"],
                     "order_incl_post_finish": hm["sensitivity"]["order_incl_post_finish"],
                     "premature_finish_calls": hm["premature_finish_calls"],
                     "post_switch_rule": hm["post_switch_rule"],
                     "reference_run": cfg["labels"][ver]["reference_run"]})
        rows.append({"version": ver, "timing": "human caption time", "source": "human_asr (same races)",
                     "races": sorted(races), "order": pr(same[same.predicate.isin(ORDER)].v0_verdict),
                     "finish": pr(same[same.predicate.isin(FINISH)].v0_verdict),
                     "trend": pr(same[same.predicate.isin(TREND)].v0_verdict),
                     "order_continuous_upper_bound": pr(same[same.predicate.isin(ORDER)].cont_verdict)})
    notes = {
        "order / finish / trend": "in-race window (0 <= t_race <= winner time + 2 s), checkpoint v0, lag 3 / lead 1; "
                                  "order is the headline and keeps only order claims spoken before the official "
                                  "winner time (universal post-finish order gate, scorer-v1); trend is printed with "
                                  "trend_chance",
        "post_finish_placing_calls": "order claims spoken from the winner time to winner + 2 s (judged at FIN, not in "
                                     "the headline)",
        "order_incl_post_finish": "sensitivity: the order headline before the gate (window up to winner + 2 s)",
        "switch_times": "switch_times.csv: per label, timing, source and race the extractor's phase-switch times "
                        "(distinct switch_t_video of tagged claims) and the first assertive wins / finish call. "
                        "post_switch_rule 'premature' counts claims behind a switch before G1F; "
                        "premature_finish_calls counts early calls; they differ because past-tense calls never switch",
        "scorer_version": "scorer-v1 (metrics.json scorer_version)",
        "order_excl_post_switch": "sensitivity that ignores the v3.2 switch rule: order without any post_switch / "
                                  "running_only claim",
        "post_switch_rule": "v3.2 rule (score.apply_switch_rule), same for human and model: switch before the G1F "
                            "leader time = premature, running reading (alt_predicate, running_only kept) judged in "
                            "the headline only while the claim itself is before the official winner time (strict "
                            "guard, no pad); otherwise finish reading (after-finish guard counted), running_only "
                            "dropped; counts per branch",
        "order_strict": "same as order without abreast groups", "order_excl_align_not_ok":
            "same as order without the align_ok=false races (footnote)",
        "inrace_all_predicates": "all checkable predicates (order + trend + finish) in the in-race window",
        "alltimes_all_predicates": "checkpoint v0 over all claim times (all_v0 in results/20261120-1828-score-smoke-gemini)",
        "order_continuous_upper_bound": "in-race order under the continuous truth, any time in [t-3, t+1] (lenient)",
        "premature_before_G1F / premature_before_finish": "assertive wins / finish_rank claims spoken at 0 <= t_race < "
            "G1F leader time / < official finish (the G1F set included), as n / all finish claims of the source, with "
            "how many named the right horse (correct) or the wrong one (wrong); same rule for human and model",
        "versions": f"headline label {cfg['headline']}; {', '.join(f'{k} = code/{v['code']} {' '.join(v['args'])}'.strip() for k, v in cfg['labels'].items())}",
        "sweep_order.csv": "sets 'order' and 'inrace_all_predicates', both in the in-race window"}
    Path("summary.json").write_text(json.dumps({"notes": notes, "rows": rows}, indent=1, ensure_ascii=False) + "\n")
    cell = lambda x: f"{x['supported']}/{x['verifiable']}" if isinstance(x, dict) else ""
    cols = ["order", "post_finish_placing_calls", "order_incl_post_finish", "finish", "trend",
            "order_excl_post_switch", "order_strict", "order_excl_align_not_ok", "inrace_all_predicates",
            "alltimes_all_predicates", "order_continuous_upper_bound"]
    def pcell(r, key):
        pf = r.get("premature_finish_calls")
        if not pf:
            return ""
        x = pf[key]
        return f"{x['n']}/{pf['finish_claims']} ({x['correct']} correct, {x['wrong']} wrong, {x['unresolved']} unresolved)"

    def scell(r):
        sr = r.get("post_switch_rule")
        if not sr:
            return ""
        p, f = sr["premature_switch"], sr["finish_call"]
        return (f"{sr['post_switch']} tagged: premature {p['n']} (reinterpreted {p['reinterpreted']}, running-only "
                f"kept {p['running_only_kept']}); finish {f['n']} (after-finish guard {f['after_finish_guard']}, "
                f"running-only dropped {f['running_only_dropped']})")

    flat = [{"version": r["version"], "timing": r["timing"], "source": r["source"],
             "n_claims": "" if r.get("n_claims") is None else r["n_claims"], "order": cell(r.get("order")),
             "premature_before_G1F": pcell(r, "before_G1F"), "premature_before_finish": pcell(r, "before_finish"),
             "post_switch_rule": scell(r),
             **{c: cell(r.get(c)) for c in cols if c != "order"}, "trend_chance": r.get("trend_chance")}
            for r in rows]
    pd.DataFrame(flat).to_csv("summary.csv", index=False)
    pd.DataFrame(sweep).to_csv("sweep_order.csv", index=False)
    st = []
    for ver in cfg["labels"]:
        for timing in TIMINGS:
            f = Path(f"scores/{ver}/{timing}/switch_times.csv")
            if f.exists() and f.stat().st_size > 1:
                st.append(pd.read_csv(f).assign(version=ver, timing=timing))
        f = Path(f"scores/human_{ver}/switch_times.csv")
        if f.exists():
            st.append(pd.read_csv(f).assign(version=ver, timing="human caption time"))
    pd.concat(st, ignore_index=True).to_csv("switch_times.csv", index=False)
    pd.DataFrame(fin, columns=["version", "timing", "source", "race_key", "t_video", "t_race",
                               "official_finish_t_race", "before_official_finish", "predicate", "subject", "k",
                               "text", "verdict", "reason"]).to_csv("finish_claims_timing.csv", index=False)
    print(pd.DataFrame(flat).to_string(index=False))


# ------------------------------------------------------------------ create / verify (live code)


def rel_project(p, project):
    """Path relative to the project root when inside it (provenance), else absolute."""
    p = Path(p).resolve()
    return str(p.relative_to(project)) if p.is_relative_to(project) else str(p)


def snapshot(project, out):
    sources = {}
    for key, src in SNAP_SOURCES.items():
        for p in sorted((project / src).glob("*.py")):
            sources[f"code/{key}/{p.name}"] = p
    for name in SCORING_FILES:
        sources[f"code/scoring/{name}"] = project / "src/scoring" / name
    for rel, p in sources.items():
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, out / rel)
    sums = {rel: sha256(out / rel) for rel in sorted(sources)}
    (out / "code/SHA256SUMS").write_text("".join(f"{h}  {rel}\n" for rel, h in sums.items()))
    return {rel: {"from": rel_project(sources[rel], project), "sha256": h} for rel, h in sums.items()}


def rulesets(code, labs):
    return {v: {"extract": f"code/{lab['code']}/extract.py", "args": lab["args"],
                "extract_sha256": code[f"code/{lab['code']}/extract.py"]["sha256"],
                "names_sha256": code[f"code/{lab['code']}/names.py"]["sha256"],
                "from": code[f"code/{lab['code']}/extract.py"]["from"], "human_claims": lab["human_claims"],
                "human_reference_run": lab["reference_run"]}
            for v, lab in labs.items()}


def stage_inputs(project, out, lines, cfg):
    (out / RUN_CONFIG).parent.mkdir(parents=True, exist_ok=True)
    (out / RUN_CONFIG).write_text(json.dumps(cfg, indent=1) + "\n")
    line_files = {}
    for p in lines:
        dst = out / "inputs/lines" / p.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        line_files[str(dst.relative_to(out))] = {"from": rel_project(p, project), "sha256": sha256(dst)}
    data_files = {}
    for rel in [*BASE_DATA, *(lab["human_claims"] for lab in cfg["labels"].values())]:
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(project / rel, out / rel)
        data_files[rel] = sha256(out / rel)
    (out / DATA_LINK).parent.mkdir(parents=True, exist_ok=True)
    (out / DATA_LINK).symlink_to(project / DATA_LINK)
    (out / "NOTICE.txt").write_text(NOTICE + "\n")
    return line_files, data_files


def run_pipeline(cwd):
    argv = [sys.executable, "-I", "-B", "code/scoring/score_run.py", "_pipeline"]
    with open(cwd / "pipeline.log", "w") as log:
        rc = subprocess.run(argv, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    if rc:
        raise SystemExit(f"pipeline failed (rc {rc}), see {cwd / 'pipeline.log'}")
    return argv


def outputs(root):
    return {str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p.relative_to(root).parts[0] not in STAGED}


def reads(cwd):
    """Files read by the steps (from the audit logs): data files below the scoring dir and external files."""
    data, external = {}, {}
    for audit in sorted((cwd / "logs").glob("*.audit")):
        for row in audit.read_text().splitlines():
            parts = row.split("\t")
            if parts[0] != "r":
                continue
            if parts[1] == "EXTERNAL":
                p = Path(parts[2])
                external[str(p)] = sha256(p) if p.is_file() else None
            elif parts[1].startswith("data" + os.sep):
                data[parts[1]] = sha256(cwd / parts[1])
    return dict(sorted(data.items())), dict(sorted(external.items()))


def env_info(project):
    import numpy
    import pandas
    lock = project / "uv.lock"
    return {"python": sys.version, "executable_abs": sys.executable, "platform": platform.platform(),
            "pandas": pandas.__version__, "numpy": numpy.__version__,
            "uv_lock_sha256": sha256(lock) if lock.exists() else None}


def human_reference_check(project, scores_root, labs):
    """In-run human scores (same snapshot scorer) vs the reference runs; reported, not an output. The reference is
    stored relative to the project root and resolved against the project this script lives in."""
    out = {}
    for ver, lab in labs.items():
        if not lab["reference_run"]:
            out[ver] = {"reference": None, "sha256": None, "match": None, "in_run": None}
            continue
        rel = f"{lab['reference_run']}/metrics.json"
        ref = project / rel
        got = json.loads((scores_root / f"scores/human_{ver}/metrics.json").read_text())["sources"]["human_asr"]
        exp = json.loads(ref.read_text())["sources"]["human_asr"] if ref.exists() else None
        keys = ("order", "finish", "trend")
        out[ver] = {"reference": rel, "sha256": sha256(ref) if ref.exists() else None,
                    "match": exp is not None and all(
                        (got["headline"][k]["supported"], got["headline"][k]["verifiable"])
                        == (exp["headline"][k]["supported"], exp["headline"][k]["verifiable"]) for k in keys),
                    "in_run": {k: f"{got['headline'][k]['supported']}/{got['headline'][k]['verifiable']}"
                               for k in keys}}
    return out


def extractor_guard(project, out, primary):
    """Refuse unless code/claims (extract.py, names.py) equals a frozen extractor snapshot AND the snapshot's
    `--version <primary>` human output byte-matches data/processed/claims/human_asr_<primary>.jsonl."""
    got = {f: sha256(out / "code/claims" / f) for f in ("extract.py", "names.py")}
    matched = []
    for name, rel in FROZEN_SNAPSHOTS.items():
        rows = dict(reversed(line.split(None, 1)) for line in (project / rel).read_text().splitlines() if line.strip())
        if all(rows.get(f) == h for f, h in got.items()):
            matched.append(name)
    res = {"code_sha256": got, "frozen_snapshots_matched": matched,
           "frozen_snapshot_lists": {n: FROZEN_SNAPSHOTS[n] for n in matched}}
    if not matched:
        raise SystemExit(f"code/claims is not a frozen extractor snapshot ({got}); refusing")
    guard_out = f"inputs/guard/human_{primary}.jsonl"
    (out / guard_out).parent.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, "-I", "-B", "code/claims/extract.py", "--version", primary, "--out", guard_out]
    with open(out / "inputs/guard/extract.log", "w") as log:
        rc = subprocess.run(argv, cwd=out, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    ref = out / human_claims(primary)
    res.update({"human_output": guard_out, "human_output_sha256": sha256(out / guard_out) if rc == 0 else None,
                "human_file": human_claims(primary), "human_file_sha256": sha256(ref),
                "command": ["python", *argv[1:]]})
    res["human_output_match"] = rc == 0 and res["human_output_sha256"] == res["human_file_sha256"]
    if not res["human_output_match"]:
        raise SystemExit(f"--version {primary} human output of the snapshot does not match {human_claims(primary)} "
                         f"(rc {rc}); refusing")
    return res


def write_manifest(out, manifest):
    """Write manifest.json and its SHA-256 to <scoring>/<ts>.sha256 (outside the dir: the trust anchor)."""
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    h = sha256(out / "manifest.json")
    (out.parent / f"{out.name}.sha256").write_text(f"{h}  {out.name}/manifest.json\n")
    return h


def check_lines(lines):
    bad = [str(p) for p in lines if not p.is_file() or p.suffix != ".jsonl"]
    if bad:
        raise SystemExit(f"--lines must be existing .jsonl files: {bad}")
    names = [p.name for p in lines]
    if len(set(names)) != len(names):
        raise SystemExit("line files must have distinct names")


def create(run_dir, lines, primary=PRIMARY):
    project = HERE.parents[2]
    labs = labels(primary)
    missing = [lab["human_claims"] for lab in labs.values() if not (project / lab["human_claims"]).is_file()]
    if missing:
        raise SystemExit(f"human claims missing for the labels: {missing}")
    cfg = {"headline": primary, "labels": labs}
    run_dir = Path(run_dir).resolve()
    lines = [Path(p).resolve() for p in lines] if lines else sorted(
        p for p in run_dir.iterdir() if p.is_file() and LINE_RE.match(p.name))
    if not lines:
        raise SystemExit(f"no line files in {run_dir}")
    check_lines(lines)
    out = run_dir / "scoring" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    manifest = {"status": "running", "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "project_root_abs": str(project), "run_dir": rel_project(run_dir, project),
                "scoring_dir": rel_project(out, project),
                "invocation": ["python", "-I", "-B", rel_project(HERE, project), rel_project(run_dir, project),
                               "--lines", *(rel_project(p, project) for p in lines)],
                "headline_label": primary, "notice": NOTICE}
    write_manifest(out, manifest)
    try:
        code = snapshot(project, out)
        line_files, data_files = stage_inputs(project, out, lines, cfg)
        manifest["extractor_guard"] = guard = extractor_guard(project, out, primary)
        argv = run_pipeline(out)
        data_read, external = reads(out)
        manifest.update({
            "status": "ok", "pipeline_argv": ["python", *argv[1:]], "cwd": "the scoring dir (verify: a replica)",
            "env": env_info(project), "rulesets": rulesets(code, labs), "code": code,
            "inputs": {"run_config": {RUN_CONFIG: sha256(out / RUN_CONFIG)}, "line_files": line_files,
                       "data_files": data_files, "data_read": data_read, "external_reads": external},
            "data_link": {"path": DATA_LINK, "target_abs": str(project / DATA_LINK),
                          "note": "absolute symlink: the project must stay at project_root_abs for re-runs. Only the "
                                  "caption folder (about 0.9 MB of YouTube ASR text) is linked; cp -L of the scoring "
                                  "dir pulls it in. Linking all of data/ instead would pull in 4.9 GB (data/raw)."},
            "scorer_version": json.loads((out / f"scores/human_{primary}/metrics.json").read_text())["scorer_version"],
            "human_reference_check": human_reference_check(project, out, labs),
            "outputs": outputs(out),
            "verify": f"uv run python -I -B {rel_project(HERE, project)} --verify {rel_project(out, project)}",
        })
    except BaseException as e:
        manifest.update({"status": "failed", "error": repr(e)})
        write_manifest(out, manifest)
        raise
    h = write_manifest(out, manifest)
    print((out / "summary.csv").read_text())
    print(f"extractor guard: code matches frozen {guard['frozen_snapshots_matched']}, --version {primary} human "
          f"output matches {guard['human_file']}")
    print(f"scoring dir: {out}\nmanifest sha256: {h} (also in {out.parent / (out.name + '.sha256')})\n"
          f"human reference check: { {v: c['match'] for v, c in manifest['human_reference_check'].items()} }"
          f"\nexternal reads: {len(external)}\nverify with: {manifest['verify']}")
    return out


def check_code(s, m):
    """Code files vs the manifest (authoritative); files under code/ that the manifest does not list fail too."""
    mismatch = [rel for rel, info in m["code"].items() if not (s / rel).is_file() or sha256(s / rel) != info["sha256"]]
    sums = "".join(f"{info['sha256']}  {rel}\n" for rel, info in sorted(m["code"].items()))
    if not (s / "code/SHA256SUMS").is_file() or (s / "code/SHA256SUMS").read_text() != sums:
        mismatch.append("code/SHA256SUMS")
    listed = set(m["code"]) | {"code/SHA256SUMS"}
    unlisted = sorted(str(p.relative_to(s)) for p in (s / "code").rglob("*")
                      if p.is_file() and str(p.relative_to(s)) not in listed)
    return mismatch, unlisted


def verify(scoring_dir):
    project = HERE.parents[2]
    s = Path(scoring_dir).resolve()
    m = json.loads((s / "manifest.json").read_text())
    msha = sha256(s / "manifest.json")
    side = s.parent / f"{s.name}.sha256"
    print(f"manifest sha256: {msha} (compare with results/runs.md)")
    if m.get("status") != "ok":
        raise SystemExit(f"manifest status is {m.get('status')!r}: nothing to verify")
    report = {"scoring_dir": rel_project(s, project), "scoring_dir_abs": str(s), "manifest_sha256": msha,
              "manifest_sha256_file": side.read_text().split()[0] if side.is_file() else None}
    # None = no sidecar (older dirs): compare with runs.md by hand; False = sidecar disagrees: fail
    report["manifest_sha256_file_match"] = None if not side.is_file() else report["manifest_sha256_file"] == msha
    report["code_mismatch"], report["code_unlisted"] = check_code(s, m)
    inp = m["inputs"]
    report["input_mismatch"] = (
        [rel for rel, h in inp["run_config"].items() if sha256(s / rel) != h]
        + [rel for rel, info in inp["line_files"].items() if sha256(s / rel) != info["sha256"]]
        + [rel for rel, h in {**inp["data_files"], **inp["data_read"]}.items() if sha256(s / rel) != h])
    # environment files (e.g. /sys/fs/cgroup/cpu.max, zoneinfo): a changed hash is reported, not fatal; a new or
    # missing external read changes the audit logs, which are compared as outputs
    report["external_changed"] = [p for p, h in inp["external_reads"].items()
                                  if h is not None and (not Path(p).is_file() or sha256(p) != h)]
    report["note_external"] = ("audit logs, compared byte for byte as outputs, list the EXTERNAL environment files "
                               "read (e.g. /sys/fs/cgroup/cpu.max, zoneinfo); on another machine verify can fail "
                               "on them even when every score is identical")
    report["reference_mismatch"] = [c["reference"] for c in m["human_reference_check"].values()
                                    if c["reference"] and (not (project / c["reference"]).is_file()
                                                           or sha256(project / c["reference"]) != c["sha256"])]
    v = s / "verify" / time.strftime("%Y%m%d-%H%M%S")
    v.mkdir(parents=True)
    for part in ("code", "inputs", "data"):
        shutil.copytree(s / part, v / part, symlinks=True)
    run_pipeline(v)
    got = outputs(v)
    report["missing"] = [rel for rel in m["outputs"] if rel not in got]
    report["output_mismatch"] = [rel for rel, h in m["outputs"].items() if rel in got and got[rel] != h]
    report["extra"] = sorted(set(got) - set(m["outputs"]))
    report["n_outputs_compared"] = len(m["outputs"])
    labs = json.loads((s / RUN_CONFIG).read_text())["labels"]
    report["human_reference_check"] = {k: c["match"] for k, c in human_reference_check(project, v, labs).items()}
    now = env_info(project)  # informational: outputs decide
    report["env_differences"] = {k: [m["env"].get(k), now[k]] for k in now if m["env"].get(k) != now[k]}
    report["ok"] = report["manifest_sha256_file_match"] is not False and not any(
        report[k] for k in ("code_mismatch", "code_unlisted", "input_mismatch", "reference_mismatch",
                            "output_mismatch", "missing", "extra"))
    (v / "verify_report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    sys.exit(0 if report["ok"] else 1)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_exec":
        return cmd_exec(sys.argv[2], sys.argv[3], sys.argv[4:])
    if len(sys.argv) > 1 and sys.argv[1] == "_pipeline":
        return cmd_pipeline()
    if len(sys.argv) > 1 and sys.argv[1] == "_summarize":
        return cmd_summarize()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", nargs="?")
    ap.add_argument("--lines", nargs="+", help="line files (default: RUN_DIR/<race_key>.*.jsonl, not *-stream.jsonl)")
    ap.add_argument("--verify", metavar="SCORING_DIR")
    ap.add_argument("--primary", default=PRIMARY, help=f"headline extractor label (default {PRIMARY})")
    a = ap.parse_args()
    if a.verify:
        return verify(a.verify)
    if not a.run_dir:
        ap.error("RUN_DIR or --verify is required")
    create(a.run_dir, a.lines, a.primary)


if __name__ == "__main__":
    main()
