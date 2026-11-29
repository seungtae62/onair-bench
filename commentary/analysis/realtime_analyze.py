"""Analysis of a realtime matrix (commentary/realtime_matrix.py output): realtime metrics per variant over races, plus
the claims of every finished run scored in ONE src/scoring/score_run.py pass.

Writes a new dir results/<ts>-realtime-analysis-<matrix name>/ (never touches the matrix dir):
  virtual_run/<race>.<model>.<mode>.<cond>[.<extras>]-<policy>-<chunk_s>.jsonl   line files of the included runs,
                   source rewritten to the variant label <model>/<mode>/<cond>[+<extras>]/<policy>-<chunk_s> so one
                   variant is one scorer source over all races (file names match score_run LINE_RE);
                   virtual_run/scoring/<ts>/ is score_run's own reproducible scoring dir
                   model = model id without the vendor prefix (none for sys systems without an LLM); mode = vlm |
                   pipeline | hybrid | sys-<name> (run.py sys:<name>:<cond> jobs); extras, in this order:
                   stream kind for pipeline / hybrid (oracle | real-assumed-<vision latency>s | real-measured =
                   t_available gate), fps<n> when not 4, tiles<grid>, conf (--confidence), opt-<key>-<value> per
                   --sys-opt (sys jobs; sorted); e.g.
                   gemini-3.5-flash-lite/hybrid/masked+real-assumed-1.5s/overlap-2.5
  provenance.json  per line file: matrix run dir, sha256 of the original and of the copy, original source, run
                   status, verify result; excluded runs with the reason
  summary.json / summary.md   per variant: realtime block over races and the scored claims (headline label, live =
                   emission time, content = shown-window end; claims outside the in-race window counted)
  command.txt, score_run.log
Included: runs with status done and a PASS verify report (<run>.verify.json next to it, as the matrix driver writes).
Standard library only (score_run runs in the project environment through uv).

Usage (from the project root):
  uv run python -I commentary/analysis/realtime_analyze.py results/<matrix dir> [--primary v3.3] [--out DIR]
      [--allow-unverified] [--no-score]
"""

import argparse
import csv
import hashlib
import json
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCORE_RUN = ROOT / "src" / "scoring" / "score_run.py"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rows(path):
    p = Path(path)
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


DEFAULT_FPS = 4.0  # run.py --fps default: left out of the label


def stream_kind(cfg):
    """oracle (official-checkpoint stub), real-measured (t_available gate) or real-assumed-<latency>s."""
    st = cfg.get("stream") or {}
    gate = st.get("gate") or {}
    if st.get("stub"):
        return "oracle"
    if gate.get("kind") == "t_available" or gate.get("basis") == "measured":
        return "real-measured"
    return f"real-assumed-{gate['latency_s']:.1f}s" if gate.get("latency_s") is not None else "real-assumed"


def job_parts(job):
    """(mode, condition, stem mode) of a config job: vlm:ticker -> (vlm, ticker, vlm); sys:<name>:<cond> ->
    (sys-<name>, cond, sys-<name>), as run.py names the files."""
    if job.startswith("sys:"):
        _, name, cond = job.split(":")
        return f"sys-{name}", cond, f"sys-{name}"
    mode, _, cond = job.partition(":")
    return mode, cond, mode


def opt_tag(item):
    k, _, v = item.partition("=")
    return "opt-" + re.sub(r"[^A-Za-z0-9._]+", "", k.replace(".", "-")) + "-" + re.sub(r"[^A-Za-z0-9.]+", "", v)


def variant_of(cfg):
    """Labels of one matrix run: source <model>/<mode>/<cond>[+extras]/<policy>-<chunk_s> and the line-file tag."""
    mode, cond, _ = job_parts(cfg["jobs"][0])
    sysinfo = (cfg.get("systems") or {}).get(cfg["jobs"][0].rpartition(":")[0]) if mode.startswith("sys-") else None
    model = (cfg.get("model") or "unknown-model").split("/")[-1]
    if sysinfo is not None and not sysinfo.get("uses_llm", True):
        model = "none"
    stream = stream_kind(cfg) if mode in ("pipeline", "hybrid") or (sysinfo or {}).get("needs_feed") else None
    fps = cfg.get("fps", DEFAULT_FPS) if mode in ("vlm", "hybrid") or (sysinfo or {}).get("needs_frames") else None
    extras = [x for x in (stream, f"fps{fps:g}" if fps not in (None, DEFAULT_FPS) else None,
                          f"tiles{cfg['tiles']}" if cfg.get("tiles") else None,
                          "conf" if cfg.get("confidence") else None,
                          *sorted(opt_tag(o) for o in cfg.get("sys_opt") or [])) if x]
    pc = f"{cfg['realtime']}-{cfg['chunk_s']:.1f}"
    return {"policy": cfg["realtime"], "chunk_s": cfg["chunk_s"], "condition": cond, "mode": mode,
            "model": cfg.get("model"), "stream": stream, "fps": fps, "tiles": cfg.get("tiles"),
            "confidence": bool(cfg.get("confidence")),
            "source": f"{model}/{mode}/{'+'.join([cond, *extras])}/{pc}",
            "file_tag": ".".join([model, mode, cond, *extras]) + f"-{pc}"}


def discover(mdir, allow_unverified=False):
    """(included runs, excluded runs) of a matrix dir: one realtime job per run dir."""
    inc, exc = [], []
    for rd in sorted(p for p in Path(mdir).iterdir() if p.is_dir() and (p / "config.json").exists()):
        cfg = json.loads((rd / "config.json").read_text())
        met = json.loads((rd / "metrics.json").read_text()) if (rd / "metrics.json").exists() else {}
        vfile = rd.parent / f"{rd.name}.verify.json"
        try:
            verify = json.loads(vfile.read_text())["result"] if vfile.exists() else None
        except (ValueError, KeyError):
            verify = "unreadable"
        item = {"run_dir": rd, "name": rd.name, "status": met.get("status"), "verify": verify}
        why = ("not a realtime run" if not cfg.get("realtime") else
               f"{len(cfg.get('jobs', []))} jobs (expected 1)" if len(cfg.get("jobs", [])) != 1 else
               f"status {met.get('status')!r}" if met.get("status") != "done" else
               f"verify {verify}" if verify != "PASS" and not allow_unverified else None)
        if why:
            exc.append({**item, "reason": why})
            continue
        mode, cond, smode = job_parts(cfg["jobs"][0])
        stem = f"{cfg['race_key']}.{smode}.{cond}"
        inc.append({**item, "cfg": cfg, "metrics": met, "stem": stem, "race": cfg["race_key"], **variant_of(cfg)})
    return inc, exc


def build_virtual_run(inc, vdir):
    """Copy each run's line file with the variant source; returns provenance rows."""
    vdir.mkdir(parents=True)
    prov = []
    for r in inc:
        src = r["run_dir"] / f"{r['stem']}.jsonl"
        lines = rows(src)
        dst = vdir / f"{r['race']}.{r['file_tag']}.jsonl"
        if dst.exists():
            raise SystemExit(f"two runs map to {dst.name}: {r['name']}")
        dst.write_text("".join(json.dumps({**ln, "source": r["source"]}, ensure_ascii=False) + "\n" for ln in lines),
                       encoding="utf-8")
        prov.append({"file": dst.name, "sha256": sha256(dst), "from": rel(src), "from_sha256": sha256(src),
                     "original_source": sorted({ln["source"] for ln in lines}), "source": r["source"],
                     "race_key": r["race"], "run_status": r["status"], "verify": r["verify"], "n_lines": len(lines)})
    return prov


def _pct(xs, q):
    xs = sorted(xs)
    return round(xs[int(q * (len(xs) - 1))], 3) if xs else None


def _dist(xs):
    return {"p50": _pct(xs, 0.5), "p90": _pct(xs, 0.9), "max": round(max(xs), 3) if xs else None, "n": len(xs)}


def _med_max(xs):
    xs = [x for x in xs if x is not None]
    return {"median": round(statistics.median(xs), 3) if xs else None, "max": round(max(xs), 3) if xs else None,
            "n": len(xs)}


VARIANT_FIELDS = ("policy", "chunk_s", "condition", "mode", "model", "stream", "fps", "tiles", "confidence")


def realtime_table(inc):
    """Per variant over races: lags pooled over every call of every race that returned a reply (flagged calls are
    counted in n_flagged), per-race moments as median / max."""
    out = {}
    for r in inc:
        v = out.setdefault(r["source"], {**{k: r[k] for k in VARIANT_FIELDS},
                                         "races": [], "_calls": [], "_rt": [], "_mb": [], "_cost": 0.0})
        v["races"].append(r["race"])
        v["_calls"] += rows(r["run_dir"] / "calls" / f"{r['stem']}.jsonl")
        v["_rt"].append(r["metrics"]["jobs"][0]["realtime"])
        v["_mb"] += rows(r["run_dir"] / "maybe_billed.jsonl")
        v["_cost"] += r["metrics"].get("total_cost_usd") or 0.0
    for v in out.values():
        calls, rts, mb = v.pop("_calls"), v.pop("_rt"), v.pop("_mb")
        # flagged calls returned no reply, silent sys steps spoke no line: neither has an emission lag
        emitted = [c for c in calls if not c.get("flagged") and not c.get("silent")]
        crt, ert = [c["realtime"] for c in calls], [c["realtime"] for c in emitted]
        n = len(rts)
        stale = [c["t_chunk_start"] - c["realtime"]["history_last_t"] for c in calls
                 if c["realtime"]["history_last_t"] is not None]

        def moment(key, field):
            return _med_max([(x.get(key) or {}).get(field) for x in rts])

        v.update({
            "n_races": n, "n_calls": len(calls), "n_flagged": len(calls) - len(emitted),
            "n_chunks": sum(x["n_chunks"] for x in rts), "n_skipped": sum(x["n_skipped"] for x in rts),
            "lag_s": _dist([x["lag_s"] for x in ert]),
            "lag_from_window_start_s": _dist([x["t_emit"] - c["t_chunk_start"] for x, c in zip(ert, emitted)]),
            "latency_s": _dist([x["latency_s"] for x in crt]),
            "lag_at_g1f_s": moment("lag_at_g1f", "lag_s"), "delay_at_g1f_s": moment("lag_at_g1f", "delay_from_moment_s"),
            "lag_at_finish_s": moment("lag_at_finish", "lag_s"),
            "delay_at_finish_s": moment("lag_at_finish", "delay_from_moment_s"),
            "backlog_bounded_share": round(sum(bool(x.get("backlog_bounded")) for x in rts) / n, 3) if n else None,
            "final_lag_below_chunk_share": round(sum(bool(x.get("final_lag_below_chunk")) for x in rts) / n, 3)
            if n else None,
            "coverage": {"mean": round(statistics.fmean(x["coverage"] for x in rts), 4) if n else None,
                         "min": min((x["coverage"] for x in rts), default=None)},
            "frames_sent_share": round(sum(x["frames_sent"] for x in rts) / max(1, sum(x["frames_available"]
                                                                                        for x in rts)), 3),
            "history_staleness_s": {"mean": round(statistics.fmean(stale), 3) if stale else None,
                                    "max": round(max(stale), 3) if stale else None, "n": len(stale)},
            "max_in_flight": max((x.get("max_in_flight") or 0 for x in rts), default=0),
            "retried_calls": sum(len(x.get("retried_calls") or []) for x in rts),
            "maybe_billed": {"n": len(mb), "est_cost_usd": round(sum(m.get("est_cost_usd") or 0 for m in mb), 6),
                             "outcomes": sorted({m.get("outcome") for m in mb})},
            "cost_usd": round(v.pop("_cost"), 6),
        })
    return out


def score(vdir, primary, log_path):
    """One score_run pass over the virtual run (project environment); returns its scoring dir."""
    uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
    before = set((vdir / "scoring").glob("*")) if (vdir / "scoring").exists() else set()
    cmd = [uv, "run", "--project", str(ROOT), "python", "-I", "-B", str(SCORE_RUN), str(vdir), "--primary", primary]
    with open(log_path, "w") as log:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    new = sorted(p for p in (vdir / "scoring").glob("*") if p.is_dir() and p not in before) \
        if (vdir / "scoring").exists() else []
    if rc or not new:
        raise SystemExit(f"score_run failed (rc {rc}), see {log_path}")
    return new[-1], cmd


def claims_table(sdir, primary, sources):
    """Headline-label scores per source and timing, plus where the claims fell relative to the in-race window."""
    summ = json.loads((sdir / "summary.json").read_text())["rows"]
    out = {}
    for timing in ("live", "content"):
        vfile = sdir / "scores" / primary / timing / "verdicts.csv"
        counts = {}
        if vfile.exists():
            with open(vfile, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    c = counts.setdefault(row["source"], {"n_claims": 0, "in_race_window": 0, "pre_start": 0,
                                                          "after_window": 0, "post_finish_order_gated": 0})
                    c["n_claims"] += 1
                    inside = row["in_race_window"] == "True"
                    c["in_race_window"] += inside
                    if not inside and row["t_race"] not in ("", None):
                        c["pre_start" if float(row["t_race"]) < 0 else "after_window"] += 1
                    c["post_finish_order_gated"] += inside and row["post_finish_order"] == "True"
        for src in sources:
            r = next((x for x in summ if x["version"] == primary and x["timing"] == timing and x["source"] == src), None)
            cell = counts.get(src, {"n_claims": 0, "in_race_window": 0, "pre_start": 0, "after_window": 0,
                                    "post_finish_order_gated": 0})
            # score_run has no row for a source without claims: its counts are 0 of 0 (precision undefined)
            none = {"supported": 0, "verifiable": 0, "precision": None} if r is None and not cell["n_claims"] else None
            out.setdefault(src, {})[timing] = {
                **cell, "order": r.get("order") if r else none, "finish": r.get("finish") if r else none,
                "premature_finish_calls": r and r.get("premature_finish_calls")}
    human = next((x for x in summ if x["version"] == primary and x["source"] == "human_asr (same races)"), None)
    return out, human


def _frac(x):
    return f"{x['supported']}/{x['verifiable']}" + (f" ({x['precision']:.2f})" if x.get("precision") is not None
                                                     else "") if isinstance(x, dict) else "-"


def _prem(p, key):
    return f"{p[key]['n']}/{p['finish_claims']} ({p[key]['wrong']} wrong)" if p else "-"


def write_summary(out, rt, claims, human, info):
    order = sorted(rt, key=lambda s: (rt[s]["policy"], rt[s]["chunk_s"], rt[s]["condition"], s))
    md = [f"# Realtime analysis: {info['matrix']}", "",
          f"Runs included {info['n_included']}, excluded {info['n_excluded']}; headline extractor {info['primary']}; "
          f"scoring dir {info['scoring_dir'] or '(not scored)'}.",
          "Lags in seconds: lag = t_video (emission) - end of the window shown; from start = t_video - window start; "
          "pooled over every call of every race. G1F / finish: median (max) over races of the call whose window "
          "holds that moment; delay = t_video - the moment.", "",
          "| variant | races | calls / chunks | lag p50 / p90 / max | from start p50 / max | lag at G1F | delay at G1F "
          "| lag at finish | delay at finish | backlog bounded | coverage | frames sent | staleness mean | retried "
          "| maybe billed | cost |", "|" + "---|" * 16]
    mm = lambda d: f"{d['median']} ({d['max']})" if d["n"] else "-"
    for s in order:
        v = rt[s]
        md.append(f"| {s} | {v['n_races']} | {v['n_calls']} / {v['n_chunks']} | {v['lag_s']['p50']} / "
                  f"{v['lag_s']['p90']} / {v['lag_s']['max']} | {v['lag_from_window_start_s']['p50']} / "
                  f"{v['lag_from_window_start_s']['max']} | {mm(v['lag_at_g1f_s'])} | {mm(v['delay_at_g1f_s'])} | "
                  f"{mm(v['lag_at_finish_s'])} | {mm(v['delay_at_finish_s'])} | {v['backlog_bounded_share']} | "
                  f"{v['coverage']['mean']} | {v['frames_sent_share']} | {v['history_staleness_s']['mean']} | "
                  f"{v['retried_calls']} | {v['maybe_billed']['n']} | ${v['cost_usd']:.4f} |")
    if claims is not None:
        md += ["", f"Scored claims ({info['primary']}; live = emission time, content = window end). Order = in-race "
               "order precision (headline), premature = assertive finish calls before G1F / before the finish; "
               "outside = claims not in the in-race window (0 <= t_race <= winner + 2 s), so not scored.", "",
               "| variant | timing | claims | in window | outside (pre / after) | post-finish order gated | order "
               "| finish | premature before G1F | premature before finish |", "|" + "---|" * 10]
        for s in order:
            for timing in ("live", "content"):
                c = claims[s][timing]
                md.append(f"| {s} | {timing} | {c['n_claims']} | {c['in_race_window']} | {c['pre_start']} / "
                          f"{c['after_window']} | {c['post_finish_order_gated']} | {_frac(c['order'])} | "
                          f"{_frac(c['finish'])} | {_prem(c['premature_finish_calls'], 'before_G1F')} | "
                          f"{_prem(c['premature_finish_calls'], 'before_finish')} |")
        if human:
            md += ["", f"Human captions on the same races ({info['primary']}): order {_frac(human.get('order'))}, "
                       f"finish {_frac(human.get('finish'))}."]
    if info["excluded"]:
        md += ["", "Excluded runs: " + "; ".join(f"{e['name']} ({e['reason']})" for e in info["excluded"])]
    md += ["", "Caveats: content time for latest is the end of the whole window shown (several chunks); claims "
               "spoken after winner + 2 s (large lags) are outside the in-race window and not scored, so precision "
               "for lagging variants rests on fewer claims; one seed per race."]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps({"info": info, "realtime": rt, "claims": claims,
                                                  "human_same_races": human}, indent=1, default=str) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("matrix_dir")
    p.add_argument("--primary", default="v3.3", help="headline extractor label passed to score_run")
    p.add_argument("--out", help="analysis dir (default results/<ts>-realtime-analysis-<matrix name>; must not exist)")
    p.add_argument("--allow-unverified", action="store_true", help="include done runs without a PASS verify report")
    p.add_argument("--no-score", action="store_true", help="realtime table only")
    a = p.parse_args(argv)
    mdir = Path(a.matrix_dir).resolve()
    if not mdir.is_dir():
        raise SystemExit(f"{mdir} is not a directory")
    short = re.sub(r"^\d{8}-\d{4}-", "", mdir.name)  # 20261121-1347-realtime-heldout -> realtime-heldout
    out = Path(a.out).resolve() if a.out else ROOT / "results" / f"{time.strftime('%Y%m%d-%H%M')}-realtime-analysis-{short}"
    if out.exists():
        raise SystemExit(f"{out} exists; analysis dirs are never reused")
    inc, exc = discover(mdir, a.allow_unverified)
    if not inc:
        raise SystemExit(f"no finished, verified realtime runs in {mdir}")
    out.mkdir(parents=True)
    (out / "command.txt").write_text(f"cd {ROOT} && uv run python -I {rel(__file__)} " +
                                     " ".join(argv if argv is not None else sys.argv[1:]) + "\n")
    prov = build_virtual_run(inc, out / "virtual_run")
    (out / "provenance.json").write_text(json.dumps(
        {"matrix_dir": rel(mdir), "script": rel(__file__), "script_sha256": sha256(__file__), "line_files": prov,
         "excluded": [{k: e[k] for k in ("name", "status", "verify", "reason")} for e in exc]}, indent=1) + "\n")
    rt = realtime_table(inc)
    sdir, claims, human, cmd = None, None, None, None
    if not a.no_score:
        sdir, cmd = score(out / "virtual_run", a.primary, out / "score_run.log")
        claims, human = claims_table(sdir, a.primary, sorted(rt))
        with open(out / "command.txt", "a") as f:
            f.write(f"# score_run, run once by the script: cd {ROOT} && {shlex.join(cmd)}\n")
    info = {"matrix": rel(mdir), "primary": a.primary, "n_included": len(inc), "n_excluded": len(exc),
            "excluded": [{k: e[k] for k in ("name", "status", "verify", "reason")} for e in exc],
            "scoring_dir": rel(sdir) if sdir else None,
            "scoring_manifest_sha256": sha256(sdir / "manifest.json") if sdir else None,
            "runs": [{"name": r["name"], "source": r["source"], "race": r["race"]} for r in inc],
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    write_summary(out, rt, claims, human, info)
    print((out / "summary.md").read_text())
    print(f"analysis dir: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
