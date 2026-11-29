"""Realtime matrix: races x variants, one run.py --realtime run dir each, run one after another (parallel runs would
share CPU and rate limits and blur the wall-clock measurement).

Budget: before each run the spend so far is summed over every run dir under MATRIX_DIR from its own records (calls +
maybe-billed + preflight, never below its metrics.json total_cost_usd). The run gets --budget-usd
min(--per-run-cap, --budget-total - spent). The matrix stops when that is <= 0 or below the run's offline estimate
(a budget stop mid-race leaves no usable data; sys jobs: the upper bound of a step at every chunk end, the
expected-steps estimate of --realtime dynamic is logged as est_dynamic_usd, info only), when a run does not finish, or on Ctrl-C / SIGTERM (forwarded to the
run, which writes its records first). Variant order rotates by one per race, so a stop leaves every variant on about
the same races and no variant always runs last. One status row per event in MATRIX_DIR/matrix.jsonl.
Re-running the same command skips finished run dirs whose manifest cli_args equal the planned command (any other
setting stops the matrix); a dir left by a failed run stops the matrix (realtime runs cannot be resumed) unless
--skip-failed.

Variants: the built-in VARIANTS (vlm jobs of the default model), or --variants FILE.json, a list of objects
  {"job": "vlm:ticker" | "vlm:masked" | "hybrid:<cond>" | "pipeline:<label>" | "sys:<name>:<cond>",
   "policy": "queue|latest|overlap|dynamic" (dynamic: sys jobs only; overlap: not for sys jobs),
   "chunk_s": 2.5, "model": "<vendor>/<model>", "stream": ".../{race}.jsonl" (pipeline / hybrid: a real stream,
   {race} = race key; omitted = stub oracle, job pipeline:stub-oracle), "vision_latency_s": 1.0,
   "provider_only": ["slug", ...], "zdr": true, "reasoning_effort": "omit|none|minimal|...", "thinking_level": "...",
   "price_in": USD per 1M, "price_out": USD per 1M, "fps": 4, "tiles": "2x2", "confidence": true,
   "image_tokens": N (budget pre-check tokens per still), "schema_name": "<json_schema name>",
   "sys_opt": ["key=value", ...] or {"key": value} (sys jobs: run.py --sys-opt; JSON values),
   "name": "<run dir suffix>"}
  The default name carries every setting that changes the run (see variant_name).
  Every command is parsed and checked by run.py's own guards (and each stream file read) before anything runs.
--dry-run logs every command (also as a shell line) with the budget it would get if every earlier run spent its
offline estimate (an upper bound for latest), then a total row; nothing runs.

Usage (from commentary/):
  uv run python -I realtime_matrix.py MATRIX_DIR [--races R1,R2] [--variants FILE.json] [--budget-total 8]
      [--per-run-cap 0.5] [--mock --mock-latency-s 4.3 --mock-jitter-s 1.0] [--max-recut 10] [--skip-failed]
      [--dry-run]
Exit 0 all done, 1 stopped (failed run, budget, signal).
"""

import argparse
import hashlib
import json
import math
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))  # -I drops the script dir
import run

HELDOUT = ("1-20261101-01", "1-20261101-02", "1-20261101-03", "1-20261101-04", "1-20261101-06", "1-20261107-07",
           "1-20261107-09")
VARIANTS = (("latest", 2.5, "ticker"), ("latest", 2.5, "masked"), ("queue", 2.5, "ticker"), ("overlap", 2.5, "ticker"),
            ("queue", 5.0, "ticker"))
VARIANT_KEYS = ("name", "model", "job", "policy", "chunk_s", "stream", "vision_latency_s", "provider_only", "zdr",
                "reasoning_effort", "thinking_level", "price_in", "price_out", "fps", "tiles", "confidence",
                "image_tokens", "schema_name", "sys_opt")


def legacy_variant(policy, chunk_s, cond):
    return {"job": f"vlm:{cond}", "policy": policy, "chunk_s": chunk_s, "name": f"{policy}-{chunk_s:.1f}.{cond}"}


def variant_name(v):
    """<model>.<job>[.<settings>].<policy>-<chunk_s>: stream (oracle for hybrid and sys jobs that read the stream;
    real-lat<s>s | real-measured),
    fps, tiles, conf, reasoning (re- / tl-), via-<providers>, zdr, p<in>-<out>, img<n>; pipeline:stub-oracle needs no
    stream tag. Different settings never share a run dir."""
    model = (v.get("model") or "default").split("/")[-1]
    tags = []
    if (v["job"].startswith(("pipeline:", "hybrid:")) and v["job"] != "pipeline:stub-oracle") or sys_reads_feed(v):
        tags.append(("real-lat" + f"{v['vision_latency_s']:g}s" if v.get("vision_latency_s") is not None
                     else "real-measured") if v.get("stream") else "oracle")
    tags += [f"fps{v['fps']:g}" if v.get("fps") is not None else "", f"tiles{v['tiles']}" if v.get("tiles") else "",
             "conf" if v.get("confidence") else "",
             f"re-{v['reasoning_effort']}" if v.get("reasoning_effort") else "",
             f"tl-{v['thinking_level']}" if v.get("thinking_level") else ""]
    only = v.get("provider_only")
    tags += ["via-" + "+".join(only if isinstance(only, list) else only.split(",")) if only else "",
             "zdr" if v.get("zdr") else "",
             f"p{v['price_in']:g}-{v['price_out']:g}" if v.get("price_in") is not None else "",
             f"img{v['image_tokens']}" if v.get("image_tokens") else "",
             f"sch-{v['schema_name']}" if v.get("schema_name") not in (None, run.llm.DEFAULT_SCHEMA_NAME,
                                                                     *((run.SYS_SCHEMA_NAME,) if v["job"].startswith(
                                                                         "sys:") else ())) else ""]
    tags += [opt_tag(o) for o in sorted(v.get("sys_opt") or [])]
    tag = "".join(f".{t.replace(' ', '')}" for t in tags if t)
    return f"{model}.{v['job'].replace(':', '-')}{tag}.{v['policy']}-{float(v['chunk_s']):.1f}"


def sys_reads_feed(v):
    """A sys:<name>:<cond> variant whose plugin instance (with its sys_opt) reads the order stream."""
    if not v["job"].startswith("sys:"):
        return False
    mode, _ = run.parse_jobs(v["job"])[0]
    return run.make_system(mode, argparse.Namespace(sys_opt=norm_sys_opt(v)))[1].needs_feed


def opt_tag(item):
    """--sys-opt key=value as a run-dir tag: opt-<key>-<value> (only letters, digits and dots kept)."""
    k, _, val = item.partition("=")
    return "opt-" + re.sub(r"[^A-Za-z0-9._]+", "", k.replace(".", "-")) + "-" + re.sub(r"[^A-Za-z0-9.]+", "", val)


def norm_sys_opt(v):
    """sys_opt as a list of key=value strings (a dict's values are written as JSON)."""
    o = v.get("sys_opt")
    if isinstance(o, dict):
        return [f"{k}={json.dumps(x) if not isinstance(x, str) else x}" for k, x in sorted(o.items())]
    if o is not None and not (isinstance(o, list) and all(isinstance(x, str) for x in o)):
        raise SystemExit(f"sys_opt must be a list of key=value strings or an object: {o!r}")
    return o


def load_variants(path):
    """Variant objects from a JSON list (see the module docstring); names default to variant_name and must be
    unique, since they name the run dirs."""
    try:
        raw = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise SystemExit(f"--variants {path}: {type(e).__name__}: {e}") from None
    if not isinstance(raw, list) or not raw or not all(isinstance(v, dict) for v in raw):
        raise SystemExit(f"--variants {path}: expected a non-empty JSON list of objects")
    out = []
    for i, v in enumerate(raw):
        unknown, missing = sorted(set(v) - set(VARIANT_KEYS)), [k for k in ("job", "policy") if k not in v]
        if unknown or missing:
            raise SystemExit(f"--variants {path}: variant {i}: unknown keys {unknown}, missing {missing}")
        v = {"chunk_s": 2.5, **v}
        if v.get("sys_opt") is not None:
            v["sys_opt"] = norm_sys_opt(v)
        if isinstance(v.get("provider_only"), list):
            v["provider_only"] = ",".join(v["provider_only"])
        v.setdefault("name", variant_name(v))
        out.append(v)
    dup = sorted({v["name"] for v in out if [x["name"] for x in out].count(v["name"]) > 1})
    if dup:
        raise SystemExit(f"--variants {path}: duplicate names {dup}; give each variant a distinct name")
    return out


def plan(races, variants=VARIANTS):
    """Race-major; the variant order rotates by one per race. Variants: (policy, chunk_s, condition) tuples (vlm jobs)
    or variant objects."""
    variants = [legacy_variant(*v) if isinstance(v, tuple) else v for v in variants]
    out = []
    for i, race in enumerate(races):
        n = i % len(variants)
        for v in variants[n:] + variants[:n]:
            item = {"race": race, **{k: x for k, x in v.items() if k != "name"}, "variant": v["name"],
                    "name": f"{race}.{v['name']}"}
            if item["job"].startswith(("vlm:", "sys:")):
                item["condition"] = item["job"].rpartition(":")[2]
            out.append(item)
    return out


def variant_flags(item, estimate=False):
    """run.py flags of a variant beyond job, policy and chunk_s (estimate: only those `run.py estimate` takes)."""
    out = []
    if item.get("model"):
        out += ["--model", item["model"]]
    if item.get("fps") is not None:
        out += ["--fps", str(item["fps"])]
    if item.get("price_in") is not None or item.get("price_out") is not None:
        out += ["--price-in", str(item.get("price_in")), "--price-out", str(item.get("price_out"))]
    if item.get("tiles"):
        out += ["--tiles", item["tiles"]]
    if item.get("confidence"):
        out += ["--confidence"]
    for key in ("reasoning_effort", "thinking_level"):
        if item.get(key):
            out += [f"--{key.replace('_', '-')}", item[key]]
    if item.get("image_tokens") is not None:
        out += ["--image-tokens", str(item["image_tokens"])]
    for o in item.get("sys_opt") or []:
        out += ["--sys-opt", o]
    if estimate:
        return out
    if item.get("stream"):
        out += ["--stream", stream_path(item)]
    elif item["job"].startswith("hybrid:") or sys_reads_feed(item):  # official-checkpoint stub, opted in explicitly
        out += ["--oracle-stream"]
    if item.get("vision_latency_s") is not None:
        out += ["--vision-latency-s", str(item["vision_latency_s"])]
    if item.get("provider_only"):
        out += ["--provider-only", item["provider_only"]]
    if item.get("zdr"):
        out += ["--zdr"]
    if item.get("schema_name"):
        out += ["--schema-name", item["schema_name"]]
    return out


def stream_path(item):
    return str(Path(item["stream"].format(race=item["race"])).resolve())


def command(item, rd, budget, args):
    cmd = [sys.executable, "-I", str(CODE / "run.py"), "run", str(rd), "--race", item["race"],
           "--backend", args.backend, "--jobs", item["job"], "--realtime", item["policy"],
           "--chunk-s", str(item["chunk_s"]), "--budget-usd", f"{budget:.4f}", *variant_flags(item)]
    if args.mock:
        cmd += ["--mock", "--mock-latency-s", str(args.mock_latency_s), "--mock-jitter-s", str(args.mock_jitter_s)]
    if args.allow_custom_base:
        cmd += ["--allow-custom-base"]
    return cmd


def check_plan(items, mdir, args):
    """Every command parsed and guarded by run.py (nothing read, sent or written) and every stream file read for its
    race, before the matrix starts; SystemExit names the first bad run."""
    for item in items:
        cmd = command(item, mdir / item["name"], 1.0, args)
        try:
            a = run.check_run_argv(cmd[3:])
        except SystemExit as e:
            raise SystemExit(f"variant {item['variant']} on {item['race']}: {e}") from None
        if item.get("stream"):
            path = stream_path(item)
            try:
                rows = run.read_stream(path, item["race"])
            except (OSError, ValueError, KeyError) as e:
                raise SystemExit(f"variant {item['variant']}: stream {path}: {type(e).__name__}: {e}") from None
            if not rows:
                raise SystemExit(f"variant {item['variant']}: stream {path} has no rows for {item['race']}")
            try:
                run.check_stream(a, rows)
            except SystemExit as e:
                raise SystemExit(f"variant {item['variant']} on {item['race']}: {e}") from None


IGNORED_SETTINGS = ("budget_usd",)  # set per run from the spend so far
# before the flag existed (oracle_stream: hybrid runs without --stream used the stub implicitly)
LEGACY_DEFAULTS = {"provider_only": ["google-vertex"], "schema_name": "commentary", "oracle_stream": True}


def settings_diff(rd, cmd):
    """Settings in which a finished run dir differs from the planned command (manifest cli_args vs the command as
    run.py parses it); budget_usd is ignored. A key the older manifest lacks matches only its default."""
    try:
        old = json.loads((rd / "manifest.json").read_text())["cli_args"]
    except (OSError, ValueError, KeyError, TypeError):
        return ["no readable manifest cli_args to compare"]
    new = json.loads(json.dumps({k: v for k, v in vars(run.check_run_argv(cmd[3:])).items() if k != "fn"}))
    out = []
    for k in sorted(set(old) | set(new)):
        if k in IGNORED_SETTINGS:
            continue
        if k not in old:
            if new[k] not in (None, False) and new[k] != LEGACY_DEFAULTS.get(k):
                out.append(f"{k}: (not recorded) -> {new[k]!r}")
        elif k not in new or old[k] != new[k]:
            out.append(f"{k}: {old[k]!r} -> {new.get(k)!r}")
    return out


def dir_cost(rd):
    """Spend recorded in one run dir (calls + maybe-billed + preflight over all attempts), never below metrics.json.
    Records that cannot be read stop the matrix: unaccounted spend is never assumed to be zero."""
    try:
        cfg = json.loads((rd / "config.json").read_text()) if (rd / "config.json").exists() else {}
        recorded = sum(c["cost_usd"] for c in run.read_calls(rd)) + run.maybe_billed_cost(rd) + \
            run.preflight_cost(rd, cfg)
        met = json.loads((rd / "metrics.json").read_text()).get("total_cost_usd") \
            if (rd / "metrics.json").exists() else 0.0
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise SystemExit(f"cannot read the spend recorded in {rd} ({type(e).__name__}: {e}); stopping") from None
    return max(recorded, met or 0.0)


def spent(mdir):
    return sum(dir_cost(p) for p in sorted(Path(mdir).iterdir()) if p.is_dir() and (p / "config.json").exists())


def run_status(rd):
    for name in ("metrics.json", "manifest.json"):
        if (rd / name).exists():
            return json.loads((rd / name).read_text()).get("status")
    return None


def estimate(item, backend, dynamic=False):
    """Offline estimate of one full run (run.py estimate: no request, no key). The budget gate uses the upper bound (a
    sys step at every chunk end); dynamic=True gives the expected-steps estimate of --realtime dynamic (info only)."""
    p = subprocess.run([sys.executable, "-I", str(CODE / "run.py"), "estimate", "--race", item["race"], "--jobs",
                        item["job"], "--backend", backend, "--chunk-s", str(item["chunk_s"]),
                        *(["--realtime", "dynamic"] if dynamic else []), *variant_flags(item, estimate=True)],
                       cwd=CODE, check=True, capture_output=True, text=True)
    return json.loads(p.stdout.splitlines()[-1])["total_cost_usd"]


class Stopped(Exception):
    pass


def launch(cmd, log_path, child):
    """Run cmd with output to log_path; on Ctrl-C wait for the child (it got the same SIGINT and writes its records)."""
    with open(log_path, "w") as log:
        p = subprocess.Popen(cmd, cwd=CODE, stdout=log, stderr=subprocess.STDOUT)
        child["p"] = p
        try:
            return p.wait()
        except (KeyboardInterrupt, Stopped):
            p.wait()
            raise
        finally:
            child["p"] = None


def verify(rd, max_recut):
    out = rd.parent / f"{rd.name}.verify.json"
    with open(out, "w") as f:
        rc = subprocess.run([sys.executable, "-I", str(CODE / "run.py"), "verify", str(rd), "--max-recut",
                             str(max_recut)], cwd=CODE, stdout=f, stderr=subprocess.DEVNULL).returncode
    try:
        return rc, json.loads(out.read_text())["result"]
    except (OSError, ValueError, KeyError):
        return rc, None


def run_matrix(args):
    mdir = Path(args.matrix_dir).resolve()
    variants = load_variants(args.variants) if args.variants else VARIANTS
    items = plan(args.races, variants)
    check_plan(items, mdir, args)  # before the matrix dir is written
    mdir.mkdir(parents=True, exist_ok=True)
    child, log_path = {"p": None}, mdir / "matrix.jsonl"
    dry = {"projected": 0.0, "stopped": False}  # dry run: estimates of the runs listed so far; a stop ends the rest

    def note(**row):
        row = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **row}
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    def on_term(signum, frame):
        if child["p"] is not None:
            child["p"].send_signal(signal.SIGTERM)
        raise Stopped(f"signal {signum}")

    prev = signal.signal(signal.SIGTERM, on_term)
    vinfo = {"variants_file": str(Path(args.variants).resolve()),
             "variants_sha256": hashlib.sha256(Path(args.variants).read_bytes()).hexdigest(),
             "variants": variants} if args.variants else {}
    note(event="start", argv=sys.argv, budget_total=args.budget_total, per_run_cap=args.per_run_cap,
         races=args.races, mock=args.mock, backend=args.backend, n_runs=len(items), **vinfo)
    try:
        for item in items:
            rd = mdir / item["name"]
            if (rd / "config.json").exists():
                st = run_status(rd)
                if st == "done":
                    diff = settings_diff(rd, command(item, rd, 0.0, args))
                    if diff:
                        note(event="stop", reason=f"{rd.name} is done but was run with other settings: {diff[:8]}; "
                                                  "use another matrix dir or variant name", **item)
                        return 1
                    note(event="skip", reason="done earlier", **item)
                    continue
                if not args.skip_failed:
                    note(event="stop", reason=f"{rd.name} has an unfinished earlier run ({st}); realtime runs cannot "
                                              "be resumed: move it aside or pass --skip-failed", **item)
                    return 1
                note(event="skip", reason=f"unfinished earlier run ({st})", **item)
                continue
            so_far = spent(mdir) + dry["projected"]
            left = args.budget_total - so_far
            budget = math.floor(min(args.per_run_cap, left) * 1e4) / 1e4
            est = estimate(item, args.backend)
            info = {"est_dynamic_usd": estimate(item, args.backend, True)} if item["policy"] == "dynamic" else {}
            fits = budget > 0 and budget >= est
            if args.dry_run:
                fits = fits and not dry["stopped"]  # the real matrix stops at the first run that does not fit
                dry["stopped"] = not fits
                cmd = command(item, rd, max(budget, 0.0), args)
                dry["projected"] += est if fits else 0.0
                a = run.check_run_argv(cmd[3:])
                note(event="dry-run", cmd=cmd, shell=shlex.join(cmd), budget_usd=budget, est_usd=est, fits=fits, **info,
                     spent_usd=round(so_far, 6), est_image_tokens=run.image_tokens_of(a),
                     est_out_tokens=run.out_tokens_of(a),
                     **item)
                continue
            if not fits:
                note(event="stop", reason=f"budget: {budget:.4f} left for this run, offline estimate {est:.4f}",
                     spent_usd=round(so_far, 6), **item)
                return 1
            cmd = command(item, rd, budget, args)
            note(event="run", budget_usd=budget, est_usd=est, spent_usd=round(so_far, 6), **info, **item)
            try:
                rc = launch(cmd, mdir / f"{rd.name}.stdout.log", child)
            except (KeyboardInterrupt, Stopped) as e:
                note(event="stop", reason=f"interrupted: {type(e).__name__}", status=run_status(rd),
                     run_cost_usd=round(dir_cost(rd), 6) if (rd / "config.json").exists() else 0.0, **item)
                return 1
            vrc, vres = verify(rd, args.max_recut)
            rt, job = {}, {}
            if (rd / "metrics.json").exists():
                job = (json.loads((rd / "metrics.json").read_text()).get("jobs") or [{}])[0]
                rt = job.get("realtime") or {}
            note(event="done" if rc == 0 else "failed", rc=rc, status=run_status(rd),
                 run_cost_usd=round(dir_cost(rd), 6), verify_rc=vrc, verify=vres, n_calls=rt.get("n_calls"),
                 lag_p50=(rt.get("lag_s") or {}).get("p50"), lag_max=(rt.get("lag_s") or {}).get("max"),
                 backlog_bounded=rt.get("backlog_bounded"), flagged_calls=job.get("flagged_calls"),
                 json_ok_rate=job.get("json_ok_rate"), trailing_text_share=job.get("trailing_text_share"), **item)
            if rc != 0:
                note(event="stop", reason=f"run rc={rc}", **item)
                return 1
        if args.dry_run:
            rows = [json.loads(x) for x in log_path.read_text().splitlines() if x.strip()]
            rows = rows[max(i for i, r in enumerate(rows) if r["event"] == "start"):]
            listed = [r for r in rows if r["event"] == "dry-run"]
            note(event="dry-run-total", n_runs=len(listed), n_fit=sum(r["fits"] for r in listed),
                 est_total_usd=round(sum(r["est_usd"] for r in listed), 4),
                 est_fitting_usd=round(sum(r["est_usd"] for r in listed if r["fits"]), 4),
                 budget_total=args.budget_total, per_run_cap=args.per_run_cap, spent_usd=round(spent(mdir), 6),
                 first_not_fitting=next((r["name"] for r in listed if not r["fits"]), None))
            return 0
        note(event="end", spent_usd=round(spent(mdir), 6))
        return 0
    finally:
        signal.signal(signal.SIGTERM, prev)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("matrix_dir")
    p.add_argument("--races", default=",".join(HELDOUT), help="comma-separated race keys (default: 7 held-out)")
    p.add_argument("--variants", help="JSON list of variant objects (see the docstring); default: the built-in "
                                      "vlm VARIANTS")
    p.add_argument("--backend", default="openrouter", choices=run.llm.BACKENDS)
    p.add_argument("--budget-total", type=float, default=8.0, help="USD over every run dir in MATRIX_DIR")
    p.add_argument("--per-run-cap", type=float, default=0.5)
    p.add_argument("--max-recut", type=int, default=10, help="verify: re-cut at most this many chunks per run")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--mock-latency-s", type=float, default=4.3)
    p.add_argument("--mock-jitter-s", type=float, default=1.0)
    p.add_argument("--skip-failed", action="store_true", help="skip dirs left by unfinished runs instead of stopping")
    p.add_argument("--dry-run", action="store_true", help="log the commands and budgets; run nothing")
    p.add_argument("--allow-custom-base", action="store_true",
                   help="pass --allow-custom-base to every run ($OPENROUTER_API_BASE redirects real runs)")
    a = p.parse_args(argv)
    a.races = [r.strip() for r in a.races.split(",") if r.strip()]
    return run_matrix(a)


if __name__ == "__main__":
    sys.exit(main())
