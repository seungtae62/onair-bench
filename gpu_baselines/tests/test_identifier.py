"""Team identifier (v12) cloud mode: identifier_gate.py on the team's sample live.json files and synthetic ones,
identifier_manifest.py, --dry-run of every cloud script in identifier mode (fake aws / ssh / rsync / curl / scp / sudo
record any call and fail), and identifier_plan.sh run locally with a fake runner, fake nvidia-smi and fake sudo.
Nothing here imports or runs the team code.

Run: commentary/.venv/bin/python -m pytest gpu_baselines/tests/test_identifier.py -q
"""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CLOUD = ROOT / "gpu_baselines" / "cloud"
sys.path.insert(0, str(CLOUD))
import identifier_gate as gate_mod  # noqa: E402
import identifier_manifest as man  # noqa: E402

# the team release (not in the repository; tests that read its sample results skip without it)
TEAM = Path(os.environ.get("ONAIR_TEAM_RELEASE", "/nonexistent/team-release"))
SAMPLES = [TEAM / "results/live4", TEAM / "results/v12/test"]
GATE = [sys.executable, "-I", str(CLOUD / "identifier_gate.py")]
FAKES = ("aws", "ssh", "rsync", "curl", "scp", "sudo")
USER_IDS = ("vpc-0protected000001", "sg-0protected0000001")
NET = ("NET_STAMP=20261130-085500\nNET_REGION=ap-northeast-2\nNET_AZ=ap-northeast-2a\nNET_VPC_ID=vpc-0aaa\nNET_IGW_ID=igw-0bbb\n"
       "NET_SUBNET_ID=subnet-0ccc\nNET_RTB_ID=rtb-0ddd\nNET_RTB_ASSOC_ID=rtbassoc-0eee\n")
INST = ("STAMP=20261130-090000\nMODEL=identifier\nINSTANCE_TYPE=g6.xlarge\nMAX_HOURS=3\nSHUTDOWN_MIN=180\n"
        "CLIP_PROFILE=none\nMY_IP=198.51.100.7\nSUBNET_ID=subnet-0ccc\nSUBNET_VPC_ID=vpc-0aaa\n"
        "KEY_NAME=onair-gpu-20261130-090000\nKEY_PAIR_ID=key-0123\nSG_ID=sg-0def\nCLIENT_TOKEN=onair-gpu-20261130-090000\n"
        "INSTANCE_ID=i-0abc\nLAUNCH_EPOCH=1764460800\nPUBLIC_IP=203.0.113.20\n")
RACES = ["1-20261101-01", "1-20261101-02", "1-20261101-03"]


def live(delays=(0.25, 0.3, 0.4), run=60, skipped=10, finish=True, waited=True):
    ev = [{"kind": "start", "delay": 0.001}] + [{"kind": "point", "delay": d} for d in delays]
    if finish:
        ev.append({"kind": "finish", "delay": 0.05})
    return {"waited_for_the_wall_clock": waited, "clock": {"start": 10.0, "finish": 90.0 if finish else None},
            "delay_seconds": {"median": 0.3, "max": max(delays, default=0)}, "furthest_behind_seconds": 0.5,
            "dense_pictures": {"run": run, "skipped_when_behind": skipped}, "events": ev}


def write_live(d, **kw):
    d.mkdir(parents=True, exist_ok=True)
    (d / "live.json").write_text(json.dumps(live(**kw)))
    return d


def run_gate(*args):
    r = subprocess.run(GATE + [str(a) for a in args], capture_output=True, text=True, timeout=60)
    return r.returncode, r.stdout + r.stderr


# --- identifier_gate.py ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("sample,n", [(0, 44), (1, 22)])
def test_gate_passes_the_team_samples(sample, n, tmp_path):
    if not SAMPLES[sample].is_dir():
        pytest.skip(f"team sample results missing: {SAMPLES[sample]}")
    rc, out = run_gate(SAMPLES[sample], "--expect", n, "--require-finish", "--json", tmp_path / "g.json")
    assert rc == 0, out
    res = json.loads((tmp_path / "g.json").read_text())
    p = res["pooled"]
    assert res["pass"] and p["files"] == n and p["finish_found"] == n
    assert 0.2 < p["p50"] < 0.3 and p["max"] < 1.0 and 0.10 < p["skip_share"] < 0.20
    for r in res["races"]:  # p50 / max of point events = the file's own delay_seconds
        d = json.loads(Path(r["file"]).read_text())["delay_seconds"]
        assert (r["p50"], r["max"]) == (d["median"], d["max"]), r["race"]


def test_gate_one_reference_race_over_the_skip_limit(tmp_path):
    """The 3090 reference itself has races above 20% skipped (v12/test 20261025/R04: 25.4%): the pooled limit fails it,
    the one-race smoke limit (30%) passes it."""
    f = SAMPLES[1] / "20261025/R04/live.json"
    if not f.is_file():
        pytest.skip("team sample missing")
    rc, out = run_gate(f)
    assert rc == 1 and "dense pictures skipped 0.254 > 0.2" in out
    rc, out = run_gate(f, "--smoke", "--json", tmp_path / "g.json")
    assert rc == 0 and "(<= 30.0%" in out, out
    t = json.loads((tmp_path / "g.json").read_text())["thresholds"]
    assert t == {"p50_max": 0.5, "max_max": 2.0, "skip_max": 0.3, "expect": 1, "require_finish": True, "profile": "smoke"}


def test_gate_smoke_preset(tmp_path):
    d = write_live(tmp_path / "a" / "r1", run=69, skipped=31)  # 31% > 30%
    rc, out = run_gate(d, "--smoke")
    assert rc == 1 and "dense pictures skipped 0.31 > 0.3" in out
    d = write_live(tmp_path / "b" / "r1", finish=False, run=80, skipped=20)
    rc, out = run_gate(d, "--smoke")
    assert rc == 1 and "FAIL: r1: no finish found" in out  # --smoke requires the finish
    write_live(tmp_path / "c" / "r1")
    write_live(tmp_path / "c" / "r2")
    rc, out = run_gate(tmp_path / "c", "--smoke")
    assert rc == 1 and "2 live.json files, expected 1" in out


def test_gate_thresholds_and_reasons(tmp_path):
    ok = write_live(tmp_path / "ok" / "r1")
    assert run_gate(ok)[0] == 0
    for name, kw, reason in (("slow", {"delays": (0.6, 0.7, 0.8)}, "point delay p50 0.7 s > 0.5 s"),
                             ("spike", {"delays": (0.2, 0.3, 2.5)}, "point delay max 2.5 s > 2.0 s"),
                             ("skips", {"run": 70, "skipped": 30}, "dense pictures skipped 0.3 > 0.2"),
                             ("nowait", {"waited": False}, "did not wait for the wall clock"),
                             ("nopoints", {"delays": ()}, "no point lines")):
        d = write_live(tmp_path / name / "r1", **kw)
        rc, out = run_gate(d)
        assert rc == 1 and reason in out and out.rstrip().endswith("FAIL"), (name, out)
    edge = write_live(tmp_path / "edge" / "r1", delays=(0.5, 0.5, 2.0), run=80, skipped=20)  # limits are inclusive
    assert run_gate(edge)[0] == 0


def test_gate_pools_files_and_counts(tmp_path):
    write_live(tmp_path / "run" / "a", run=70, skipped=30)  # 30% alone
    write_live(tmp_path / "run" / "b", run=90, skipped=10)  # pooled 40 / 200 = 20%
    rc, out = run_gate(tmp_path / "run")
    assert rc == 0 and "dense pictures skipped 20.0%" in out and "worst race 30.0%" in out, out
    rc, out = run_gate(tmp_path / "run", "--expect", 3)
    assert rc == 1 and "2 live.json files, expected 3" in out


def test_gate_finish_and_bad_input(tmp_path):
    d = write_live(tmp_path / "nofin" / "r1", finish=False)
    rc, out = run_gate(d)
    assert rc == 0 and "note: r1: no finish found" in out
    rc, out = run_gate(d, "--require-finish")
    assert rc == 1 and "FAIL: r1: no finish found" in out
    bad = tmp_path / "bad" / "r1"
    bad.mkdir(parents=True)
    (bad / "live.json").write_text("{not json")
    write_live(tmp_path / "bad" / "r2")
    rc, out = run_gate(tmp_path / "bad")
    assert rc == 1 and "r1: unreadable (JSONDecodeError" in out
    rc, out = run_gate(tmp_path / "empty-does-not-exist")
    assert rc == 2 and "no live.json" in out


def test_gate_skips_symlinks(tmp_path):
    secret = tmp_path / "secret.json"
    secret.write_text(json.dumps(live(delays=(9.0,))))
    run = tmp_path / "run"
    write_live(run / "r1")
    (run / "r2").mkdir()
    (run / "r2" / "live.json").symlink_to(secret)
    (run / "r3").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    write_live(tmp_path / "elsewhere", delays=(9.0,))
    rc, out = run_gate(run)
    assert rc == 0 and "pooled over 1 files" in out and out.count("skipped (symlink or not a regular file):") == 2, out


def test_gate_api():
    races = [gate_mod.race("x", Path("/nonexistent/live.json"))]
    res = gate_mod.gate(races)
    assert not res["pass"] and "unreadable" in res["fails"][0]


# --- identifier_manifest.py -----------------------------------------------------------------------------------------

def test_estimate_uses_release_durations():
    ev = man.release()
    assert len(ev) == 52 and "1-20261108-03" not in ev
    r = subprocess.run([sys.executable, "-I", str(CLOUD / "identifier_manifest.py"), "estimate", "--race", RACES[0]],
                       capture_output=True, text=True, check=True)
    assert int(r.stdout) == int(ev[RACES[0]]["duration_s"] + 60 + 0.999)
    r = subprocess.run([sys.executable, "-I", str(CLOUD / "identifier_manifest.py"), "estimate", "--all-eval"],
                       capture_output=True, text=True, check=True, env={**os.environ, "ONAIR_IDENT_OVERHEAD_S": "0"})
    assert abs(int(r.stdout) - sum(x["duration_s"] for x in ev.values())) <= 1
    r = subprocess.run([sys.executable, "-I", str(CLOUD / "identifier_manifest.py"), "estimate", "--all-eval", "--skip",
                        ",".join(sorted(ev)[1:])], capture_output=True, text=True, check=True)
    assert int(r.stdout) == int(ev[sorted(ev)[0]]["duration_s"] + 60 + 0.999)  # resume: only the races not done


def fake_inputs(tmp_path, monkeypatch):
    """A runtime with its SHA256SUMS, cards, 2 fake videos registered as the only eval races, a races file."""
    import hashlib
    rt = tmp_path / "rt"
    (rt / "models").mkdir(parents=True)
    (rt / "models" / "a.joblib").write_bytes(b"pickle bytes, never loaded")
    (rt / "code.py").write_text("raise SystemExit('never run')\n")
    (rt / "SHA256SUMS").write_text(f"{hashlib.sha256(b'pickle bytes, never loaded').hexdigest()}  models/a.joblib\n")
    cards = tmp_path / "cards"
    cards.mkdir()
    for r in RACES[:2]:
        (cards / f"{r}.json").write_text("{}")
    vids = tmp_path / "videos"
    vids.mkdir()
    ev = {}
    for i, r in enumerate(RACES[:2]):
        b = f"video {i}".encode()
        (vids / f"v{i}.mp4").write_bytes(b)
        ev[r] = {"race_key": r, "mp4": f"data/raw/video/mp4/v{i}.mp4", "mp4_sha256": hashlib.sha256(b).hexdigest(),
                 "mp4_bytes": len(b), "duration_s": 100.0}
    monkeypatch.setattr(man, "release", lambda: ev)
    races = tmp_path / "races.tsv"  # make_cards.py format
    races.write_text("\n".join([man.TSV_HEADER] + [man.tsv_row(k, ev) for k in RACES[:2]]) + "\n")
    monkeypatch.setenv("ONAIR_IDENT_CODE", "commentary/video.py")
    return rt, cards, vids, races


def build_args(out, rt, vids, cards, races, lanes=1, lane=1, check_lanes=()):
    import argparse
    return argparse.Namespace(out_dir=str(out), runtime=str(rt), videos=str(vids), cards=str(cards), races_file=str(races),
                              lanes=lanes, lane=lane, smoke_race=RACES[0], check_lanes=list(check_lanes))


def test_build_writes_lists_and_sums(tmp_path, monkeypatch):
    rt, cards, vids, races = fake_inputs(tmp_path, monkeypatch)
    out = tmp_path / "state" / "ident"
    man.build(build_args(out, rt, vids, cards, races))
    code = (out / "code.txt").read_text().split()
    for need in ("gpu_baselines/cloud/identifier_setup.sh", "gpu_baselines/cloud/identifier_plan.sh",
                 "gpu_baselines/cloud/identifier_manifest.py", "gpu_baselines/cloud/identifier.requirements.txt",
                 "data/release/onair-v1/manifest.json", "commentary/video.py"):
        assert need in code, need
    assert not any(c.startswith(("team_model", "data/raw", "data/external")) for c in code)
    assert sorted(ln.split("  ")[1] for ln in (out / "runtime.sha256").read_text().splitlines()) == \
        ["SHA256SUMS", "code.py", "models/a.joblib"]
    assert (out / "videos.txt").read_text().split() == ["v0.mp4", "v1.mp4"]
    assert (out / "races.tsv").read_text().splitlines() == [man.TSV_HEADER] + [man.tsv_row(k, man.release()) for k in RACES[:2]]
    assert (out / "smoke.tsv").read_text().splitlines()[1].startswith(RACES[0] + "\tv0.mp4\t")
    assert json.loads((out / "lanes.json").read_text())["split"] == [RACES[:2]]
    r = subprocess.run(["sha256sum", "--quiet", "-c", str(out / "videos.sha256")], cwd=vids)
    assert r.returncode == 0
    r = subprocess.run(["sha256sum", "--quiet", "-c", str(out / "code.sha256")], cwd=ROOT)
    assert r.returncode == 0


@pytest.mark.parametrize("breakage,msg", [("symlink", "symlink"), ("sums", "sha256 differs from"),
                                          ("video", "sha256 differs from the release manifest"),
                                          ("race", "not eval race keys"), ("code", "code pattern matches no file")])
def test_build_refuses(tmp_path, monkeypatch, breakage, msg):
    rt, cards, vids, races = fake_inputs(tmp_path, monkeypatch)
    if breakage == "symlink":
        (rt / "link").symlink_to(tmp_path / "races.tsv")
    elif breakage == "sums":
        (rt / "models" / "a.joblib").write_bytes(b"changed")
    elif breakage == "video":
        (vids / "v0.mp4").write_bytes(b"video X")  # same size, other bytes
    elif breakage == "race":
        races.write_text("1-20261108-03\n")  # excluded from the eval split
    else:
        monkeypatch.setenv("ONAIR_IDENT_CODE", "team_model/identifier/no_such_*.py")
    with pytest.raises(SystemExit, match=msg):
        man.build(build_args(tmp_path / "out", rt, vids, cards, races))
    assert not (tmp_path / "out").exists()


def test_summary_dry_run_needs_nothing():
    r = subprocess.run(["python3", "-I", str(CLOUD / "identifier_manifest.py"), "summary", "--allow-missing"],
                       capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
    assert r.returncode == 0, r.stderr
    assert "videos " in r.stdout and "/52 eval mp4" in r.stdout and "runtime not given" in r.stdout


# --- cloud scripts, --dry-run, model identifier ---------------------------------------------------------------------

@pytest.fixture
def sandbox(tmp_path):
    fb = tmp_path / "fakebin"
    fb.mkdir()
    sentinel = tmp_path / "called.txt"
    for n in FAKES:
        f = fb / n
        f.write_text(f'#!/bin/sh\necho "{n} $*" >> "{sentinel}"\nexit 97\n')
        f.chmod(0o755)
    home = tmp_path / "home"
    home.mkdir()
    env = {"PATH": f"{fb}:/usr/bin:/bin", "HOME": str(home), "ONAIR_STATE_DIR": str(tmp_path / "state"), "LANG": "C.UTF-8",
           "ONAIR_RESULTS_DIR": str(tmp_path / "results"), "ONAIR_PROTECTED_IDS": " ".join(USER_IDS),
           "ONAIR_CREATED_BY": "onair-bench", "ONAIR_PROJECT_TAG": "onair-bench"}
    return env, sentinel, tmp_path


def run(script, env, *args):
    r = subprocess.run(["bash", str(CLOUD / script), *args], env=env, capture_output=True, text=True, timeout=120)
    out = r.stdout + r.stderr
    for ln in out.splitlines():
        if ln.startswith("+ "):
            assert not any(u in ln for u in USER_IDS), ln
    return r, out


def calls(out, needle):
    return [ln for ln in out.splitlines() if ln.startswith("+ ") and needle in ln]


def first(out, needle):
    return next(i for i, ln in enumerate(out.splitlines()) if (ln.startswith("+ ") or ln.startswith("# ")) and needle in ln)


def write_state(tmp, inst=INST, net=NET):
    sd = tmp / "state"
    sd.mkdir(exist_ok=True)
    (sd / "network.env").write_text(net)
    (sd / "instance.env").write_text(inst)
    return sd


def test_launch_identifier_dry_run(sandbox):
    env, sentinel, tmp = sandbox
    r, out = run("launch.sh", env, "--dry-run", "--model", "identifier")
    assert r.returncode == 0, out
    ri = calls(out, "ec2 run-instances")
    assert len(ri) == 1 and "--instance-type g6.xlarge" in ri[0] and "iam-instance-profile" not in ri[0]
    for s in ('"DeleteOnTermination":true', "HttpTokens=required", "{Key=Baseline,Value=identifier}",
              "ResourceType=volume,Tags=[", "AssociatePublicIpAddress=true,DeleteOnTermination=true"):
        assert s in ri[0], s
    assert 'shutdown -h +180 "onair max-hours guard"' in out and "# instance.env: MODEL=identifier" in out
    prof = calls(out, "IamInstanceProfile.Arn")
    assert len(prof) == 1 and first(out, "ec2 run-instances") < first(out, "IamInstanceProfile.Arn")
    assert "no instance profile on i-DRYRUN" in out and "run.sh smoke" in out
    ing = calls(out, "authorize-security-group-ingress")
    assert len(ing) == 1 and "FromPort=22,ToPort=22,IpRanges=[{CidrIp=198.51.100.7/32" in ing[0]
    r, out = run("launch.sh", env, "--dry-run", "--model", "identifier", "--instance-type", "g6e.xlarge", "--max-hours", "4")
    assert r.returncode == 0 and 'shutdown -h +240 "onair max-hours guard"' in out and calls(out, "--instance-type g6e.xlarge")
    assert not sentinel.exists() and not (tmp / "state").exists()


def test_sync_identifier_dry_run(sandbox):
    env, sentinel, tmp = sandbox
    sd = write_state(tmp)
    rt = tmp / "rt dir"
    rt.mkdir()
    (rt / "SHA256SUMS").write_text("")
    env = dict(env, ONAIR_IDENT_RUNTIME=str(rt), ONAIR_IDENT_CARDS=str(tmp / "cards"), ONAIR_IDENT_VIDEOS=str(tmp / "v"))
    r, out = run("sync.sh", env, "--dry-run")
    assert r.returncode == 0, out
    assert "videos 0/52 eval mp4" in out and "runtime 1 files" in out and "pre-encoded clips" not in out
    rs = calls(out, "rsync -a --partial")
    assert len(rs) == 4
    assert "--files-from=" + str(sd / "ident/code.txt") in rs[0] and rs[0].endswith("ubuntu@203.0.113.20:/home/ubuntu/onair-bench/")
    assert "--delete" in rs[1] and f"'{rt}/'" in rs[1] and rs[1].endswith("ubuntu@203.0.113.20:/home/ubuntu/rt/")
    assert "--delete" in rs[2] and rs[2].endswith(":/home/ubuntu/cards/")
    assert "--files-from=" + str(sd / "ident/videos.txt") in rs[3] and rs[3].endswith(":/home/ubuntu/videos/")
    assert calls(out, "races.tsv ubuntu@203.0.113.20:/home/ubuntu/races.tsv") and calls(out, "smoke.tsv ubuntu@203.0.113.20:/home/ubuntu/smoke.tsv")
    assert calls(out, "git-commit ubuntu@203.0.113.20:/home/ubuntu/onair-bench/.ident-git-commit")
    chk = calls(out, "sha256sum --quiet -c .ident-code.sha256")
    assert len(chk) == 1 and "sha256sum --quiet -c SHA256SUMS" in chk[0] and "videos.sha256" in chk[0]
    assert not sentinel.exists() and not (sd / "ident").exists() and not any((tmp / "home").rglob("*"))


def test_run_identifier_setup_smoke_plan_status(sandbox):
    env, sentinel, tmp = sandbox
    sd = write_state(tmp)
    r, out = run("run.sh", env, "--dry-run", "setup")
    assert r.returncode == 0 and calls(out, "bash /home/ubuntu/onair-bench/gpu_baselines/cloud/identifier_setup.sh 180 L4"), out
    order = [first(out, x) for x in ("describe-security-groups --group-ids sg-0def --query 'SecurityGroups[0].Tags",
                                     "identifier_setup.sh 180 L4",
                                     "revoke-security-group-egress --group-id sg-0def --ip-permissions 'IpProtocol=-1,IpRanges=[{CidrIp=0.0.0.0/0}]'",
                                     "SecurityGroups[0].IpPermissionsEgress",
                                     "modify-instance-metadata-options --instance-id i-0abc --http-endpoint disabled",
                                     "MetadataOptions.[State,HttpEndpoint]", "for u in http://1.1.1.1/ https://pypi.org/simple/",
                                     "# instance.env: EGRESS=off", "# instance.env: IMDS=off",
                                     "modify-vpc-attribute --vpc-id vpc-0aaa --enable-dns-hostnames '{\"Value\":false}'",
                                     "modify-vpc-attribute --vpc-id vpc-0aaa --enable-dns-support '{\"Value\":false}'",
                                     "# network.env: NET_DNS=off", "getent hosts pypi.org")]
    assert order == sorted(order) and not calls(out, "authorize-security-group-egress")
    assert "IMDS reachable" in out and "curl -fs -m 3 -X PUT http://169.254.169.254/latest/api/token" in out
    sd.joinpath("instance.env").write_text(INST + "EGRESS=off\n")  # recorded: a rerun opens egress for the setup first
    r, out = run("run.sh", env, "--dry-run", "setup")
    assert r.returncode == 0 and first(out, "authorize-security-group-egress --group-id sg-0def") < \
        first(out, "# instance.env: EGRESS=on") < first(out, "identifier_setup.sh") < first(out, "revoke-security-group-egress")
    sd.joinpath("instance.env").write_text(INST)
    r, out = run("run.sh", env, "--dry-run", "smoke")
    assert r.returncode == 0, out
    dl = first(out, "s/^USEC=//p")
    rec = first(out, "# instance.env: SMOKE_ID=")
    start = first(out, "identifier_plan.sh smoke")
    assert dl < rec < start and "-team-v12-gpu-smoke 1-20261101-01 >" in out.splitlines()[start]
    assert calls(out, "tail -n +1 --pid=") and "smoke 1-20261101-01 needs ~18 min" in out
    r, out = run("run.sh", env, "--dry-run", "smoke", "1-20261101-0x")
    assert r.returncode != 0 and "bad race key" in out
    r, out = run("run.sh", dict(env, ONAIR_IDENT_DEST=str(tmp / "dest"), PLAN_ENV="POST_PLAN_SHUTDOWN_MIN=20"),
                 "--dry-run", "plan", "20261130-1000-team-v12-gpu-ops")
    assert r.returncode == 0, out
    assert first(out, "cd /home/ubuntu/out 2> /dev/null && ls -d -- */DONE") < first(out, "s/^USEC=//p") < \
        first(out, "# instance.env: RUN_ID=20261130-1000-team-v12-gpu-ops") < first(out, "identifier_plan.sh full")
    assert f"# instance.env: RUN_DEST={tmp / 'dest'}" in out
    st = calls(out, "identifier_plan.sh full 20261130-1000-team-v12-gpu-ops")
    assert len(st) == 1 and "env POST_PLAN_SHUTDOWN_MIN=20 nohup setsid" in st[0] and "the full run (52 races, 0 done earlier)" in out
    r, out = run("run.sh", dict(env, PLAN_ENV="X=1; rm -rf /"), "--dry-run", "plan")
    assert r.returncode != 0 and "bad PLAN_ENV" in out and "RUN_ID=" not in out and not calls(out, "ssh")
    r, out = run("run.sh", env, "--dry-run", "status")
    assert r.returncode != 0 and "no plan started" in out
    r, out = run("run.sh", env, "--dry-run", "hf-login")
    assert r.returncode != 0 and "only needed for proactvl" in out
    assert (sd / "instance.env").read_text() == INST and not sentinel.exists()


def test_run_identifier_deadline_check(sandbox):
    env, sentinel, tmp = sandbox
    write_state(tmp, inst=INST.replace("SHUTDOWN_MIN=180", "SHUTDOWN_MIN=60"))  # placeholder power-off in 60 min
    r, out = run("run.sh", env, "--dry-run", "plan")
    assert r.returncode != 0 and re.search(r"only ~(49|50) min left", out) and "pass --force" in out
    assert not calls(out, "identifier_plan.sh full")
    r, out = run("run.sh", env, "--dry-run", "--force", "plan")
    assert r.returncode == 0 and calls(out, "identifier_plan.sh full"), out
    assert not sentinel.exists()


def test_fetch_identifier_dry_run(sandbox):
    env, sentinel, tmp = sandbox
    write_state(tmp, inst=INST + f"SMOKE_ID=20261130-0930-team-v12-gpu-smoke\nSMOKE_DEST={tmp / 'results/20261130-0930-team-v12-gpu-smoke'}\n"
                f"RUN_ID=20261130-1000-team-v12-gpu-ops\nRUN_DEST={tmp / 'dest'}\n")
    r, out = run("fetch.sh", env, "--dry-run")
    assert r.returncode == 0, out
    rs = calls(out, "rsync -rt --no-links --no-specials --no-devices --chmod=Du=rwx,Dgo=rx,Fu=rw,Fgo=r --max-size=500M")
    assert len(rs) == 2 and rs[0].endswith(f"ubuntu@203.0.113.20:/home/ubuntu/ident/20261130-1000-team-v12-gpu-ops/ {tmp / 'dest'}/")
    assert rs[1].endswith(f"ubuntu@203.0.113.20:/home/ubuntu/out/ {tmp / 'dest'}/out/")
    assert "--expect 52 --require-finish" in out
    r, out = run("fetch.sh", env, "--dry-run", "20261130-0930-team-v12-gpu-smoke")
    rs = calls(out, "rsync -rt --no-links")
    assert r.returncode == 0 and len(rs) == 1 and rs[0].endswith(f"{tmp / 'results/20261130-0930-team-v12-gpu-smoke'}/")
    assert "identifier_gate.py " in out and " --expect 1 --require-finish --max-skip 0.30 --json " in out
    assert not sentinel.exists() and not (tmp / "dest").exists() and not (tmp / "results").exists()


def test_teardown_identifier_refuses_unfetched_runs(sandbox):
    env, sentinel, tmp = sandbox
    smoke, full = tmp / "results/20261130-0930-team-v12-gpu-smoke", tmp / "dest"
    write_state(tmp, inst=INST + f"SMOKE_ID=20261130-0930-team-v12-gpu-smoke\nSMOKE_DEST={smoke}\n"
                f"RUN_ID=20261130-1000-team-v12-gpu-ops\nRUN_DEST={full}\n")
    full.mkdir(parents=True)
    (full / "PLAN_DONE").touch()
    r, out = run("teardown.sh", env, "--dry-run")
    assert r.returncode != 0 and "plan 20261130-0930-team-v12-gpu-smoke: no PLAN_DONE / PLAN_FAILED" in out
    smoke.mkdir(parents=True)
    (smoke / "PLAN_FAILED").touch()
    r, out = run("teardown.sh", env, "--dry-run")
    assert r.returncode == 0 and calls(out, "terminate-instances --instance-ids i-0abc"), out
    assert calls(out, "delete-security-group --group-id sg-0def") and calls(out, "delete-key-pair --key-pair-id key-0123")
    assert calls(out, "ec2 describe-instances --filters Name=tag:Project,Values=onair-bench") and "teardown OK" in out
    assert not sentinel.exists()


# --- identifier_plan.sh, run locally ----------------------------------------------------------------------------------

SMART_SUDO = r"""#!/bin/sh
# fake sudo: logs every call; runs `-n -u USER -- CMD` as this user (the inputs count as read-only: `test` fails);
# pkill finds nothing, chown and shutdown succeed
echo "sudo $*" >> "LOG"
[ "$1" = -n ] && shift
case "$1" in
  -u) shift 2; [ "$1" = -- ] && shift
      case "$1" in test) exit ${FAKE_IDENT_CAN_WRITE:-1} ;; esac
      exec "$@" ;;
  pkill) exit 1 ;;
  *) exit 0 ;;
esac
"""

FAKE_RUNNER = """import argparse, csv, json, os, sys
from pathlib import Path
ap = argparse.ArgumentParser()  # run_races.py's interface (team_model/identifier/run_races.py)
for k in ("--runtime", "--videos", "--cards", "--races-file", "--out", "--condition", "--mask-check", "--timeout-s"):
    ap.add_argument(k)
a = ap.parse_args()
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\\n")
with open(a.races_file, newline="") as f:
    r = csv.DictReader(f, delimiter="\\t")
    rows = list(r)
if r.fieldnames != ["race_key", "mp4", "mp4_sha256"] or len(rows) != 1:
    sys.exit(2)
if os.environ.get("FAKE_REFUSE"):
    print("refused, nothing run", file=sys.stderr)
    sys.exit(2)
k, out = rows[0]["race_key"], Path(a.out)
out.mkdir(parents=True, exist_ok=True)
(out / "status.tsv").write_text("race_key\\texit_code\\n" + k + "\\n")
if a.mask_check:
    (out / "mask_check.json").write_text(json.dumps({"identical": not os.environ.get("FAKE_MASK_DIFF")}))
    sys.exit(1 if os.environ.get("FAKE_MASK_DIFF") else 0)
fail = os.environ.get("FAKE_FAIL", "").split(",")
d = out / k
d.mkdir(exist_ok=True)
(d / "live.json").write_text(json.dumps(LIVE))
if "all" in fail or k in fail:
    sys.exit(1)
(d / "DONE").write_text("{}")
"""


def plan_env(tmp_path, minutes_left=360, **extra):
    import hashlib
    h = tmp_path / "home"
    for d in ("rt", "videos", "cards", "ident"):
        (h / d).mkdir(parents=True, exist_ok=True)
    (h / "rt" / "w.pt").write_bytes(b"weights")
    (h / "rt" / "SHA256SUMS").write_text(f"{hashlib.sha256(b'weights').hexdigest()}  w.pt\n")
    ev = man.release()
    (h / "races.tsv").write_text("\n".join([man.TSV_HEADER] + [man.tsv_row(k, ev) for k in RACES]) + "\n")
    (h / "smoke.tsv").write_text(f"{man.TSV_HEADER}\n{man.tsv_row(RACES[0], ev)}\n")
    (h / "ident" / "env.txt").write_text("torch==2.12.1+cu132\n")
    fb = tmp_path / "fakebin"
    fb.mkdir(exist_ok=True)
    (fb / "sudo").write_text(SMART_SUDO.replace("LOG", str(tmp_path / "sudo.log")))
    (fb / "nvidia-smi").write_text("#!/bin/sh\ncase \"$*\" in *query-compute-apps*) exit 0 ;; *) echo timestamp ;; esac\n")
    for f in fb.iterdir():
        f.chmod(0o755)
    runner = tmp_path / "fake_run_races.py"
    runner.write_text(FAKE_RUNNER.replace("LIVE", repr(live())))
    sums = tmp_path / "code.sha256"
    rel = "gpu_baselines/cloud/identifier_plan.sh"
    sums.write_text(f"{hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()}  {rel}\n")
    shut = tmp_path / "scheduled"
    shut.write_text(f"USEC={int((time.time() + minutes_left * 60) * 1e6)}\nMODE=poweroff\n")
    return {"PATH": f"{fb}:/usr/bin:/bin", "HOME": str(h), "LANG": "C.UTF-8", "IDENT_HOME": str(h),
            "IDENT_PY": "/usr/bin/python3", "IDENT_RUNNER": str(runner), "IDENT_CODE_SUMS": str(sums),
            "SHUTDOWN_FILE": str(shut), "FAKE_LOG": str(tmp_path / "runner.log"), **extra}


def plan(env, *args):
    return subprocess.run(["bash", str(CLOUD / "identifier_plan.sh"), *args], env=env, capture_output=True, text=True,
                          timeout=120)


def shutdowns(tmp_path):
    f = tmp_path / "sudo.log"
    return [ln for ln in f.read_text().splitlines() if " shutdown " in ln] if f.exists() else []


def runner_calls(tmp_path):
    f = tmp_path / "runner.log"
    return [json.loads(ln) for ln in f.read_text().splitlines()] if f.exists() else []


def test_plan_smoke(tmp_path):
    env = plan_env(tmp_path)
    r = plan(env, "smoke", "20261130-0930-team-v12-gpu-smoke", RACES[0])
    run_dir = tmp_path / "home/ident/20261130-0930-team-v12-gpu-smoke"
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
    assert (run_dir / "PLAN_DONE").exists() and not (run_dir / "PLAN_FAILED").exists()
    c = runner_calls(tmp_path)
    assert len(c) == 2
    assert c[0][c[0].index("--mask-check") + 1] == RACES[0] and c[0][c[0].index("--out") + 1] == str(run_dir / "mask_check")
    assert (run_dir / "races" / "mask_check.tsv").read_text().splitlines()[1].startswith(RACES[0] + "\t")
    assert c[1][c[1].index("--out") + 1] == str(run_dir / "out") and "--mask-check" not in c[1]
    for x in c:
        assert x[x.index("--condition") + 1] == "masked" and x[x.index("--runtime") + 1] == str(tmp_path / "home/rt")
    assert (run_dir / "out" / RACES[0] / "live.json").exists() and (run_dir / "out" / RACES[0] / "DONE").exists()
    cmd = (run_dir / "command.txt").read_text()
    assert len(cmd.splitlines()) == 2 and "timeout --kill-after=30" in cmd and "/usr/bin/python3 -I -B " in cmd
    assert json.loads((run_dir / "config.json").read_text())["races"] == [RACES[0]]
    assert (run_dir / "code.sha256").exists() and (run_dir / "runtime.SHA256SUMS").exists()
    assert "torch==2.12.1+cu132" in (run_dir / "env.txt").read_text()
    assert not shutdowns(tmp_path)  # smoke: no post-run power-off
    sudo = (tmp_path / "sudo.log").read_text()
    assert f"sudo -n -u ident -- env HOME=/home/ident ONAIR_GIT_COMMIT= /usr/bin/python3 -I -B {tmp_path / 'fake_run_races.py'}" in sudo
    for d in ("home/rt", "home/videos", "home/cards", "home/smoke.tsv"):
        assert f"sudo -n -u ident -- test -w {tmp_path / d}" in sudo, d  # the inputs checked read-only for ident
    assert f"sudo -n chown ident:ident {run_dir / 'out'}" in sudo and f"sudo -n chown ident:ident {run_dir / 'mask_check'}" in sudo
    assert sudo.count("sudo -n pkill -KILL -u ident") >= 3  # before the calls and after each
    rc, out = run_gate(run_dir / "out", "--expect", 1, "--require-finish")
    assert rc == 0, out


def test_plan_full_resume_and_power_off(tmp_path):
    env = plan_env(tmp_path, FAKE_FAIL=RACES[1])
    r = plan(env, "full", "20261130-1000-team-v12-gpu-ops")
    run_dir = tmp_path / "home/ident/20261130-1000-team-v12-gpu-ops"
    log = (run_dir / "logs/plan.log").read_text()
    assert r.returncode == 0, log[-2000:]
    assert (run_dir / "done.txt").read_text().split() == [RACES[0], RACES[2]]
    assert (run_dir / "failed.txt").read_text().strip() == f"{RACES[1]} rc 1"
    assert "races: 3, done 2, failed 1" in log
    assert [x[x.index("--out") + 1] for x in runner_calls(tmp_path)] == [str(tmp_path / "home/out")] * 3
    assert shutdowns(tmp_path) == ["sudo -n shutdown -h +30 onair: identifier run ended, powering off"]
    tsv = [ln.split("\t") for ln in (run_dir / "calls.tsv").read_text().splitlines()]
    assert [(t[0], t[1]) for t in tsv] == [(RACES[0], "0"), (RACES[1], "1"), (RACES[2], "0")]

    env = plan_env(tmp_path, POST_PLAN_SHUTDOWN_MIN="off")  # second run: only the failed race is run again
    r = plan(env, "full", "20261130-1200-team-v12-gpu-ops")
    run2 = tmp_path / "home/ident/20261130-1200-team-v12-gpu-ops"
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
    assert (run2 / "skipped.txt").read_text().split() == [RACES[0], RACES[2]]
    assert (run2 / "done.txt").read_text().split() == [RACES[1]]
    assert len(runner_calls(tmp_path)) == 4
    rc, out = run_gate(tmp_path / "home/out", "--expect", 3, "--require-finish")
    assert rc == 0, out
    assert sorted(p.parent.name for p in (tmp_path / "home/out").glob("*/DONE")) == sorted(RACES)
    r = plan(env, "full", "20261130-1200-team-v12-gpu-ops")
    assert r.returncode == 2 and "already ran" in r.stderr


def test_plan_stops_before_the_deadline(tmp_path):
    env = plan_env(tmp_path, minutes_left=12)  # deadline = power-off - 10 min: the first race (~3 min) does not fit
    r = plan(env, "full", "20261130-1000-team-v12-gpu-ops")
    run_dir = tmp_path / "home/ident/20261130-1000-team-v12-gpu-ops"
    log = (run_dir / "logs/plan.log").read_text()
    assert r.returncode == 4 and (run_dir / "PLAN_FAILED").exists() and not (run_dir / "PLAN_DONE").exists()
    assert f"stopped before the deadline: {RACES[0]} needs" in log and "comes first (stop; volume kept)" in log
    assert not runner_calls(tmp_path) and not shutdowns(tmp_path)


def test_plan_stops_after_three_failures_in_a_row(tmp_path):
    env = plan_env(tmp_path, FAKE_FAIL="all")
    ev = man.release()
    (tmp_path / "home/races.tsv").write_text("\n".join([man.TSV_HEADER] + [man.tsv_row(k, ev) for k in RACES + ["1-20261101-04", "1-20261101-05"]]) + "\n")
    r = plan(env, "full", "20261130-1000-team-v12-gpu-ops")
    run_dir = tmp_path / "home/ident/20261130-1000-team-v12-gpu-ops"
    assert r.returncode == 1 and (run_dir / "PLAN_FAILED").exists()
    assert len(runner_calls(tmp_path)) == 3 and "3 races failed in a row" in (run_dir / "logs/plan.log").read_text()


@pytest.mark.parametrize("breakage,msg", [("code", "code differs from the synced sha256 list"),
                                          ("rt", "runtime fails its SHA256SUMS"), ("guard", "no scheduled shutdown")])
def test_plan_refuses_unverified_inputs(tmp_path, breakage, msg):
    env = plan_env(tmp_path)
    if breakage == "code":
        Path(env["IDENT_CODE_SUMS"]).write_text("0" * 64 + "  gpu_baselines/cloud/identifier_plan.sh\n")
    elif breakage == "rt":
        (tmp_path / "home/rt/w.pt").write_bytes(b"other")
    else:
        Path(env["SHUTDOWN_FILE"]).write_text("")
    r = plan(env, "smoke", "20261130-0930-team-v12-gpu-smoke", RACES[0])
    assert r.returncode == 1 and msg in r.stdout + r.stderr and not runner_calls(tmp_path)


def test_plan_smoke_mask_check_differs_and_refusal(tmp_path):
    env = plan_env(tmp_path, FAKE_MASK_DIFF="1")
    r = plan(env, "smoke", "20261130-0930-team-v12-gpu-smoke", RACES[0])
    run_dir = tmp_path / "home/ident/20261130-0930-team-v12-gpu-smoke"
    log = (run_dir / "logs/plan.log").read_text()
    assert r.returncode == 1 and (run_dir / "PLAN_FAILED").exists() and "masked and ticker runs differ" in log
    assert len(runner_calls(tmp_path)) == 2 and (run_dir / "out" / RACES[0] / "DONE").exists()  # the race still ran
    env = plan_env(tmp_path / "b", FAKE_REFUSE="1")
    r = plan(env, "full", "20261130-1000-team-v12-gpu-ops")
    run_dir = tmp_path / "b/home/ident/20261130-1000-team-v12-gpu-ops"
    log = (run_dir / "logs/plan.log").read_text()
    assert r.returncode == 1 and "refused its inputs (exit 2" in log and len(runner_calls(tmp_path / "b")) == 1
    (tmp_path / "c").mkdir()
    env = plan_env(tmp_path / "c")
    (tmp_path / "c/home/races.tsv").write_text("\n".join(RACES) + "\n")  # not a races.tsv
    r = plan(env, "full", "20261130-1000-team-v12-gpu-ops")
    assert r.returncode == 1 and "is not a races.tsv" in r.stdout + r.stderr and not runner_calls(tmp_path / "c")


def test_plan_refuses_bad_arguments(tmp_path):
    for args in (["smoke", "20261130-0930-x"], ["smoke", "20261130-0930-x", "race"], ["full"], ["full", "x"],
                 ["full", "20261130-0930-x", RACES[0]], ["other", "20261130-0930-x"]):
        r = subprocess.run(["bash", str(CLOUD / "identifier_plan.sh"), *args], capture_output=True, text=True, timeout=30,
                           env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)})
        assert r.returncode == 2 and "usage: identifier_plan.sh" in r.stderr, args
    r = subprocess.run(["bash", str(CLOUD / "identifier_setup.sh"), "x"], capture_output=True, text=True, timeout=30)
    assert r.returncode == 2 and "usage: identifier_setup.sh" in r.stderr
    assert not (tmp_path / "ident").exists()


def test_run_identifier_new_full_run_only_after_fetch(sandbox):
    """Not a dry run, stopped before any call: a second full run (resume) needs the last one fetched (PLAN_DONE or
    PLAN_FAILED in its destination)."""
    env, sentinel, tmp = sandbox
    dest = tmp / "dest"
    write_state(tmp, inst=INST + f"EGRESS=off\nRUN_ID=20261130-1000-team-v12-gpu-ops\nRUN_DEST={dest}\n")
    r, out = run("run.sh", env, "plan")
    assert r.returncode != 0 and "has not ended or is not fetched" in out and not calls(out, "")
    dest.mkdir()
    (dest / "PLAN_FAILED").touch()
    r, out = run("run.sh", env, "plan")
    assert r.returncode != 0 and "run gpu_baselines/cloud/sync.sh first" in out and not calls(out, "")
    assert not sentinel.exists()


# --- lanes ------------------------------------------------------------------------------------------------------------

def test_split_is_disjoint_balanced_and_pins_the_smoke_race():
    ev = man.release()
    spec = man.lanes_spec(sorted(ev), ev, 2)
    a, b = spec["split"]
    assert set(a).isdisjoint(b) and sorted(a + b) == sorted(ev) and len(a) == len(b) == 26
    assert man.SMOKE_RACE in a
    cost = [sum(ev[k]["duration_s"] + 60 for k in lane) for lane in (a, b)]
    assert [round(c) for c in cost] == spec["seconds"] and abs(cost[0] - cost[1]) <= max(ev[k]["duration_s"] + 60 for k in ev)
    assert abs(cost[0] - cost[1]) < 120  # 41 s apart on the 52 eval races
    assert man.lanes_spec(sorted(ev), ev, 2) == spec  # deterministic: every lane's build gets the same split
    three = man.lanes_spec(sorted(ev), ev, 3)["split"]
    assert sorted(sum(three, [])) == sorted(ev) and man.lanes_spec(sorted(ev), ev, 1)["split"] == [sorted(ev)]
    r = subprocess.run([sys.executable, "-I", str(CLOUD / "identifier_manifest.py"), "split", "--lanes", "2"],
                       capture_output=True, text=True, check=True)
    assert r.stdout.startswith("lane 1: 26 races, ~85 min") and "\nlane 2: 26 races" in r.stdout


def test_build_per_lane(tmp_path, monkeypatch):
    rt, cards, vids, races = fake_inputs(tmp_path, monkeypatch)
    l1, l2 = tmp_path / "lane1", tmp_path / "lane2"
    man.build(build_args(l1, rt, vids, cards, races, lanes=2, lane=1))
    man.build(build_args(l2, rt, vids, cards, races, lanes=2, lane=2, check_lanes=[l1 / "lanes.json"]))
    r1, r2 = [(d / "races.tsv").read_text().splitlines()[1:] for d in (l1, l2)]
    r1, r2 = [x.split("\t")[0] for x in r1], [x.split("\t")[0] for x in r2]
    assert not (l2 / "smoke.tsv").exists()
    assert r1 == [RACES[0]] and r2 == [RACES[1]]  # smoke race pinned to lane 1
    assert (l1 / "videos.txt").read_text().split() == ["v0.mp4"] and (l2 / "videos.txt").read_text().split() == ["v1.mp4"]
    assert (l1 / "lanes.json").read_text() == (l2 / "lanes.json").read_text()
    races.write_text(RACES[1] + "\n")  # another races file: another split
    with pytest.raises(SystemExit, match="records another lane split"):
        man.build(build_args(tmp_path / "x", rt, vids, cards, races, lanes=2, lane=2, check_lanes=[l1 / "lanes.json"]))


def lane_outs(tmp_path, split, extra=None):
    outs = []
    for i, lane in enumerate(split, 1):
        d = tmp_path / f"lane{i}" / "out"
        for k in lane:
            write_live(d / k)
            (d / k / "DONE").write_text("{}")
        (d / "status.tsv").write_text(f"lane {i}\n")  # run_races.py's own records differ per lane
        outs.append(d)
    spec = {"lanes": len(split), "all": sorted(sum(split, [])), "split": split}
    lj = []
    for i in range(len(split)):
        f = tmp_path / f"lanes{i + 1}.json"
        f.write_text(json.dumps(spec))
        lj.append(f)
    return outs, lj


def merge(dest, lj, outs):
    return subprocess.run([sys.executable, "-I", str(CLOUD / "identifier_manifest.py"), "merge", str(dest), "--lanes-json",
                           *map(str, lj), "--lane-out", *map(str, outs)], capture_output=True, text=True)


def test_merge_lanes(tmp_path):
    outs, lj = lane_outs(tmp_path, [[RACES[0], RACES[2]], [RACES[1]]])
    dest = tmp_path / "group" / "out"
    r = merge(dest, lj, outs)
    assert r.returncode == 0, r.stderr
    assert "merged 3 races from 2 lanes" in r.stdout
    assert (dest / "_lane1" / "status.tsv").read_text() == "lane 1\n" and (dest / "_lane2" / "status.tsv").read_text() == "lane 2\n"
    assert all((dest / k / "DONE").exists() for k in RACES)
    assert sorted(p.parent.name for p in dest.rglob("live.json")) == sorted(RACES)
    rec = json.loads((tmp_path / "group" / "merge.json").read_text())
    assert rec["races"][RACES[1]].startswith("lane 2:") and rec["lanes"] == 2
    assert run_gate(dest, "--expect", 3, "--require-finish")[0] == 0
    r = merge(dest, lj, outs)  # again: the earlier merge is kept aside, not mixed in
    assert r.returncode == 0 and len(list((tmp_path / "group").glob("out.prev-*"))) == 1
    assert len(list(dest.rglob("live.json"))) == 3


@pytest.mark.parametrize("case,msg", [("missing", f"missing (1): {RACES[2]}"), ("dup", f"duplicated: {RACES[0]}"),
                                      ("extra", "not in the races file: 1-20261101-04"),
                                      ("unknown", "race unknown: lane 2: odd/live.json"),
                                      ("notdone", f"not DONE (failed or incomplete): {RACES[2]} (lane 1"),
                                      ("conflict", f"different files at the same path: {RACES[0]}/run.log (lanes 1 and 2)")])
def test_merge_refuses(tmp_path, case, msg):
    outs, lj = lane_outs(tmp_path, [[RACES[0], RACES[2]], [RACES[1]]])
    if case == "missing":
        (outs[0] / RACES[2] / "live.json").unlink()
    elif case == "dup":
        write_live(outs[1] / RACES[0])
        (outs[1] / RACES[0] / "DONE").write_text("{}")
    elif case == "extra":
        write_live(outs[1] / "1-20261101-04")
        (outs[1] / "1-20261101-04" / "DONE").write_text("{}")
    elif case == "unknown":
        write_live(outs[1] / "odd")
    elif case == "notdone":
        (outs[0] / RACES[2] / "DONE").unlink()  # run_races.py: the race failed
    else:
        (outs[0] / RACES[0] / "run.log").write_text("a")
        (outs[1] / RACES[0]).mkdir()
        (outs[1] / RACES[0] / "run.log").write_text("b")  # a failed attempt on the other lane
    dest = tmp_path / "group" / "out"
    r = merge(dest, lj, outs)
    assert r.returncode == 1 and "MERGE FAILED" in r.stderr and msg in r.stderr, r.stderr
    assert not dest.exists() and not (tmp_path / "group" / "merge.json").exists()


def test_merge_finds_the_race_by_video_and_checks_the_split(tmp_path):
    ev = man.release()
    outs, lj = lane_outs(tmp_path, [[RACES[0]], [RACES[1]]])
    d = outs[1] / RACES[1]
    data = json.loads((d / "live.json").read_text())
    data["video"] = f"/home/ubuntu/videos/{ev[RACES[1]]['video_id']}.mp4"
    import shutil
    shutil.rmtree(d)
    (outs[1] / "r").mkdir()
    (outs[1] / "r" / "live.json").write_text(json.dumps(data))  # no race key in the path: found by its video
    (outs[1] / "r" / "DONE").write_text("{}")
    r = merge(tmp_path / "g" / "out", lj, outs)
    assert r.returncode == 0, r.stderr
    lj[1].write_text(json.dumps({"lanes": 2, "all": RACES[:2], "split": [[RACES[1]], [RACES[0]]]}))
    r = merge(tmp_path / "g2" / "out", lj, outs)
    assert r.returncode != 0 and "lanes.json differ" in r.stderr


LANE_INST = INST.replace("STAMP=20261130-090000\n", "STAMP=20261130-090000\n")


def write_lanes(tmp, lanes=(1, 2), extra=""):
    sd = tmp / "state"
    sd.mkdir(exist_ok=True)
    (sd / "network.env").write_text(NET)
    for k in lanes:
        (sd / f"lane{k}").mkdir(exist_ok=True)
        (sd / f"lane{k}" / "instance.env").write_text(
            INST.replace("i-0abc", f"i-0abc{k}").replace("sg-0def", f"sg-0def{k}").replace("key-0123", f"key-0123{k}")
            .replace("PUBLIC_IP=203.0.113.20", f"PUBLIC_IP=203.0.113.2{k}") + (extra.replace("<k>", str(k)) if extra else ""))
    return sd


def test_lane_launch_tags_names_and_guard(sandbox):
    env, sentinel, tmp = sandbox
    r, out = run("launch.sh", dict(env, LANES="2"), "--dry-run", "--model", "identifier")
    assert r.returncode != 0 and "LANES=2: set LANE=1..2" in out and not calls(out, "")
    r, out = run("launch.sh", dict(env, LANES="2", LANE="2"), "--dry-run", "--model", "identifier")
    assert r.returncode == 0, out
    ri = calls(out, "ec2 run-instances")[0]
    for s in ("{Key=Lane,Value=2}", "{Key=Name,Value=onair-gpu-baselines-identifier-lane2}", "ResourceType=network-interface,Tags=["
              "{Key=CreatedBy,Value=onair-bench},{Key=Project,Value=onair-bench},{Key=Lane,Value=2}]"):
        assert s in ri, s
    assert "--client-token onair-gpu-l2-" in ri
    assert calls(out, "create-key-pair --key-name onair-gpu-l2-") and calls(out, "--group-name onair-gpu-ssh-l2-")
    assert "{Key=Lane,Value=2}" in calls(out, "create-security-group")[0] and "{Key=Lane,Value=2}" in calls(out, "create-key-pair")[0]
    live = calls(out, "describe-instances --filters Name=tag:Project,Values=onair-bench Name=tag:Lane,Values=2")
    assert len(live) == 1 and "# instance.env: MODEL=identifier" in out
    r, out = run("launch.sh", dict(env, LANES="2", LANE="3"), "--dry-run", "--model", "identifier")
    assert r.returncode != 0 and "LANE=3 > LANES=2" in out
    assert not sentinel.exists() and not (tmp / "state").exists()


def test_lane_sync_smoke_plan(sandbox):
    env, sentinel, tmp = sandbox
    sd = write_lanes(tmp)
    env2 = dict(env, LANES="2", LANE="2")
    r, out = run("sync.sh", env2, "--dry-run")
    assert r.returncode == 0 and "lane 2/2: races 26 of 52" in out and calls(out, f"--files-from={sd}/lane2/ident/videos.txt"), out
    assert calls(out, "ubuntu@203.0.113.22:/home/ubuntu/rt/")
    r, out = run("run.sh", env2, "--dry-run", "smoke")
    assert r.returncode != 0 and "only lane 1 runs the smoke" in out and not calls(out, "")
    r, out = run("run.sh", dict(env, LANES="2", LANE="1"), "--dry-run", "smoke")
    assert r.returncode == 0 and calls(out, "ubuntu@203.0.113.21") and calls(out, "identifier_plan.sh smoke"), out
    r, out = run("run.sh", dict(env2, ONAIR_IDENT_DEST=str(tmp / "grp")), "--dry-run", "plan", "20261130-1100-team-v12-gpu-ops")
    assert r.returncode == 0, out
    assert "# ident-group.env: IDENT_GROUP=20261130-1100-team-v12-gpu-ops" in out
    assert f"# ident-group.env: IDENT_GROUP_DEST={tmp / 'grp'}" in out
    assert f"# instance.env: RUN_DEST={tmp / 'grp'}/20261130-1100-team-v12-gpu-ops-l2" in out
    assert calls(out, "identifier_plan.sh full 20261130-1100-team-v12-gpu-ops-l2") and "the full run (26 races, 0 done earlier)" in out
    assert "a real run needs lane 1's smoke gate.json" in out
    assert not (sd / "ident-group.env").exists() and not sentinel.exists()


def test_lane_plan_waits_for_the_smoke_gate(sandbox):
    """Not a dry run, stopped before any call: lane plans need lane 1's passing smoke gate.json."""
    env, sentinel, tmp = sandbox
    smoke = tmp / "results" / "20261130-1000-team-v12-gpu-smoke"
    sd = write_lanes(tmp, extra=f"EGRESS=off\nSMOKE_ID=20261130-1000-team-v12-gpu-smoke\nSMOKE_DEST={smoke}\n")
    env2 = dict(env, LANES="2", LANE="2")
    r, out = run("run.sh", env2, "plan")
    assert r.returncode != 0 and "start after the smoke gate passes" in out and not calls(out, "")
    smoke.mkdir(parents=True)
    (smoke / "gate.json").write_text(json.dumps({"pass": False}))
    r, out = run("run.sh", env2, "plan")
    assert r.returncode != 0 and "start after the smoke gate passes" in out
    smoke_t = {"p50_max": 0.5, "max_max": 2.0, "skip_max": 0.3, "expect": 1, "require_finish": True}
    (smoke / "gate.json").write_text(json.dumps({"pass": True, "thresholds": {**smoke_t, "skip_max": 0.5}}))
    r, out = run("run.sh", env2, "plan")  # passed, but with laxer thresholds than the smoke gate
    assert r.returncode != 0 and "start after the smoke gate passes" in out
    (smoke / "gate.json").write_text(json.dumps({"pass": True, "thresholds": {**smoke_t, "require_finish": False}}))
    r, out = run("run.sh", env2, "plan")
    assert r.returncode != 0 and "start after the smoke gate passes" in out
    write_live(smoke / "out" / "1-20261101-01")
    rc, gout = run_gate(smoke / "out", "--expect", 1, "--require-finish", "--max-skip", "0.30", "--json", smoke / "gate.json")
    assert rc == 0, gout  # the smoke command as printed by fetch.sh / run.sh smoke
    r, out = run("run.sh", env2, "plan")  # a passing gate.json alone is not enough: the smoke must have ended
    assert r.returncode != 0 and "start after the smoke gate passes" in out
    (smoke / "PLAN_DONE").touch()
    (smoke / "mask_check").mkdir()
    (smoke / "mask_check" / "mask_check.json").write_text(json.dumps({"identical": False}))
    r, out = run("run.sh", env2, "plan")  # the masked and ticker runs differed (live.json and DONE exist anyway)
    assert r.returncode != 0 and "start after the smoke gate passes" in out
    (smoke / "mask_check" / "mask_check.json").write_text(json.dumps({"identical": True}))
    (smoke / "PLAN_FAILED").touch()
    r, out = run("run.sh", env2, "plan")
    assert r.returncode != 0 and "start after the smoke gate passes" in out
    (smoke / "PLAN_FAILED").unlink()
    r, out = run("run.sh", env2, "plan")  # gate passed: goes on to the next check (no synced races file here)
    assert r.returncode != 0 and "run gpu_baselines/cloud/sync.sh first" in out and not calls(out, "")
    r, out = run("run.sh", dict(env2), "--skip-gate", "plan")
    assert "--skip-gate" in out and "run gpu_baselines/cloud/sync.sh first" in out
    assert not (sd / "ident-group.env").exists() and not sentinel.exists()


def test_lane_fetch_merges_in_dry_run(sandbox):
    env, sentinel, tmp = sandbox
    grp = tmp / "grp"
    sd = write_lanes(tmp, extra=f"RUN_ID=20261130-1100-team-v12-gpu-ops-l<k>\nRUN_DEST={grp}/20261130-1100-team-v12-gpu-ops-l<k>\n")
    (sd / "ident-group.env").write_text(f"IDENT_GROUP=20261130-1100-team-v12-gpu-ops\nIDENT_GROUP_DEST={grp}\n")
    r, out = run("fetch.sh", dict(env, LANES="2", LANE="1"), "--dry-run")
    assert r.returncode == 0, out
    rs = calls(out, "rsync -rt --no-links")
    assert len(rs) == 2 and rs[1].endswith(f"ubuntu@203.0.113.21:/home/ubuntu/out/ {grp}/20261130-1100-team-v12-gpu-ops-l1/out/")
    m = calls(out, "identifier_manifest.py merge")
    assert len(m) == 1 and f"merge {grp}/out --lanes-json {sd}/lane1/ident/lanes.json {sd}/lane2/ident/lanes.json" in m[0]
    assert f"--lane-out {grp}/20261130-1100-team-v12-gpu-ops-l1/out {grp}/20261130-1100-team-v12-gpu-ops-l2/out" in m[0]
    assert f"identifier_gate.py {grp}/out --expect 52" in out
    assert not grp.exists() and not sentinel.exists()


def test_lane_fetch_waits_then_fails_on_a_missing_race(sandbox, tmp_path):
    """Real merge step (no AWS: a lane state whose fetch is skipped is not possible, so the merge is run as fetch.sh
    runs it): lane 2 not fetched -> wait; both fetched, a race missing -> exit 1."""
    outs, lj = lane_outs(tmp_path, [[RACES[0]], [RACES[1], RACES[2]]])
    (outs[1] / RACES[2] / "live.json").unlink()
    r = merge(tmp_path / "grp" / "out", lj, outs)
    assert r.returncode == 1 and f"missing (1): {RACES[2]}" in r.stderr


def test_lane_teardown_keeps_the_network(sandbox):
    env, sentinel, tmp = sandbox
    sd = write_lanes(tmp)
    r, out = run("teardown.sh", dict(env, LANES="2", LANE="1"), "--dry-run")
    assert r.returncode == 0, out
    assert calls(out, "terminate-instances --instance-ids i-0abc1") and calls(out, "delete-security-group --group-id sg-0def1")
    assert calls(out, "delete-key-pair --key-pair-id key-01231") and not calls(out, "delete-vpc") and not calls(out, "delete-subnet")
    assert calls(out, "describe-instances --instance-ids i-0abc1 --query 'Reservations[0].Instances[0].[Tags[?Key=='\\''Project'\\''].Value|[0],Tags[?Key=='\\''Lane'\\''].Value|[0]]'")
    chk = calls(out, "ec2 describe-instances --filters Name=tag:Project,Values=onair-bench Name=tag:Lane,Values=1")
    assert len(chk) == 1 and not calls(out, "describe-vpcs --filters") and "the shared network stays" in out
    r, out = run("teardown.sh", dict(env, LANES="2"))  # network step, real run: refuses while lane states remain
    assert r.returncode != 0 and "lane states remain" in out and not calls(out, "")
    r, out = run("teardown.sh", dict(env, LANES="2"), "--dry-run")
    assert r.returncode == 0 and "a real run refuses here" in out, out
    assert calls(out, "delete-vpc --vpc-id vpc-0aaa") and not calls(out, "terminate-instances")
    assert calls(out, "describe-vpcs --filters Name=tag:Project,Values=onair-bench") and not calls(out, "Name=tag:Lane")
    assert not sentinel.exists()


def test_lanes_driver_dry_run_shows_both_lanes(sandbox):
    env, sentinel, tmp = sandbox
    sd = write_lanes(tmp)
    env = dict(env, DRY_RUN="1")
    for step, needle, n in (("launch", "ec2 run-instances", 2), ("sync", "rsync -a --partial", 8), ("setup", "identifier_setup.sh", 2),
                            ("plan", "identifier_plan.sh full", 2), ("status", "tail -n 15", 0), ("teardown", "terminate-instances", 2)):
        r = subprocess.run(["bash", str(CLOUD / "lanes.sh"), step], env=env, capture_output=True, text=True, timeout=120)
        out = r.stdout + r.stderr
        assert "### lane 1/2" in out and "### lane 2/2" in out, (step, out)
        assert len(calls(out, needle)) == n, (step, out)
    r = subprocess.run(["bash", str(CLOUD / "lanes.sh"), "teardown"], env=env, capture_output=True, text=True, timeout=120)
    out = r.stdout + r.stderr
    assert r.returncode == 0 and "### network (shared)" in out and calls(out, "delete-vpc --vpc-id vpc-0aaa")
    r = subprocess.run(["bash", str(CLOUD / "lanes.sh"), "smoke"], env=env, capture_output=True, text=True, timeout=120)
    out = r.stdout + r.stderr
    assert r.returncode == 0 and "### lane 1/2 (smoke)" in out and "### lane 2/2" not in out
    r = subprocess.run(["bash", str(CLOUD / "lanes.sh"), "launch"], env=dict(env, LANES="1"), capture_output=True, text=True)
    assert r.returncode != 0 and "needs LANES=2..9" in r.stderr
    assert not sentinel.exists() and (sd / "lane1" / "instance.env").exists()


def test_smoke_and_plan_refuse_while_egress_is_open(sandbox):
    """Not a dry run, stopped before any call: the untrusted code runs only after setup revoked the SG egress."""
    env, sentinel, tmp = sandbox
    write_state(tmp)
    for args in (["smoke"], ["plan"]):
        r, out = run("run.sh", env, *args)
        assert r.returncode != 0 and "egress of sg-0def is open" in out and not calls(out, ""), (args, out)
    write_state(tmp, inst=INST + "EGRESS=on\n")
    r, out = run("run.sh", env, "smoke")
    assert r.returncode != 0 and "egress of sg-0def is open" in out
    assert not sentinel.exists()


def test_plan_passes_timeouts_to_run_races(tmp_path):
    env = plan_env(tmp_path)
    r = plan(env, "smoke", "20261130-0930-team-v12-gpu-smoke", RACES[0])
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
    c = runner_calls(tmp_path)
    need = int(man.release()[RACES[0]]["duration_s"] + 60 + 0.999)
    assert c[0][c[0].index("--timeout-s") + 1] == "420" and c[1][c[1].index("--timeout-s") + 1] == str(2 * need)
    cmd = (tmp_path / "home/ident/20261130-0930-team-v12-gpu-smoke/command.txt").read_text().splitlines()
    assert cmd[1].split("timeout --kill-after=30 ")[1].startswith(f"{2 * need + 300} ")


def test_gate_explicit_max_skip_equals_the_smoke_preset(tmp_path):
    d = write_live(tmp_path / "r" / "1-20261101-01", run=72, skipped=28)  # 28%: one race over 20%, under 30%
    assert run_gate(d)[0] == 1
    rc, out = run_gate(d, "--expect", 1, "--require-finish", "--max-skip", "0.30", "--json", tmp_path / "a.json")
    assert rc == 0 and "(<= 30.0%" in out, out
    rc, _ = run_gate(d, "--smoke", "--json", tmp_path / "b.json")
    ta, tb = (json.loads((tmp_path / f).read_text())["thresholds"] for f in ("a.json", "b.json"))
    assert rc == 0 and ta == tb == {"p50_max": 0.5, "max_max": 2.0, "skip_max": 0.3, "expect": 1, "require_finish": True,
                                    "profile": "smoke"}
    assert run_gate(d, "--skip-max", "0.30")[0] == 0  # old spelling still accepted
    assert run_gate(d, "--expect", 1, "--require-finish", "--max-skip", "0.25")[0] == 1


def test_egress_is_revoked_by_setup_only(sandbox):
    """Dry runs: only setup touches the SG egress (a revoke per lane); sync, smoke, fetch, plan, status and start go
    over the inbound SSH session and never authorize egress again."""
    env, sentinel, tmp = sandbox
    env = dict(env, DRY_RUN="1")
    write_lanes(tmp)  # first setup: nothing recorded yet
    r = subprocess.run(["bash", str(CLOUD / "lanes.sh"), "setup"], env=env, capture_output=True, text=True, timeout=120)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out[-1500:]
    assert len(calls(out, "revoke-security-group-egress")) == 2 and not calls(out, "authorize-security-group-egress")
    assert len(calls(out, "--http-endpoint disabled")) == 2 and len(calls(out, "--enable-dns-support '{\"Value\":false}'")) == 1
    write_lanes(tmp, extra="EGRESS=off\nIMDS=off\nSMOKE_ID=20261130-1000-team-v12-gpu-smoke\nRUN_ID=20261130-1100-team-v12-gpu-ops-l<k>\n")
    for step in ("sync", "smoke", "plan", "status", "start", "fetch", "ingress"):
        r = subprocess.run(["bash", str(CLOUD / "lanes.sh"), step], env=env, capture_output=True, text=True, timeout=120)
        out = r.stdout + r.stderr
        assert r.returncode == 0, (step, out[-1500:])
        assert not calls(out, "security-group-egress") and not calls(out, "modify-vpc-attribute"), step
        assert not calls(out, "modify-instance-metadata-options"), step
    assert not sentinel.exists()



def test_plan_refuses_when_ident_can_write_an_input(tmp_path):
    env = plan_env(tmp_path, FAKE_IDENT_CAN_WRITE="0")
    r = plan(env, "smoke", "20261130-0930-team-v12-gpu-smoke", RACES[0])
    assert r.returncode == 1 and "ident can write" in r.stdout + r.stderr and not runner_calls(tmp_path)


def test_setup_refused_after_untrusted_code_ran(sandbox):
    env, sentinel, tmp = sandbox
    sd = write_state(tmp, inst=INST + "EGRESS=off\nIMDS=off\nSMOKE_ID=20261130-1000-team-v12-gpu-smoke\n")
    r, out = run("run.sh", env, "setup")  # real run: refused before any call
    assert r.returncode != 0 and "untrusted code has run" in out and "--reopen-egress-after-untrusted" in out
    assert not calls(out, "")
    (sd / "network.env").write_text(NET + "NET_DNS=off\n")
    r, out = run("run.sh", env, "--dry-run", "--reopen-egress-after-untrusted", "setup")
    assert r.returncode == 0, out
    order = [first(out, x) for x in ("--enable-dns-support '{\"Value\":true}'", "--enable-dns-hostnames '{\"Value\":true}'",
                                     "authorize-security-group-egress --group-id sg-0def", "identifier_setup.sh",
                                     "revoke-security-group-egress", "--enable-dns-hostnames '{\"Value\":false}'",
                                     "--enable-dns-support '{\"Value\":false}'")]
    assert order == sorted(order)
    assert not sentinel.exists()


def test_vpc_dns_off_only_after_every_lane(sandbox):
    env, sentinel, tmp = sandbox
    write_lanes(tmp)
    r, out = run("run.sh", dict(env, LANES="2", LANE="1"), "--dry-run", "setup")
    assert r.returncode == 0 and not calls(out, "modify-vpc-attribute") and "VPC DNS stays on" in out
    assert calls(out, "modify-instance-metadata-options --instance-id i-0abc1 --http-endpoint disabled")
    r, out = run("run.sh", dict(env, LANES="2", LANE="2"), "--dry-run", "setup")
    assert r.returncode == 0 and len(calls(out, "modify-vpc-attribute --vpc-id vpc-0aaa")) == 2
    r, out = run("run.sh", dict(env, LANES="2", LANE="2"), "--dry-run", "dns-off")
    assert r.returncode == 0 and calls(out, "--enable-dns-support '{\"Value\":false}'")
    r, out = run("run.sh", dict(env, LANES="2", LANE="2"), "dns-off")  # real run: lane 1 not set up -> refused
    assert r.returncode != 0 and ("not set up" in out or "not every lane" in out) and not calls(out, "")
    assert not sentinel.exists()


def test_real_runs_need_explicit_tags_and_matching_state(sandbox):
    env, sentinel, tmp = sandbox
    write_state(tmp)
    for missing in ("ONAIR_CREATED_BY", "ONAIR_PROJECT_TAG"):
        bare = {k: v for k, v in env.items() if k != missing}
        for script, args in (("network.sh", []), ("launch.sh", ["--model", "identifier"]), ("run.sh", ["status"]),
                             ("teardown.sh", []), ("backstop.sh", ["--once"])):
            r, out = run(script, bare, *args)
            assert r.returncode != 0 and "set ONAIR_CREATED_BY and ONAIR_PROJECT_TAG explicitly" in out, (missing, script, out)
            assert not calls(out, "")
    r, out = run("network.sh", {k: v for k, v in env.items() if k != "ONAIR_CREATED_BY"}, "--dry-run")
    assert r.returncode == 0 and "{Key=CreatedBy,Value=onair-bench}" in out  # a dry run keeps the default
    (tmp / "state" / "network.env").write_text(NET + "STATE_PROJECT=82-prj-yonsei\nSTATE_CREATED_BY=onair-bench\n")
    r, out = run("teardown.sh", env, "--dry-run")
    assert r.returncode != 0 and "was created with Project=82-prj-yonsei, but ONAIR_PROJECT_TAG gives onair-bench" in out
    (tmp / "state" / "network.env").write_text(NET + "STATE_PROJECT=onair-bench\nSTATE_CREATED_BY=someone\n")
    r, out = run("run.sh", env, "--dry-run", "setup")
    assert r.returncode != 0 and "was created with CreatedBy=someone" in out
    r, out = run("network.sh", dict(env, ONAIR_STATE_DIR=str(tmp / "s2")), "--dry-run")
    assert "# network.env: STATE_PROJECT=onair-bench" in out and "# network.env: STATE_CREATED_BY=onair-bench" in out
    r, out = run("launch.sh", dict(env, ONAIR_STATE_DIR=str(tmp / "s2")), "--dry-run", "--model", "identifier")
    assert "# instance.env: STATE_PROJECT=onair-bench" in out and "# instance.env: STATE_CREATED_BY=onair-bench" in out
    assert not sentinel.exists()


def fake_aws(tmp_path, script):
    fb = tmp_path / "fakebin"
    (fb / "aws").write_text("#!/bin/sh\necho \"aws $*\" >> \"" + str(tmp_path / "aws.log") + "\"\n" + script)
    (fb / "aws").chmod(0o755)


def test_launch_quota_counts_running_g_vcpus_and_lanes(sandbox):
    env, sentinel, tmp = sandbox
    fake_aws(tmp, 'case "$*" in\n *sts\\ get-caller-identity*) echo 000000000000 ;;\n *get-service-quota*) echo 8.0 ;;\n'
                  ' *describe-instance-types*) echo 4 ;;\n *CpuOptions.CoreCount*) printf "g6.xlarge\\t2\\t2\\nt3.micro\\t1\\t2\\n" ;;\n'
                  ' *) echo "unexpected $*" >&2; exit 97 ;;\nesac\n')
    sd = tmp / "state"
    sd.mkdir()
    (sd / "network.env").write_text(NET)
    env = dict(env, ONAIR_AWS_ACCOUNT_ID="000000000000", LANES="2", LANE="1")
    r, out = run("launch.sh", env, "--model", "identifier")  # 8 free needed for 2 lanes, 8 - 4 in use = 4
    assert r.returncode != 0 and "vCPU quota 8.0, 4 in use: 8 needed (2 x g6.xlarge, 4 vCPU)" in out, out
    assert "create-key-pair" not in (tmp / "aws.log").read_text()
    (sd / "lane1").mkdir()
    (sd / "lane1" / "instance.env").write_text(INST.replace("i-0abc", "i-0abc1"))
    r, out = run("launch.sh", dict(env, LANE="2"), "--model", "identifier")  # lane 1 runs: 4 needed, 4 free
    assert "G/VT vCPU: quota 8.0, in use 4, this launch and the lanes still to launch need 4" in out, out
    assert r.returncode != 0 and "create-key-pair" not in (tmp / "aws.log").read_text()  # stops at the next (fake) call


def backstop_states(tmp, launch_ago_h, extra=""):
    import time as _t
    sd = tmp / "state"
    for k in (1, 2):
        (sd / f"lane{k}").mkdir(parents=True, exist_ok=True)
        (sd / f"lane{k}" / "instance.env").write_text(
            f"INSTANCE_ID=i-0abc{k}\nLAUNCH_EPOCH={int(_t.time() - launch_ago_h[k - 1] * 3600)}\nMAX_HOURS=3\n" + extra)
    return sd


def test_backstop_dry_run_once(sandbox):
    env, sentinel, tmp = sandbox
    import time as _t
    sd = backstop_states(tmp, (3.5, 1.0))
    r, out = run("backstop.sh", dict(env, LANES="2"), "--dry-run", "--once")
    assert r.returncode == 0, out
    assert calls(out, "stop-instances --instance-ids i-0abc1") and not calls(out, "i-0abc2")
    assert "lane 2: i-0abc2 deadline" in out and "in 120 min" in out
    assert first(out, "describe-instances --instance-ids i-0abc1") < first(out, "stop-instances --instance-ids i-0abc1")
    (sd / "lane1" / "instance.env").write_text(  # run.sh start recorded a later deadline: no stop
        f"INSTANCE_ID=i-0abc1\nLAUNCH_EPOCH={int(_t.time() - 3.5 * 3600)}\nMAX_HOURS=3\nGUARD_EPOCH={int(_t.time() + 1800)}\n")
    r, out = run("backstop.sh", dict(env, LANES="2"), "--dry-run", "--once")
    assert r.returncode == 0 and not calls(out, "stop-instances") and "in 30 min" in out
    r, out = run("backstop.sh", dict(env, LANES="2"), "--dry-run", "--once", "--grace-min", "x")
    assert r.returncode != 0 and "bad --grace-min" in out
    assert not sentinel.exists() and not (sd / "backstop.log").exists()


@pytest.mark.parametrize("describe,stops,msg", [("running\\tonair-bench\\t1", True, "stopping it"),
                                                ("pending\\tonair-bench\\t1", True, "stopping it"),
                                                ("running\\tonair-bench\\t2", False, "not touching it"),
                                                ("running\\tother\\t1", False, "not touching it"),
                                                ("stopped\\tonair-bench\\t1", False, "nothing to do"),
                                                ("GONE", False, "is gone")])
def test_backstop_stops_only_tagged_running_instances(sandbox, describe, stops, msg):
    env, sentinel, tmp = sandbox
    gone = 'echo "An error occurred (InvalidInstanceID.NotFound)" >&2; exit 255' if describe == "GONE" else f'printf "{describe}\\n"'
    fake_aws(tmp, 'case "$*" in\n *sts\\ get-caller-identity*) echo 000000000000 ;;\n'
                  f' *describe-instances*) {gone} ;;\n *stop-instances*) echo stopping ;;\n *) exit 97 ;;\nesac\n')
    sd = backstop_states(tmp, (3.5, 1.0))
    (sd / "lane2" / "instance.env").unlink()
    env = dict(env, LANES="2", ONAIR_AWS_ACCOUNT_ID="000000000000")
    r, out = run("backstop.sh", env, "--once")
    assert r.returncode == 0 and msg in out, out
    log = (tmp / "aws.log").read_text()
    assert ("stop-instances --instance-ids i-0abc1" in log) == stops
    assert msg in (sd / "backstop.log").read_text() and "lane 2: no state file" in out


def test_backstop_exits_when_every_lane_is_torn_down(sandbox):
    env, sentinel, tmp = sandbox
    (tmp / "state").mkdir()
    r = subprocess.run(["bash", str(CLOUD / "backstop.sh"), "--dry-run"], env=dict(env, LANES="2"), capture_output=True,
                       text=True, timeout=30)
    assert r.returncode == 0 and "no lane has a state file: exiting" in r.stdout + r.stderr


def test_gate_skips_fifos(tmp_path):
    import os
    write_live(tmp_path / "run" / "r1")
    (tmp_path / "run" / "r2").mkdir()
    os.mkfifo(tmp_path / "run" / "r2" / "live.json")  # opening it would block
    rc, out = run_gate(tmp_path / "run")
    assert rc == 0 and "pooled over 1 files" in out and "skipped (symlink or not a regular file)" in out


def test_safe_text_strips_control_characters():
    r = subprocess.run(["bash", "-c", f'. "{CLOUD / "common.sh"}"; safe_text'], capture_output=True, timeout=30,
                       input="ok 서울\x1b]0;title\x07 \x1b[31mred\x1b[0m \u009b31m\x7f\ttab\n".encode())
    assert r.returncode == 0
    out = r.stdout.decode()
    assert "\x1b" not in out and "\x07" not in out and "\u009b" not in out and "\x7f" not in out
    assert out.startswith("ok 서울?]0;title?") and "\ttab" in out


def test_estimate_honours_the_smoke_race():
    env = {**os.environ, "ONAIR_IDENT_SMOKE_RACE": "1-20261115-11"}
    spec = man.lanes_spec(sorted(man.release()), man.release(), 2, "1-20261115-11")
    r = subprocess.run([sys.executable, "-I", str(CLOUD / "identifier_manifest.py"), "estimate", "--all-eval", "--lanes", "2",
                        "--lane", "1", "--count"], capture_output=True, text=True, check=True, env=env)
    assert int(r.stdout) == len(spec["split"][0]) and "1-20261115-11" in spec["split"][0]
    r = subprocess.run([sys.executable, "-I", str(CLOUD / "identifier_manifest.py"), "estimate", "--all-eval", "--lanes", "2",
                        "--lane", "1"], capture_output=True, text=True, check=True, env=env)
    assert int(r.stdout) == spec["seconds"][0] or abs(int(r.stdout) - spec["seconds"][0]) <= 1


def test_lanes_dry_run_without_state_files_is_the_identifier_flow(sandbox):
    env, sentinel, tmp = sandbox
    for step, needle in (("setup", "identifier_setup.sh"), ("sync", "lane 2/2: races 26 of 52"), ("plan", "identifier_plan.sh full")):
        r = subprocess.run(["bash", str(CLOUD / "lanes.sh"), "--dry-run", step], env=env, capture_output=True, text=True,
                           timeout=120)
        out = r.stdout + r.stderr
        assert r.returncode == 0 and needle in out and "remote_setup.sh" not in out and "livecc" not in out, (step, out[-1500:])
    assert not sentinel.exists()
