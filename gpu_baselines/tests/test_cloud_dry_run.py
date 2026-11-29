"""--dry-run of every gpu_baselines/cloud script : the printed AWS / ssh /
rsync calls carry the required settings, nothing is executed (fake aws, ssh, rsync, curl, scp, sudo on PATH record any
call and fail; no state, key or result files appear), no printed call names a protected resource (ONAIR_PROTECTED_IDS), and the HF token
never appears in any output.

Run: commentary/.venv/bin/python -m pytest gpu_baselines/tests/test_cloud_dry_run.py -q
"""

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CLOUD = ROOT / "gpu_baselines" / "cloud"
FAKES = ("aws", "ssh", "rsync", "curl", "scp", "sudo")
TAGS = "{Key=CreatedBy,Value=onair-bench},{Key=Project,Value=onair-bench}"
REMOTE = "/home/ubuntu/onair-bench"
USER_IDS = ("vpc-0protected000001", "subnet-0protected00001", "subnet-0protected00002", "rtb-0protected000001",
            "rtb-0protected000002", "igw-0protected000001", "acl-0protected000001", "sg-0protected0000001")  # fake ids
SECRET = "hf_THIS_TOKEN_MUST_NEVER_BE_PRINTED"
NET = ("NET_STAMP=20261124-085500\nNET_REGION=ap-northeast-2\nNET_AZ=ap-northeast-2a\nNET_VPC_ID=vpc-0aaa\nNET_IGW_ID=igw-0bbb\n"
       "NET_SUBNET_ID=subnet-0ccc\nNET_RTB_ID=rtb-0ddd\nNET_RTB_ASSOC_ID=rtbassoc-0eee\n")
INST = ("STAMP=20261124-090000\nMODEL=proactvl\nINSTANCE_TYPE=g6e.xlarge\nMAX_HOURS=14\nSHUTDOWN_MIN=840\n"
        "CLIP_PROFILE=proactvl-qwen3vl\nMY_IP=198.51.100.7\nSUBNET_ID=subnet-0ccc\nSUBNET_VPC_ID=vpc-0aaa\n"
        "KEY_NAME=onair-gpu-20261124-090000\nKEY_PAIR_ID=key-0123\nSG_ID=sg-0def\nCLIENT_TOKEN=onair-gpu-20261124-090000\n"
        "INSTANCE_ID=i-0abc\nLAUNCH_EPOCH=1763900000\nPUBLIC_IP=203.0.113.20\n")
RUN = "RUN_ID=20261124-0910-gpu-proactvl\n"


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
           "ONAIR_RESULTS_DIR": str(tmp_path / "results"), "HF_TOKEN": SECRET, "ONAIR_PROTECTED_IDS": " ".join(USER_IDS),
           "ONAIR_CREATED_BY": "onair-bench", "ONAIR_PROJECT_TAG": "onair-bench"}
    return env, sentinel, tmp_path


def run(script, env, *args):
    r = subprocess.run(["bash", str(CLOUD / script), *args], env=env, capture_output=True, text=True, timeout=120)
    out = r.stdout + r.stderr
    assert SECRET not in out
    for ln in out.splitlines():
        if ln.startswith("+ "):
            assert not any(u in ln for u in USER_IDS), ln
    return r, out


def write_state(tmp, net=NET, inst=INST):
    (tmp / "state").mkdir()
    if net:
        (tmp / "state" / "network.env").write_text(net)
    if inst:
        (tmp / "state" / "instance.env").write_text(inst)


def assert_untouched(sandbox):
    env, sentinel, tmp = sandbox
    assert not sentinel.exists(), sentinel.read_text()
    assert not (tmp / "state").exists()
    assert not any((tmp / "home").rglob("*")) and not (tmp / "results").exists()


def calls(out, needle):
    return [ln for ln in out.splitlines() if ln.startswith("+ ") and needle in ln]


def first(out, needle):
    return next(i for i, ln in enumerate(out.splitlines()) if ln.startswith("+ ") and needle in ln)


def test_network_dry_run_checks_both_instance_types(sandbox):
    r, out = run("network.sh", sandbox[0], "--dry-run")
    assert r.returncode == 0, out
    for t in ("g6.xlarge", "g6e.xlarge"):
        assert calls(out, f"describe-instance-type-offerings --location-type availability-zone --filters Name=instance-type,Values={t}")
    vpc = calls(out, "ec2 create-vpc")
    assert len(vpc) == 1 and "--cidr-block 10.251.0.0/16" in vpc[0] and "ResourceType=vpc,Tags=[" + TAGS in vpc[0]
    assert "Value=onair-gpu-baselines" in vpc[0]
    sub = calls(out, "ec2 create-subnet")
    assert len(sub) == 1 and "--cidr-block 10.251.1.0/24 --availability-zone ap-northeast-2a" in sub[0]
    assert calls(out, "create-route --route-table-id rtb-DRYRUN --destination-cidr-block 0.0.0.0/0 --gateway-id igw-DRYRUN")
    assert_untouched(sandbox)


@pytest.mark.parametrize("model,itype,hours,minutes", [("livecc", "g6.xlarge", None, 300),
                                                       ("proactvl", "g6e.xlarge", None, 840),
                                                       ("livecc", "g6e.xlarge", "3.5", 210)])
def test_launch_dry_run(sandbox, model, itype, hours, minutes):
    args = ["--dry-run", "--model", model] + (["--instance-type", itype] if model == "livecc" and itype != "g6.xlarge"
                                              else []) + (["--max-hours", hours] if hours else [])
    r, out = run("launch.sh", sandbox[0], *args)
    assert r.returncode == 0, out
    ri = calls(out, "ec2 run-instances")
    assert len(ri) == 1
    assert "terminate" not in ri[0]  # power-off stops the instance: paid results survive on the volume
    for s in (f"--instance-type {itype}", "--instance-initiated-shutdown-behavior stop",
              '"VolumeSize":200,"VolumeType":"gp3","DeleteOnTermination":true', "HttpTokens=required",
              "ResourceType=instance,Tags=[" + TAGS, "ResourceType=volume,Tags=[" + TAGS,
              "ResourceType=network-interface,Tags=[" + TAGS, f"{{Key=Baseline,Value={model}}}"):
        assert s in ri[0], s
    assert f'shutdown -h +{minutes} "onair max-hours guard"' in out
    assert f"# instance.env: MODEL={model}" in out and f"# instance.env: SHUTDOWN_MIN={minutes}" in out
    assert calls(out, f"Name=instance-type,Values={itype} Name=location,Values=ap-northeast-2a")
    key = calls(out, "ec2 create-key-pair")
    assert len(key) == 1 and "ResourceType=key-pair,Tags=[" + TAGS in key[0]
    kn = [ln for ln in out.splitlines() if ln.startswith("# instance.env: KEY_NAME=onair-gpu-")]
    assert len(kn) == 1 and out.index(kn[0]) < out.index(key[0])  # recorded before the call
    ing = calls(out, "authorize-security-group-ingress --group-id sg-DRYRUN")
    assert len(ing) == 1 and "FromPort=22,ToPort=22,IpRanges=[{CidrIp=198.51.100.7/32" in ing[0]
    tok = [ln for ln in out.splitlines() if ln.startswith("# instance.env: CLIENT_TOKEN=onair-gpu-")]
    assert len(tok) == 1 and out.index(tok[0]) < out.index(ri[0])
    assert_untouched(sandbox)


def test_launch_guards(sandbox):
    env, sentinel, tmp = sandbox
    for args, msg in ((["--dry-run"], "--model livecc|proactvl|identifier is required"),
                      (["--dry-run", "--model", "gpt"], "unknown model 'gpt'"),
                      (["--dry-run", "--model", "livecc", "--max-hours", "30"], "--max-hours must be in (0, 24]"),
                      (["--dry-run", "--model", "livecc", "--max-hours", "x"], "bad --max-hours x"),
                      (["--dry-run", "--model", "livecc", "--subnet-id", "s"], "unknown argument: --subnet-id")):
        r, out = run("launch.sh", env, *args)
        assert r.returncode != 0 and msg in out and not calls(out, ""), (args, out)
    write_state(tmp)
    r, out = run("launch.sh", env, "--model", "livecc")  # not a dry run: must stop before any call
    assert r.returncode != 0 and "run gpu_baselines/cloud/teardown.sh first" in out
    assert not sentinel.exists()


def test_real_runs_need_protected_ids_declared(sandbox):
    """Without ONAIR_PROTECTED_IDS a real (non-dry) run stops before any call; 'none' declares an empty list and a dry
    run needs no declaration."""
    env, sentinel, tmp = sandbox
    bare = {k: v for k, v in env.items() if k != "ONAIR_PROTECTED_IDS"}
    for script, args in (("network.sh", []), ("launch.sh", ["--model", "livecc"]), ("sync.sh", []), ("run.sh", ["status"]),
                         ("fetch.sh", []), ("teardown.sh", []), ("ingress.sh", [])):
        r, out = run(script, bare, *args)
        assert r.returncode != 0 and "set ONAIR_PROTECTED_IDS" in out and not calls(out, ""), (script, out)
    assert not sentinel.exists() and not (tmp / "state").exists()
    r, out = run("network.sh", bare, "--dry-run")
    assert r.returncode == 0 and "set ONAIR_PROTECTED_IDS" not in out, out
    r, out = run("network.sh", dict(bare, ONAIR_PROTECTED_IDS="none"), "--dry-run")
    assert r.returncode == 0 and calls(out, "ec2 create-vpc"), out
    assert not sentinel.exists()


def test_state_files_naming_user_resources_are_refused(sandbox):
    env, sentinel, tmp = sandbox
    sd = tmp / "bad"
    sd.mkdir()
    (sd / "network.env").write_text(NET.replace("vpc-0aaa", USER_IDS[0]))
    (sd / "instance.env").write_text(INST)
    for script, args in (("launch.sh", ["--dry-run", "--model", "livecc"]), ("teardown.sh", ["--dry-run"])):
        r, out = run(script, dict(env, ONAIR_STATE_DIR=str(sd)), *args)
        assert r.returncode != 0 and "names a protected resource, refusing" in out and not calls(out, "")
    assert not sentinel.exists()


def test_sync_dry_run_sends_clips_not_source_videos(sandbox):
    env, sentinel, tmp = sandbox
    write_state(tmp, inst=INST.replace("MODEL=proactvl", "MODEL=livecc").replace("CLIP_PROFILE=proactvl-qwen3vl",
                                                                                  "CLIP_PROFILE=livecc"))
    r, out = run("sync.sh", env, "--dry-run")
    assert r.returncode == 0, out
    assert "pre-encoded clips (livecc" in out and "0 source MP4" in out
    rs = calls(out, "rsync -a --partial")
    assert len(rs) == 1 and "--files-from=" in rs[0] and f"ubuntu@203.0.113.20:{REMOTE}/" in rs[0]
    assert calls(out, "sha256sum --quiet -c .sync.sha256")
    assert not sentinel.exists()


def test_manifest_lists_code_tables_and_profile_clips_only():
    r = subprocess.run(["python3", str(CLOUD / "manifest.py"), "--profile", "livecc", "--summary", "--allow-missing"],
                       capture_output=True, text=True, check=True)
    assert "0 source MP4" in r.stdout
    import sys
    sys.path.insert(0, str(CLOUD))
    import manifest
    fs = [str(p) for p in manifest.files("livecc", ["ticker", "masked"], allow_missing=True)]
    assert not any(f.startswith("data/raw") for f in fs)
    for need in ("gpu_baselines/core.py", "gpu_baselines/livecc/run_livecc.py", "gpu_baselines/proactvl/run_proactvl.py",
                 "gpu_baselines/env/remote_setup.sh", "gpu_baselines/env/expected_weights.json",
                 "gpu_baselines/cloud/remote_plan.sh", "commentary/racecard.py", "commentary/realtime.py",
                 "data/processed/checkpoint_timeline.csv", "data/processed/records/runners.csv"):
        assert need in fs, need
    assert all("/clips/livecc/" in f for f in fs if "/clips/" in f)
    cl = manifest.clips("livecc", ["ticker", "masked"])
    assert len(cl) == 52 * 2 * 2
    if not all(p.exists() for p in cl):  # a real sync refuses to start with clips missing
        with pytest.raises(FileNotFoundError, match="clip files missing"):
            manifest.files("livecc", ["ticker", "masked"])


def test_run_dry_run(sandbox):
    env, sentinel, tmp = sandbox
    write_state(tmp)
    r, out = run("run.sh", env, "--dry-run", "setup")
    assert r.returncode == 0 and calls(out, f"bash {REMOTE}/gpu_baselines/env/remote_setup.sh proactvl 840")
    r, out = run("run.sh", env, "--dry-run", "setup", "--fallback")
    assert calls(out, "remote_setup.sh proactvl 840 --fallback")
    r, out = run("run.sh", dict(env, PLAN_ENV="SEEDS=0,1 TAU_SENS=0.5"), "--dry-run", "plan", "20261124-0900-gpu-proactvl")
    assert r.returncode == 0, out
    start = calls(out, f"nohup setsid bash {REMOTE}/gpu_baselines/cloud/remote_plan.sh "
                       "20261124-0900-gpu-proactvl proactvl")
    assert len(start) == 1 and "env SEEDS=0,1 TAU_SENS=0.5 nohup" in start[0] and "exit 1; }; mkdir -p" in start[0]
    assert "# instance.env: RUN_ID=20261124-0900-gpu-proactvl" in out
    assert out.index("# instance.env: RUN_ID=") < out.index(start[0])
    r, out = run("run.sh", dict(env, PLAN_ENV="X=1; rm -rf /"), "--dry-run", "plan")
    assert r.returncode != 0 and "bad PLAN_ENV" in out
    for pe in ("TAU_SENS=", "TAU_SENS=off SEEDS=0", "POST_PLAN_SHUTDOWN_MIN=30"):
        r, out = run("run.sh", dict(env, PLAN_ENV=pe), "--dry-run", "plan", "20261124-0902-gpu-proactvl")
        assert r.returncode == 0 and calls(out, f"env {pe} nohup"), (pe, out)
    r, out = run("run.sh", env, "--dry-run", "status")
    assert r.returncode != 0 and "no plan started" in out
    assert (tmp / "state" / "instance.env").read_text() == INST and not sentinel.exists()


def test_hf_login_never_prints_the_token(sandbox):
    env, sentinel, tmp = sandbox
    write_state(tmp)
    r, out = run("run.sh", env, "--dry-run", "hf-login")  # SECRET is checked absent in run()
    assert r.returncode == 0 and "(stdin <- HF_TOKEN, not shown)" in out
    login = calls(out, "cat > ~/.cache/huggingface/token")
    assert len(login) == 1 and "umask 077" in login[0]
    (tmp / "x").mkdir()
    write_state(tmp / "x", inst=INST.replace("MODEL=proactvl", "MODEL=livecc"))
    r, out = run("run.sh", dict(env, ONAIR_STATE_DIR=str(tmp / "x" / "state")), "--dry-run", "hf-login")
    assert r.returncode != 0 and "only needed for proactvl" in out
    assert not sentinel.exists()


def test_fetch_dry_run(sandbox):
    run_id = "20261124-0900-gpu-livecc"
    r, out = run("fetch.sh", sandbox[0], "--dry-run", run_id)
    assert r.returncode == 0, out
    rs = calls(out, "rsync -a")
    assert len(rs) == 1 and f"ubuntu@203.0.113.10:{REMOTE}/results/{run_id}/" in rs[0]
    assert rs[0].split()[-1] == f"{sandbox[2] / 'results' / run_id}/"
    assert not (ROOT / "results" / run_id).exists()
    assert_untouched(sandbox)


ORDER = ("terminate-instances --instance-ids {i}", "wait instance-terminated --instance-ids {i}", "delete-security-group --group-id {sg}",
         "delete-key-pair --key-pair-id {key}", "disassociate-route-table --association-id {assoc}", "delete-route-table --route-table-id {rtb}",
         "detach-internet-gateway --internet-gateway-id {igw} --vpc-id {vpc}", "delete-internet-gateway --internet-gateway-id {igw}",
         "delete-subnet --subnet-id {sub}", "delete-vpc --vpc-id {vpc}")


def test_teardown_dry_run_recorded_ids_in_order(sandbox):
    env, sentinel, tmp = sandbox
    write_state(tmp)
    r, out = run("teardown.sh", env, "--dry-run")
    assert r.returncode == 0, out
    ids = dict(i="i-0abc", sg="sg-0def", key="key-0123", assoc="rtbassoc-0eee", rtb="rtb-0ddd", igw="igw-0bbb",
               vpc="vpc-0aaa", sub="subnet-0ccc")
    idx = [first(out, s.format(**ids)) for s in ORDER]
    assert idx == sorted(idx)
    assert first(out, "describe-instances --instance-ids i-0abc") < idx[0]
    for c in calls(out, " delete-") + calls(out, "terminate-instances"):
        assert "*" not in c and "Name=tag" not in c
    assert "teardown OK" in out and not calls(out, "DRYRUN") and not sentinel.exists()


def test_teardown_terminates_and_checks_stopped_instances(sandbox):
    env, sentinel, tmp = sandbox
    write_state(tmp)
    r, out = run("teardown.sh", env, "--dry-run")
    assert r.returncode == 0, out
    left = calls(out, "ec2 describe-instances --filters Name=tag:Project,Values=onair-bench")
    assert len(left) == 1 and "Name=instance-state-name,Values=pending,running,shutting-down,stopping,stopped" in left[0]
    assert calls(out, "ec2 describe-volumes --filters Name=tag:Project,Values=onair-bench")
    assert first(out, "terminate-instances --instance-ids i-0abc") < first(out, "wait instance-terminated") < \
        out.splitlines().index(left[0])  # terminate (works on stopped instances), then check that nothing remains
    assert not sentinel.exists()


def test_start_restarts_a_stopped_instance_for_fetch(sandbox):
    env, sentinel, tmp = sandbox
    write_state(tmp, inst=INST + RUN)
    r, out = run("run.sh", env, "--dry-run", "start")
    assert r.returncode == 0, out
    order = [first(out, s) for s in ("sts get-caller-identity", "describe-instances --instance-ids i-0abc --query 'Reservations[0].Instances[0].Tags",
                                     "start-instances --instance-ids i-0abc", "wait instance-running --instance-ids i-0abc",
                                     "Reservations[0].Instances[0].PublicIpAddress")]
    assert order == sorted(order)
    assert "# instance.env: PUBLIC_IP=203.0.113.11" in out
    arm = calls(out, "ubuntu@203.0.113.11 'cur=")  # the new IP; power-off re-armed (user data ran once), never later
    assert len(arm) == 1 and "sudo shutdown -h +60" in arm[0] and "earlier power-off kept" in arm[0], out
    r, out = run("run.sh", env, "--dry-run", "start", "15")
    assert r.returncode == 0 and calls(out, "sudo shutdown -h +15")
    for bad in ("2", "x", "99999"):
        r, out = run("run.sh", env, "--dry-run", "start", bad)
        assert r.returncode != 0 and "bad minutes" in out and not calls(out, "start-instances")
    assert (tmp / "state" / "instance.env").read_text() == INST + RUN and not sentinel.exists()


@pytest.mark.parametrize("minutes_left,armed", [(None, True), (10, False), (180, True)])
def test_rearm_never_postpones_an_earlier_power_off(tmp_path, minutes_left, armed):
    """The remote text of run.sh start, executed locally with a fake sudo: a restarted instance (no schedule) and one
    whose power-off is later get +60; one whose power-off comes within 60 min keeps it."""
    import time
    fb = tmp_path / "fakebin"
    fb.mkdir()
    (fb / "sudo").write_text(f'#!/bin/sh\necho "sudo $*" >> "{tmp_path / "sudo.log"}"\n')
    (fb / "sudo").chmod(0o755)
    sched = tmp_path / "scheduled"
    if minutes_left is not None:
        sched.write_text(f"USEC={int((time.time() + minutes_left * 60) * 1e6)}\nMODE=poweroff\n")
    text = subprocess.run(["bash", "-c", f'. "{CLOUD / "common.sh"}"; rearm_cmd 60 "{sched}"'], capture_output=True,
                          text=True, check=True).stdout
    r = subprocess.run(["bash", "-c", text], capture_output=True, text=True, env={"PATH": f"{fb}:/usr/bin:/bin"})
    assert r.returncode == 0, r.stderr
    if armed:
        assert (tmp_path / "sudo.log").read_text() == "sudo shutdown -h +60 onair: restarted for fetch\n"
        assert "power-off in 60 min" in r.stdout
    else:
        assert not (tmp_path / "sudo.log").exists() and "earlier power-off kept" in r.stdout


def test_teardown_finds_the_key_pair_by_name(sandbox):
    env, sentinel, tmp = sandbox
    write_state(tmp, inst=INST.replace("KEY_PAIR_ID=key-0123\n", ""))  # launch died before recording the key id
    r, out = run("teardown.sh", env, "--dry-run")
    assert r.returncode == 0, out
    look = first(out, "describe-key-pairs --key-names onair-gpu-20261124-090000")
    assert look < first(out, "describe-key-pairs --key-pair-ids key-DRYRUN-BYNAME") < \
        first(out, "delete-key-pair --key-pair-id key-DRYRUN-BYNAME")
    assert not sentinel.exists()


def test_teardown_refuses_unfetched_results(sandbox):
    env, sentinel, tmp = sandbox
    write_state(tmp, inst=INST + RUN)
    r, out = run("teardown.sh", env, "--dry-run")
    assert r.returncode != 0 and "no PLAN_DONE / PLAN_FAILED" in out and "gpu_baselines/cloud/fetch.sh" in out
    r, out = run("teardown.sh", env, "--dry-run", "--discard-results")
    assert r.returncode == 0 and calls(out, "terminate-instances --instance-ids i-0abc")
    assert not sentinel.exists()


def test_ingress_dry_run(sandbox):
    env, sentinel, tmp = sandbox
    write_state(tmp)
    r, out = run("ingress.sh", env, "--dry-run")
    assert r.returncode == 0, out
    assert first(out, "describe-security-groups --group-ids sg-0def") < first(out, "authorize-security-group-ingress") \
        < first(out, "revoke-security-group-ingress")
    assert not sentinel.exists()


def test_remote_scripts_refuse_bad_arguments(tmp_path):
    for args in (["--dry-run", "livecc"], ["20261124-0900", "livecc"], ["20261124-0900-gpu", "gpt"], ["20261124-0900-gpu"]):
        r = subprocess.run(["bash", str(CLOUD / "remote_plan.sh"), *args], capture_output=True, text=True, timeout=30,
                           cwd=tmp_path)
        assert r.returncode == 2 and "usage: remote_plan.sh RUN_ID" in r.stderr, args
    for bad in ({"TAU": "0.3; rm"}, {"SEEDS": "0,x"}, {"CLOCK": "fast"}, {"POST_PLAN_SHUTDOWN_MIN": "-1"},
                {"ONAIR_CONDITIONS": "blurred"}, {"ONAIR_CONDITIONS": "masked,masked"}, {"ONAIR_CONDITIONS": "masked;x"}):
        r = subprocess.run(["bash", str(CLOUD / "remote_plan.sh"), "20261124-0900-gpu-x", "livecc"], capture_output=True,
                           text=True, timeout=30, cwd=tmp_path, env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), **bad})
        assert r.returncode == 2 and "bad" in r.stderr, (bad, r.stderr)
    r = subprocess.run(["bash", str(ROOT / "gpu_baselines/env/remote_setup.sh"), "gpt"], capture_output=True, text=True,
                       timeout=30, cwd=tmp_path)
    assert r.returncode == 2 and "usage: remote_setup.sh" in r.stderr
    assert not (ROOT / "results" / "--dry-run").exists()


def test_plan_checks_rtf_and_deadline_and_marks_the_end():
    s = (CLOUD / "remote_plan.sh").read_text()
    assert "--rtf-after 3 --rtf-max" in s and "--deadline-epoch" in s and "PLAN_MARGIN_MIN=20" in s
    assert 'CONDITIONS=${ONAIR_CONDITIONS:-ticker,masked}' in s and '--conditions "$CONDITIONS"' in s
    assert 'touch "$RUN/PLAN_FAILED"' in s and 'touch "$RUN/PLAN_DONE"' in s and "core.py\" verify" in s
    assert "/run/systemd/shutdown/scheduled" in s and "POST_PLAN_SHUTDOWN_MIN:-45" in s
    setup = (ROOT / "gpu_baselines/env/remote_setup.sh").read_text()
    assert setup.index("pytest gpu_baselines/tests") < setup.index("# 8 GPU smoke test") < setup.rindex("--rtf-after 0")


def plan_env(tmp_path, model, hours_left, **extra):
    import time
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    fb = tmp_path / "fakebin"
    fb.mkdir(exist_ok=True)
    (fb / "sudo").write_text(f'#!/bin/sh\necho "sudo $*" >> "{tmp_path / "sudo.log"}"\n')
    (fb / "sudo").chmod(0o755)
    venv = ROOT / "commentary/.venv"
    (home / f"gpu-baselines-{model}.env").write_text(
        f"VENV={venv}\nDATA={tmp_path / 'data'}\nHF_HOME={tmp_path / 'hf'}\nHF_TOKEN_PATH={tmp_path / 'tok'}\n"
        f"REPO_DIR={tmp_path / 'repo'}\nMODEL_DIR={tmp_path / 'model'}\nCKPT=oaaoaa/proactvl_base_qwen3vl\n"
        f"CKPT_DIR={tmp_path / 'ckpt'}\nBASE_DIR={tmp_path / 'base'}\n")
    shut = tmp_path / "scheduled"
    shut.write_text(f"USEC={int((time.time() + hours_left * 3600) * 1e6)}\nWARN_WALL=1\nMODE=poweroff\n")
    return {"PATH": f"{fb}:{Path.home() / '.local/bin'}:/usr/bin:/bin", "HOME": str(home), "LANG": "C.UTF-8",
            "PLAN_FAKE": "1", "PLAN_RESULTS": str(tmp_path / "results"), "SHUTDOWN_FILE": str(shut), "CLOCK": "sim",
            "RACES": "1-20261101-01", **extra}


def plan(env, run_id, model):
    return subprocess.run(["bash", str(CLOUD / "remote_plan.sh"), run_id, model], env=env, capture_output=True,
                          text=True, timeout=300)


def test_remote_plan_end_to_end_with_fake_model(tmp_path):
    """The unattended plan script, run locally: fake model (--fake), sim clock, one race, fake shutdown file and sudo,
    results in tmp. Done -> PLAN_DONE + post-plan power-off; deadline -> PLAN_FAILED, the earlier max-hours shutdown kept;
    a crashing variant -> PLAN_FAILED with its log tail, before verify."""
    import json
    if not (ROOT / "gpu_baselines/clips/livecc/1-20261101-01.ticker.frames.json").exists():
        pytest.skip("pre-encoded test clip missing (run preencode.py --races 1-20261101-01)")
    env = plan_env(tmp_path, "livecc", 6)
    r = plan(env, "20261124-0900-gpu-livecc", "livecc")
    run_dir = tmp_path / "results/20261124-0900-gpu-livecc"
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
    assert (run_dir / "PLAN_DONE").exists() and not (run_dir / "PLAN_FAILED").exists()
    met = json.loads((run_dir / "livecc/metrics.json").read_text())
    assert met["status"] == "done" and len(met["jobs"]) == 2
    assert (run_dir / "logs/verify-livecc.log").read_text().strip() == "PASS"
    row = (run_dir / "runs_row.md").read_text()
    assert row.startswith("| 20261124-0900-gpu-livecc | GPU baseline livecc") and row.rstrip().endswith("| done |")
    assert "--fake" in (run_dir / "command.txt").read_text() and (run_dir / "code/SHA256SUMS").exists()
    cfg = json.loads((run_dir / "livecc/config.json").read_text())
    assert cfg["deadline_epoch"] and cfg["rtf_check"] == {"after_runs": 3, "max": 1.0}
    assert (tmp_path / "sudo.log").read_text() == 'sudo -n shutdown -h +45 onair: plan ended, powering off\n'
    assert "instance powers off (stops; volume kept) at" in (run_dir / "logs/plan.log").read_text()

    (tmp_path / "sudo.log").unlink()
    env = plan_env(tmp_path, "livecc", 10 / 60)  # max-hours shutdown in 10 min < 20 min margin and < 45 min
    r = plan(env, "20261124-0901-gpu-livecc", "livecc")
    run_dir = tmp_path / "results/20261124-0901-gpu-livecc"
    log = (run_dir / "logs/plan.log").read_text()
    assert r.returncode != 0 and (run_dir / "PLAN_FAILED").exists() and not (run_dir / "PLAN_DONE").exists()
    assert "stopped before the max-hours deadline" in log and "comes first (stop; volume kept)" in log
    assert not (tmp_path / "sudo.log").exists()  # never postpones the max-hours shutdown

    env = plan_env(tmp_path, "livecc", 6, RACES="1-20991231-01")  # unknown race: the runner crashes
    r = plan(env, "20261124-0902-gpu-livecc", "livecc")
    run_dir = tmp_path / "results/20261124-0902-gpu-livecc"
    log = (run_dir / "logs/plan.log").read_text()
    assert r.returncode != 0 and (run_dir / "PLAN_FAILED").exists()
    assert "livecc exited 1; log tail:" in log and "ValueError" in log and not (run_dir / "logs/verify-livecc.log").exists()


def test_remote_plan_masked_only(tmp_path):
    """ONAIR_CONDITIONS=masked: the variant replays the masked condition only, and the records say so."""
    import json
    if not (ROOT / "gpu_baselines/clips/livecc/1-20261101-01.masked.frames.json").exists():
        pytest.skip("pre-encoded test clip missing (run preencode.py --races 1-20261101-01)")
    env = plan_env(tmp_path, "livecc", 6, ONAIR_CONDITIONS="masked")
    r = plan(env, "20261124-0904-gpu-livecc", "livecc")
    run_dir = tmp_path / "results/20261124-0904-gpu-livecc"
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
    met = json.loads((run_dir / "livecc/metrics.json").read_text())
    assert met["status"] == "done" and len(met["jobs"]) == 1
    assert json.loads((run_dir / "livecc/config.json").read_text())["conditions"] == ["masked"]
    assert "--conditions masked" in (run_dir / "command.txt").read_text()
    assert "conditions: [masked]" in (run_dir / "config.yaml").read_text()
    assert " x masked (sim clock" in (run_dir / "runs_row.md").read_text()


def test_remote_plan_proactvl_without_sensitivity(tmp_path):
    import json
    if not (ROOT / "gpu_baselines/clips/proactvl-qwen3vl/1-20261101-01.ticker.frames.json").exists():
        pytest.skip("pre-encoded test clip missing")
    env = plan_env(tmp_path, "proactvl", 6, SEEDS="0", TAU_SENS="off", POST_PLAN_SHUTDOWN_MIN="off")
    r = plan(env, "20261124-0903-gpu-proactvl", "proactvl")
    run_dir = tmp_path / "results/20261124-0903-gpu-proactvl"
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
    assert sorted(p.name for p in run_dir.iterdir() if p.is_dir() and p.name.startswith("proactvl")) == \
        ["proactvl-tau0.3-seed0"]
    assert json.loads((run_dir / "proactvl-tau0.3-seed0/config.json").read_text())["settings"]["tau"] == 0.3
    assert "post-plan shutdown off" in (run_dir / "logs/plan.log").read_text() and not (tmp_path / "sudo.log").exists()
