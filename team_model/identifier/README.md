# Team identifier v12: masked run on the 52 eval races

Input side for running the teammate's identifier (v12, `runtime/identifier/live_run.py`) on the onair-v1 eval races
in the masked condition, on a GPU instance. The teammate package is untrusted code with pickled models: it runs only on
the instance, never locally, and none of its files is modified.

| File | What |
|---|---|
| `make_cards.py` | local: one race card per eval race from `Race.card(odds=False)` (saddle order, English names in title case, place `서울`), `races.tsv` (race, mp4, sha256), `SHA256SUMS` |
| `masked_live_run.py` | launcher: zeroes `commentary/video.py` `TICKER_BAND` in every frame `cv2.VideoCapture.read()` / `retrieve()` returns, sets `TORCH_HOME`, runs `live_run.py` as `__main__` |
| `run_races.py` | on the instance: races one at a time, logs, `DONE` markers, `status.tsv`, `env.txt`, `run_manifest.json`, `--mask-check` |
| `../tests/test_identifier_runner.py` | tests with a fake `live_run.py`, synthetic frames and videos |

Facts about `live_run.py` the launcher relies on (read from the code, not run):

- It decodes only with `cap.read()`: one warm-up frame, then the main loop. No `grab()`, `retrieve()` or `imread()`.
- It asserts a 1920x1080 video and calls `nvidia-smi`. Its `wait_gpu()` blocks while any other process uses the GPU,
  so races run strictly one after another.
- The band (x 540-1740, y 962-1052) lies inside the identifier's own bottom mask (y >= 930, filled with 48 before
  detection and cap crops) and to the right of the race clock it reads (x 70-360). Masked and unmasked output should be
  identical; `--mask-check` measures this on one race.
- `place` appears only in its Korean sentence patterns (`"{place} {race}경주 {distance}m"`); `date` is not read.

## 1. Cards and tests (local)

```
CARDS=results/$(date +%Y%m%d-%H%M)-team-v12-cards
VIDEOS=data/raw/video/mp4        # or the folder that holds the release mp4s
ONAIR_VIDEO_DIR=$VIDEOS uv run python -I -B team_model/identifier/make_cards.py --out $CARDS --check-videos
ONAIR_VIDEO_DIR=$VIDEOS uv run python -I -B team_model/tests/test_identifier_runner.py
```

`--races KEY,KEY` writes a subset; excluded or unknown races are refused.

## 2. Instance and sync

Any instance with an NVIDIA GPU, `nvidia-smi` and Python 3.12. Environment: the teammate's pins
(`runtime/environment.txt`: torch 2.12.1+cu132, torchvision 0.27.1+cu132, opencv-python-headless 5.0.0.93, ...).
Creating and tearing down the instance is not covered here (the B2 scripts are in `gpu_baselines/cloud/`); the
commands below assume it is running and reachable over ssh.

```
RT=<teammate package>/runtime                      # ON-AIR_v11-v12_연구결과/runtime
REMOTE=ubuntu@<public ip>; SSH="ssh -i <key.pem>"; R=/home/ubuntu/onair-bench
rsync -a -e "$SSH" --relative team_model/identifier/masked_live_run.py team_model/identifier/run_races.py \
  commentary/video.py "$REMOTE:$R/"
rsync -a -e "$SSH" "$RT/" "$REMOTE:$R/team_runtime/"
rsync -a -e "$SSH" "$CARDS/" "$REMOTE:$R/cards/"
rsync -a -e "$SSH" --files-from=<(tail -n +2 "$CARDS/races.tsv" | cut -f2) "$VIDEOS/" "$REMOTE:$R/videos/"
$SSH $REMOTE "cd $R && (cd team_runtime && sha256sum -c --quiet SHA256SUMS) && (cd cards && sha256sum -c --quiet SHA256SUMS)"
$SSH $REMOTE "python3.12 -m venv ~/v12env && grep -v '^Python' $R/team_runtime/environment.txt > ~/v12req.txt && \
  ~/v12env/bin/pip install --extra-index-url https://download.pytorch.org/whl/cu132 -r ~/v12req.txt"
```

## 3. Run (on the instance)

```
COMMIT=$(git rev-parse HEAD)                       # the synced copy is not a git checkout
RUN=results/$(date +%Y%m%d-%H%M)-team-v12
PY=/home/ubuntu/v12env/bin/python
ARGS="--runtime team_runtime --videos videos --cards cards --races-file cards/races.tsv --python $PY"
# a) mask check, one race, --no-wait, masked vs ticker: expect "identical" (exit 0)
$SSH $REMOTE "cd $R && ONAIR_GIT_COMMIT=$COMMIT $PY -I -B team_model/identifier/run_races.py $ARGS \
  --out $RUN-maskcheck --mask-check 1-20261101-01"
# b) smoke: the first race, live (wall clock)
$SSH $REMOTE "cd $R && ONAIR_GIT_COMMIT=$COMMIT $PY -I -B team_model/identifier/run_races.py $ARGS --out $RUN --limit 1"
# c) all 52 races, live, detached; the race of b) is DONE and skipped; rerun the same command to resume
$SSH $REMOTE "cd $R && mkdir -p results && ONAIR_GIT_COMMIT=$COMMIT nohup $PY -I -B team_model/identifier/run_races.py \
  $ARGS --out $RUN > $RUN.driver.log 2>&1 < /dev/null &"
$SSH $REMOTE "cat $R/$RUN/status.tsv; tail -n 3 $R/$RUN.driver.log"     # progress
```

Live mode waits for the wall clock: each race takes about its video time up to the finish (+3 s) plus model loading.
`--no-wait` is a code test (no backlog, no skipped pictures), not the live run.
- One `--out` per run. Calls into it may cover all races, `--limit N` or one race each (a one-line races file); they
  merge. A call with another condition, wait mode, runtime, launcher, `--python`, package set (hash of `pip freeze`),
  card or video is refused (exit 2, no env section written); use a new `--out` instead.
- `OUT/.run_races.lock` (flock): a second `run_races.py` on the same `--out` exits 2.
- Preflight before any GPU time (exit 2): `RT/SHA256SUMS`, card keys, saddle order, card date and race against the race
  key, video sha256 against `races.tsv`.
- A race with no clock, no finish or no events stays `DONE` and is flagged (rerunning it would be cherry-picking); the
  last line of each call summarises the flags. A failed race is rerun on the next call; its earlier attempt n is kept
  as `run.<n>.log`, `command.<n>.txt`, `live.<n>.json`, `mask.<n>.json`.
- Each race run is limited to `--timeout-s` (default 1800 s, exit code 124).

## 4. Fetch and outputs

```
rsync -a -e "$SSH" "$REMOTE:$R/$RUN" "$REMOTE:$R/$RUN-maskcheck" "$REMOTE:$R/$RUN.driver.log" results/
```

| Path | What |
|---|---|
| `$RUN/<race_key>/live.json` | `live_run.py` output: card, clock, events (`kind`, `video_time`, `ready`, `line`, `statements`, `leader`, `said_order`, `group5`, ...) |
| `$RUN/<race_key>/live.srt` | the lines as subtitles |
| `$RUN/<race_key>/mask.json` | condition, band, frames decoded and masked |
| `$RUN/<race_key>/run.log`, `command.txt`, `DONE` | stdout + stderr, exact command, commit and attempt, success marker (`run.<n>.log` ... for earlier failed attempts) |
| `$RUN/status.tsv` | race_key, exit_code, seconds, attempts, flags (`no_clock`, `no_finish`, `0_events`), note (the failure, or event count and the clock start / finish `live_run.py` detected) |
| `$RUN/env.txt` | per accepted call: Python, torch / CUDA, repository commit, `RT/SHA256SUMS` sha256, `nvidia-smi`, `pip freeze` |
| `$RUN/run_manifest.json` | args, `--python`, hash of its package list, sha256 of every card, video, runtime and launcher file |
| `$RUN-maskcheck/mask_check.json` | masked vs ticker per event (`kind`, `video_time`, `said_order`, `statements`, `leader`, `group5`, `winner`, `line`); `identical` needs all of them equal |

`run_races.py` exits 1 if any race of the call failed. The lines in `live.json` are
Korean: the English rendering and the conversion to the adapter format (`team_model/convert.py`) come next
(`RENDER_EN.md`, `to_adapter.py`).
