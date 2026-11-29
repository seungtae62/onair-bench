# Team model

How to score the team's own research model exactly like the baselines: same races, same window, same claim
extractor, same metrics. Two paths:

- A. Harness plugin: the model runs inside `commentary/run.py` as `sys:<name>` (same inputs, logging, budget, replay
  and `verify` as B1, B3, B4, B5). Preferred for API models.
- B. Adapter: the model runs in its own live loop and writes one JSONL per run; `team_model/convert.py` validates it
  and converts it into the scorer's files. For models that cannot run inside the harness (e.g. a local GPU loop).

Demo of both paths on one race, mock only (no key, no video, no paid call):

```
team_model/examples/run_demo.sh            # writes results/<YYYYMMDD-HHMM>-team-demo/
```

## A. Harness plugin

Contract: `commentary/systems/base.py`. A plugin is `commentary/systems/<name>.py` defining `System`, a subclass of
`systems.base.System`, whose `step(ctx)` returns a `StepResult`. Start from the template:

```
cp commentary/systems/team_template.py commentary/systems/team_mymodel.py   # module name = system name
```

The harness loads plugins only from `commentary/systems/` and snapshots that directory into every run dir, so
`run.py verify` can replay every step. Rules: deterministic given `ctx` (no wall clock, no unseeded randomness, no
network, no official records), every model call through `ctx.call` (logged, charged to the budget, replayed),
prompt files in `commentary/prompts/systems/` and listed in `prompt_files`, options through `--sys-opt key=value`
(declared in `default_params`).

What `step(ctx)` sees at dispatch time `ctx.t_dispatch` (video clock): `ctx.race` (pre-race card and its text,
`start_offset_s`, field), `ctx.condition` (`masked` | `ticker`), `ctx.frames` (stills since the previous step, masked
in the masked condition) and `ctx.all_frames()`, `ctx.feed` (order-stream rows that exist by now), `ctx.history`
(lines already spoken), `ctx.call(...)`, `ctx.crop(...)`. It returns lines (`Line(text, kind, confidence, state)`,
kind `claim` | `fallback` | `colour` | `wait`; `wait` lines are logged, not spoken), optional `next_dispatch_at` /
`hold_s` (pacing under `--realtime dynamic`) and `meta` (logged with the step).

Gate meta contract (CIU, `docs/metrics.md` section 1): a confidence-gated system writes
`meta["order_abstain"] = True | False` on every step: True when the gate routed the step away from asserting order
(hedge, confirmed fact, colour), False when the step asserts order. The lines of order-abstain steps are its CIU
units; silent steps count as silent whatever the flag. The scorer never infers the mechanism: declare the source
gated with `--gated` (a source without the flag is scored as prompt-driven, where a unit is any line without an order
or finish claim; gate meta on an undeclared source is refused).

Run (from `commentary/`; mock first, then paid):

```
# mock, oracle feed, no video needed while needs_frames = False
uv run python -I run.py run ../results/$(date +%Y%m%d-%H%M)-team-mock --race 1-20261107-04 --mock \
  --backend openrouter --model openai/gpt-6-luna --provider-only openai --price-in 0.1 --price-out 0.5 \
  --reasoning-effort low --oracle-stream --jobs sys:team_mymodel:masked
uv run python -I run.py verify ../results/<run dir>
# real run: drop --mock (OPENROUTER_API_KEY set), add --budget-usd B; with the shared order stream
#   --stream <stream run>/stream.jsonl --realtime queue (B3 / B4 settings), or --realtime dynamic for a model that paces itself
```

Score (from the repository root):

```
uv run python -I -B src/scoring/metrics_v1.py results/<ts>-team-score --lines results/<run dir>/*.sys-team_mymodel.*.jsonl \
  --sheets data/interim/sheets --embed --gated sys:team_mymodel
```

This is the baseline scoring command plus `--gated`. `--embed` calls the embeddings API for the similarity group
(paid, capped by `--embed-budget-usd`, default $0.05); use `--embed-fake` only for mock runs (the demo does), never
for a row that is compared with the baselines (`compare_systems.py` refuses fake-embedded dirs). The similarity group
needs the team's Whisper transcripts (`docs/data.md` section 5); without them, replace `--embed` with `--no-text`.

## B. Adapter line format

One JSONL file (or several) per run; one row per spoken line, plus one row with `"text": ""` for each silent step.
Every decision step must have at least one row: a model that logs only its spoken lines under-reports silence and
breaks the CIU denominators (numbered steps with gaps are refused). Rows of a race are in speaking order (`t_emit`
non-decreasing). All times are seconds on the race video's clock (the official start is at `start_offset_s` of the
release manifest). Timing on this path is self-reported: the scorer takes `t_emit` and `t_content` as given and does
not replay the run in real time (path A does), so measure them on the live loop's own clock and report the hardware.

| Field | Type | Required | Meaning |
|---|---|---|---|
| `race_key` | str | yes | an eval race of `data/release/onair-v1` (excluded races are refused) |
| `t_emit` | number | yes | emission time `e`: when a listener would hear the line |
| `t_content` | number | yes | content time `b`: end of the newest frame the line could use; must satisfy `t_content <= t_emit` |
| `text` | str | yes | the spoken line; `""` marks a silent step |
| `kind` | str | no | `claim` (default), `fallback`, `colour` (descriptive only) |
| `step` | int | no | the model's decision step; rows of one step are contiguous and share `t_content`, `t_content_start` and `order_abstain`; numbered steps increase. Omitted: every row is its own step |
| `t_content_start` | number | no | start of the content window (default: the previous step's `t_content`) |
| `order_abstain` | bool | with `--gated` | the gate decision of the step (see the gate meta contract above); refused without `--gated` |
| `confidence` | number | no | in [0, 1], kept on the line |
| `meta` | object | no | logged with the step (merged over its rows); the key `verifier` is reserved (B4's gate record) |
| `state` | list[int\|null] | no | running order at e_l, front to back; null = unnamed place; omitted on abstain steps (carries the last state); spoken rows only; metrics_v1 3a reads it from the lines |

Refused (exit 1, every problem listed with file and line, nothing written): malformed JSON, unknown fields, wrong
types or non-finite numbers, unknown or excluded races, `t_content > t_emit` (non-causal), `t_content` past the end
of the race video, `t_content_start < 0` or `> t_content`, rows out of speaking order, content time going back
between steps, inconsistent or non-contiguous steps, gaps in the step numbers, a step mixing spoken and silent rows,
a missing `order_abstain` with `--gated` or one present without it, the reserved `meta.verifier`, a `state` that is
not a list of saddle numbers and nulls, or one on a silent row. Equal emission times in a race are moved apart by 1 ms
(as the harness does).

```
uv run python -I -B team_model/convert.py validate OUT.jsonl --gated
uv run python -I -B team_model/convert.py convert OUT.jsonl --out results/<ts>-team-lines --name mymodel \
  --model my-model-v1 --condition masked --gated
uv run python -I -B src/scoring/metrics_v1.py results/<ts>-team-score --lines results/<ts>-team-lines/*.jsonl \
  --sheets data/interim/sheets --embed --gated team:mymodel
```

The converter writes `<race>.team-<name>.<condition>.jsonl` (the harness line schema), `calls/<same>.jsonl` (one step
row per step: content window, silent flag, lines, meta incl. `order_abstain`) and `manifest.json` (input / output
sha256). Source name: `team:<name>:<model>:<condition>`. Latency (group 2) uses `t_emit - t_content`; there is no
realtime replay block, so report how the times were measured (hardware, `--hardware SOURCE=TEXT`). State-order
accuracy (group 3a) is scored from the `state` lists on the lines: each is available at its line's `t_emit`, and a
line without one keeps the last state (once a source has states, a race whose lines carry none is scored as empty
states). Heard order (group 3b) is scored from the text.

## Comparing with the baselines

Score the team model and the baselines on the same 52 races (no `--races`), then:

```
uv run python -I -B src/scoring/compare_systems.py results/<ts>-compare --dirs <score dirs> --reference <team source>
```

Report CIU next to confirmed-fact precision, TOR, P_assert and the silence share (`docs/metrics.md`).

## Files

| Path | What |
|---|---|
| `commentary/systems/team_template.py` | template plugin: LLM-free dummy that shows the gate contract (order when the stream's top-3 confidence >= threshold, else one confirmed fact) |
| `commentary/tests/test_team_template.py` | its unit tests (FakeCtx) |
| `team_model/convert.py` | adapter: validator + converter |
| `team_model/tests/test_convert.py` | adapter tests (`uv run python -I -B team_model/tests/test_convert.py`) |
| `team_model/examples/dummy_live_loop.py` | dummy external model writing the adapter format |
| `team_model/examples/run_demo.sh` | both paths end to end on one race, mock only |
