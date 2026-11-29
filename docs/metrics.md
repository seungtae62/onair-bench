# Metrics (metrics-v1.3)

Implementation: `src/scoring/metrics_v1.py` (version string `metrics-v1.3`). Status: v1 was pre-registered on
2026-11-23 with amendments v1.1 and v1.2 the same day; v1.3 (2026-11-28) is the pre-registration draft fixed before
any paid run, pending the team's approval. Every parameter below is fixed before any baseline is run. Readings where
the text leaves room are marked `INTERPRETATION` in the code and listed in each output's `metrics_v1.json`.

First-run scope: groups 1 to 4. Group 5 (calibration) is implemented but not reported.

## 0. Common definitions

- Dataset: `data/release/onair-v1`, split `eval` = 52 Seoul races (2026-11-01 to 2026-11-15). Race `1-20261108-03` is
  excluded (timing gap, see `docs/data.md` section 4).
- Race window `W_r = [t_start - 2.5 s, t_win + 2 s]` on the video clock (`t_start = start_offset_s`,
  `t_win = t_start + winner time`). Nothing outside `W_r` is scored. The harness uses the same window.
- Checkpoints `C_r`: non-duplicate rows of `labels/checkpoint_timeline.csv` (S1F, 1C, 2C, 3C, G3F, 4C, G1F, FIN; median
  6 per race). `t_c = t_video_first`. The truth order `O_c` keeps abreast runners as tie groups.
- System output: timed lines `l = (e_l, b_l, text_l, [kind], [confidence], [state])`. `e_l` = emission time on the
  video clock (when a listener hears the line). `b_l` = content time, the end of the newest frame the line could see
  (`t_chunk_end`). The window `W_r` applies to `b_l`, not to `e_l`.
- Claims: the frozen rule-based extractor `src/claims` (version v3.3, sha256 list in
  `results/20261120-2143-claims-v3.3/code_sha256.txt`), the same for every system and the human reference. The scorer
  refuses to run when `src/claims/extract.py` or `names.py` differ from that list. Verdicts (supported, contradicted,
  unverifiable) come from `src/scoring/judge.py`: window `[t - 3 s, t + 1 s]` around the nearest checkpoint,
  tie-group aware.
- A line's `kind` (claim, fallback, colour) is self-reported and descriptive only. Every claim of every emitted line
  counts for gain, pain and precision, whatever its kind.
- Every eval race is scored for every system. A race without lines (silence, failed run) scores 0 where a count is
  defined and is listed in `races_without_lines`.
- Statistics: per-race values, macro mean over races, 95% CI by race-cluster bootstrap (10,000 resamples).
  `src/scoring/compare_systems.py`: paired race bootstrap of system minus reference, sign-flip permutation p, Holm
  correction across the systems compared.

## 1. Confirmed-information utterance rate (CIU)

Confirmed information = pre-race facts about the participants (horse, jockey, trainer) and the race environment, fixed
before the race and checkable in official data. A system should say them when it cannot observe the order with
confidence. Facts per race come from the sheets in `data/interim/sheets/` (`docs/confirmed_info.md`).

- Order-abstain units, defined by each system's own mechanism:
  - prompt-driven systems (B1, B2, B3, B5, B6, the human reference): an emitted line with no order claim (leads, rank,
    top_k, ahead_of, last) and no finish claim (wins, finish_rank) of the frozen extractor;
  - confidence-gated systems: every line of a step that the gate routed away from asserting order, read from the step
    meta. B4 (`verifier_gated`) is mapped from its verifier meta: pass / retried_pass = order; fallback = abstain only
    when it emitted an inventory line (`fallback_source` starting with `inventory`), order when it emitted the state
    order template; outcome silent = silent step; a colour-policy step (meta `action` = colour, no verifier verdict) =
    abstain. Any other gated system writes `"order_abstain": true | false` in the
    meta of every step (see `team_model/README.md`).
  - The mechanism is declared, never inferred: B4 by its step `system` field (`GATED_SYSTEMS`), any other source by
    `metrics_v1.py --gated SOURCE`. A gated source with a line whose step is not logged, a step without gate meta, or
    gate meta on a source not declared gated is refused.
- Primary: `CIU_r` = order-abstain units carrying at least one correct confirmed fact / order-abstain units; macro over
  races. A race without units is n/a (reported with its count, not 0 and not 1).
- Correctness: a fact mention is matched to a sheet fact by runner (name or saddle number) + field + value. Correct if
  equal (numbers exact, names normalised as `src/claims/names.py`), wrong if the same runner and field carry another
  value, unconfirmed if the sheet has no such fact (reported, not ranked). The matcher
  (`src/scoring/confirmed_facts.py`) is precision first: a wrong verdict needs a sure runner reference.
- Paired precision: confirmed-fact precision = correct / (correct + wrong), always shown next to CIU.
- Silence share: silent steps / steps with content time in `W_r`, from the logged steps (`calls/<job>.jsonl`).
- Secondary: distinct correct facts per race-minute; relevance (share of participant facts whose runner is in the
  official top 3 at the nearest checkpoint within `[e - 3, e + 1] s`); interpretation / prediction share
  (descriptive).
- Sensitivity: windows where the shared order stream's top-3 confidence is at or below 0.5; per system the share of
  those windows with a correct confirmed fact, a wrong order claim, or silence (`--ambiguity-stream`).
- Caveats: the denominator follows each system's own decision, so CIU compares behaviour at each system's operating
  point; read it with TOR, P_assert and the silence share. Matcher recall depends on phrasing (sheet wording is
  matched more often than paraphrase); hand-label recall on a frozen sample of each system's order-abstain lines
  before comparing systems. The human states pre-race facts mostly before the off and after the finish, so its
  in-window CIU is low.

### 1b. Timely order-fact recall (TOR, formerly CIR), P_assert, U

Order facts per race (provisional list from the official records, `src/scoring/facts.py`): leader at every
checkpoint, top 3 at 4C and G1F, lead changes between consecutive checkpoints, winner and placings 2-3 at FIN. Each
fact `f` has an availability time `a_f` (its checkpoint's `t_c`; finish facts: the official finish time).

- TOR (binary timely recall): `f` is uttered if a claim true for `f` under the tie rules has `e` in
  `[a_f - 1 s, a_f + 5 s]` (and `b <= t_win + 2 s`). Only the first correct mention earns credit. Macro over races.
- P_assert = supported / verifiable assertive order and finish claims.
- U = (0.5 * sum_f c_f - 0.5 * N_contradicted_assertive) / |F_r| (TREC RTS gain minus pain). Saying nothing scores 0.
- Sensitivity: decayed credit `c_f = 2^(-max(0, e - a_f) / 5 s)` with W = 10 s; W in {3, 5, 8}; finish facts
  credited from `a_f - 3 s`; hedged contradicted claims at half pain.
- Edge rules: a claim before `a_f - 1 s` is premature (no credit, counted); an abreast group is stated if some order
  inside the group makes the claim true; a hedged correct mention counts (assertive-only TOR as a second column).

## 2. Latency

- Primary: time-to-mention `TTM_f = e(first correct mention of f) - a_f`, median over uttered facts, reported with the
  miss rate (censored at W). Fast wrong lines earn nothing.
- Secondary: line emission lag `e - b` (p50, p90), first-line latency (first `e` minus `t_start`), content age,
  real-time factor (processing time / media time), lag at G1F and at the finish (`commentary/realtime.py` blocks in
  each run's `metrics.json`).
- API and GPU systems run on different hardware: report the hardware with every latency row (`--hardware`).

## 3. Accuracy

3a. State order (systems that expose a running order, and the shared order stream): at each checkpoint the last state
available at or before `t_c + D` (D = 0 primary; 1 and 2 s sensitivity). Kendall tau-b against `O_c` with abreast
groups as ties (primary); top-1 (tie aware); top-3 = `|P3 ∩ O3| / 3`; strict ordered top-3; partial states: normalised
Fagin distance plus coverage. Stream rows must carry `t_available`; only rows of the oracle stub may fall back to
`t_video`.

3b. Heard order (every system, incl. the human reference): what a listener heard, without rebuilding a full ranking
from free text. Top-1 heard (leader stated correctly at c), recall@3, partial-list Fagin distance and coverage, plus
in-race order precision, finish precision and premature finish calls.

## 4. Similarity to the broadcast commentary

- Reference: Whisper transcripts (openai/whisper-large-v3-turbo) of the KRBC International broadcast
  (`data/raw/krbc_whisper`), segments on the video clock. They cover 31 of the 52 eval races (11-01, 11-07, 11-14);
  group 4 is scored on those 31 only (the others are n/a). Each used file is checked against its `SHA256SUMS`.
  The transcripts are team data, not part of the public repository: group 4 needs the team's copy in
  `data/raw/krbc_whisper/out/` (`docs/data.md` section 5); without it `metrics_v1.py` refuses to score unless run
  with `--no-text` (group 4 omitted).
  Reference lines = segments that overlap `W_r`; line time = max(segment start, `W_r` start).
- Primary: dTRACE = TRACE - floor, paired per race. TRACE (2505.11326, App. B): model lines matched one-to-one to
  reference lines by start-time proximity (cost `exp(-|ds| / 3 s)`, 5 s prune); `S_ij = (1 + cos) / 2`;
  `S_sem = F1_match * mean S_ij`; `S_time = mean exp(-|ds|)`; `TRACE = sqrt(S_sem * S_time)`. Floor = the same lines
  against the next covered eval race's reference. Embedder: sentence-transformers/all-mpnet-base-v2 through the
  OpenRouter embeddings API (paid, only with `--embed`; `--embed-fake` = hashed bag of words for mock runs).
- Secondary (comparability with MatchTime / Video2Text): ROUGE-L F in 10 s bins, BLEU-4, METEOR (nltk with WordNet,
  `scripts/fetch_nltk_data.sh`).
- Normalisation: lower case, numbers as digits, horse names / saddle numbers / colour phrases replaced by one token per
  horse in both texts.
- The human row (YouTube captions vs Whisper), where scored, is a descriptive ceiling. Similarity measures style, not correctness: a
  system can be more correct than the commentator and score lower here. An LLM judge is not part of v1.

## 5. Calibration (not reported in the first run)

y = 1 supported, 0 contradicted (unverifiable excluded). Brier score (primary), ECE (10 bins), ACE, risk-coverage
curve, AURC, E-AURC, AUGRC; coverage and precision at the deployed gate threshold.

## 6. Implementation notes

- Inputs: line files as written by `commentary/run.py` (or `team_model/convert.py`), their run dir (`calls/`,
  `metrics.json`, `<race>.*stream.jsonl`), the release labels via `src/dataset.py` / `src/scoring/truth.py`.
- Outputs per scoring dir: `metrics_v1.json`, `per_race.csv`, `fact_hits.csv`, `facts.jsonl`, `ciu_mentions.csv`,
  `state_checkpoints.csv`, `heard_checkpoints.csv`, `manifest.json` (code, input and output sha256, environment,
  embedding spend). No caption text is written.
- The human reference row: the YouTube auto captions of the broadcast (`data/interim/captions`) through the same
  extractor (`--human-claims data/processed/claims/human_asr_v3.3.jsonl`). The claim files hold caption excerpts and
  are not part of the public repository (`docs/data.md` section 5), so the scoring commands here have no human row.

## 7. Line assembly for systems that emit sub-sentence fragments

GPU streaming baselines (LiveCC, Proact-VL) emit 1 s word fragments. Fragments are joined into lines before claim
extraction: a line closes on sentence punctuation (. ! ?) or after 2 consecutive silent turns, with a cap of 3 turns;
its emission time is the emission time of its closing turn and its content window is the closing turn's
(`t_line_start` keeps the first turn). Sensitivity, fixed before any score was seen: max turns in {1, 3, 6} x
silence break {on, off} (`gpu_baselines/core.py assemble`, no GPU time).

## Sources

TREC RTS 1712.04671; StreamingBench 2411.03628; OVO-Bench 2501.05510; ProAssist 2506.05904; TRACE 2505.11326;
MMDuet 2411.17991; SoccerNet-Caption 2304.04565; MatchTime 2406.18530; LiveCC 2504.16030; Video2Text 2603.02655;
Proact-VL 2603.03447; Reliable VQA 2204.13631; Fagin, Kumar, Sivakumar 2003 (SIAM J. Discrete Math 17(1));
Guo 1706.04599; Nixon 1904.01685; Geifman 1805.08206; Traub 2407.01032.
