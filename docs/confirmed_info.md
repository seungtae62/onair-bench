# Confirmed information

Definition, sources and sheet rules behind the CIU metric (`docs/metrics.md` section 1). Builder: `src/confirmed/`
(`build_sheets.py`). Sheets: `data/interim/sheets/<race_key>.json`. The fallback inventory of the baselines reads the
same facts from `commentary/prompts/systems/confirmed_sheets.txt` (generated from the sheets).

## 1. Definition and principles

- Confirmed information = facts about the actual participants (horse, jockey, trainer) and the race environment that
  are fixed before the race, do not change during it, and can be checked in official data.
- No interpretation or prediction ("in good form", "suits a front-runner").
- Live rule: nothing a live caller would not have; this race's passing order and section times are excluded.
- Relevance: a participant line is said only about a runner confirmed in the current frames, not at random.
- No added latency: no network calls during the race; every fact is prepared before the race.
- Excluded: odds and turnover, this race's result and sections, owners, prize money, training records, trial results
  and gear changes.

## 2. Sources

Shipped sheets are built locally (`build_sheets.py --local`) from the official KRA result pages of each race
(`data/raw/records/kra_html`, `kra_en_html`), keeping only pre-race card columns. An API path (`--api`) is
implemented but not run: it needs a data.go.kr service key (environment variable `DATA_GO_KR_SERVICE_KEY`, never
logged) and the APIs below. API26_2 and API4_3 response field names are unconfirmed until a first real response
(`src/confirmed/FIELD_MAP.md`).

| API (data.go.kr id) | Gives |
|---|---|
| API26_2 entry sheet detail (15058677) | race conditions; horse, jockey, trainer names; horse record, carried weight, rating |
| API214_1 race results (15063979) | past results (inputs to computed facts); weather, going |
| API4_3 race records (15058305) | English horse, jockey, trainer names |
| API27_1 career records (15058399) | not used: totals as of the query day would leak later results into past races |

## 3. Fact list

Status: card = in the local sheets; calc = computed before the race from past results (API path only); post = only in
post-race sources (fine for a benchmark on past races, not available live).

| id | Fact | Status |
|---|---|---|
| race.meeting | course and race number | card |
| race.runners | field size | card |
| race.distance | distance | card |
| race.class | class | card |
| race.name | race name (stakes races) | card (1 race) |
| race.weather | weather | post |
| race.track | going | post |
| horse.N.jockey | jockey | card |
| horse.N.trainer | trainer | card |
| horse.N.age_sex | age and sex | card |
| horse.N.weight | carried weight | card |
| horse.N.rating | rating | card (about 72% of runners) |
| horse.N.origin | origin | card |
| horse.N.career, horse.N.wins_1y | career starts and wins; wins in the last year | calc (API path) |
| horse.N.debut, layoff, last_finish, distance_record | first start, days since last start, last finish, record at this distance | calc (API path) |
| jockey.N.with_horse | jockey's starts and wins on this horse | calc (API path) |
| trainer.N.runners_here | trainer's runners in this race (only when >= 2) | card |

N = the runner's saddle number (for jockey and trainer facts, the number of the horse they ride or train).

## 4. Sheet rules

- One sheet per race, as of the final pre-race entry sheet (jockey changes and scratchings applied; actual runners
  only). The runner field equals the frozen release.
- One fact per line, all computation done when the sheet is built; lookup only during the race.
- Career figures must exclude the race itself (computed from results strictly before the race date).
- Each fact has a unique `key` (dedupe), an English `text`, and its spoken length at 3.548 words per second (the human
  commentator's measured rate); facts over 3.0 s are marked `usable: false`.
- Shipped build: 52 races, 3340 facts (47 / 62 / 74 per race at min / median / max), 3283 usable; status card 3203,
  calc 33, post 104. Bytes are deterministic (rebuild and compare).

## 5. Selection rules (system-independent)

- New order information first; a confirmed-information line only when there is nothing new to say about the order.
- Participant lines only about runners confirmed in the current frames; race-level lines when no runner is confirmed.
- A line is said at most once per race.
- Start window (between the off and the first order read-out): race-level lines first (runners, distance, race name,
  class, weather, going).

## 6. Scoring questions kept open

- An unsupported participant mention (a runner confirmed by neither the order stream nor the sheet) is not counted as
  a wrong order claim.
- Relevance is reported (share of participant facts whose runner is in the official top 3 at that moment), not
  required for credit.
- Repeating a held order earns nothing in TOR; there is no penalty for not repeating it.

## 7. Build commands

```
uv run python -I -B src/confirmed/build_sheets.py --local            # rebuild data/interim/sheets from the KRA pages
uv run python -I -B src/tests_confirmed/test_confirmed.py             # builder tests (31)
cd commentary && uv run python -I systems/fallback.py build-sheets    # regenerate prompts/systems/confirmed_sheets.txt
```
