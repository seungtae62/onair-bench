# English rendering of the team identifier's lines (render-en-v1)

`render_en.py` turns each event of the teammate's `live.json` (live_run.py, configurations v11 and v12) into English
for the frozen claim extractor (`src/claims/extract.py --version v3.3`). `to_adapter.py` writes the adapter JSONL
(team_model/README.md, path B) and pins the phrasing: `OUT.manifest.json` records the sha256 of `render_en.py` and
`to_adapter.py`, and every row's `meta.render` is `render-en-v1:<sha256[:12]>`.

How it stays faithful:

- English comes from the structured fields (`said_order`, `leader`, `statements`, `order`, `winner`, the racecard),
  never from the Korean text.
- The Korean line is rebuilt from the same fields: a port of `Lines` with its alternation counter, repeat detection,
  josa and the 11+ cap rule.
  It must equal the logged `line`, otherwise the race is refused.
  All 33 race runs used for validation rebuild exactly.
- Each sentence states one relation and nothing beyond the Korean line.

## Event -> English -> expected claims

`L` = leader label, `G` = leading-group labels, `W` = winner label.
A label is `N번 NAME` when the run used names, else `N번`.
English names appear exactly where the Korean line names a horse (leader, winner, v11 group), once per line.
Relations name numbers only.

### Both configurations

| Event | Korean pattern (live_run.py) | English | Claims (v3.3) | state | abstain |
|---|---|---|---|---|---|
| start | `{place} {race}경주 {distance}m, {N}두가 출발했습니다.` | They're off in race 4 at Seoul, a field of 9 over 1400 metres. | facts: meeting 4, runners 9, distance 1400 | omitted | true |
| time filler (long) | `{place} {race}경주 {distance}m, 출발 후 {s}초가 지났습니다.` | Race 4 at Seoul over 1400 metres, 21 seconds since the start. | facts: meeting, distance | omitted | true |
| time filler (short) | `{distance}m 경주, 출발 후 {s}초입니다.` | A 1400 metre race, 30 seconds since the start. | fact: distance | omitted | true |
| finish, winner | `결승선 통과! {W}{이/가} 가장 먼저 들어옵니다!` | Number 3, Road To Spear, is first past the post! | wins(3) (ends the running phase) | `[3]` | false |
| finish, no winner | `결승선을 통과했습니다. {place} {race}경주가 끝났습니다.` | They have crossed the line. Race 4 at Seoul is over. | fact: meeting | omitted | true |

### v12 (`said_order` = groups front to back; a stated leader opens it alone)

| Korean pattern | English | Claims (v3.3) | state |
|---|---|---|---|
| `선두는 {L}.` / `{L}{이/가} 선두입니다.` | Number 5, Unicorn Prince, leads. | leads(5) | `[5]` |
| repeat: `여전히 선두는 {L}.` / `{L}, 계속 선두입니다.` | Number 5, Unicorn Prince, still leads. | leads(5) | `[5]` |
| + ` 그 뒤로 {tail}.` / ` 이어서 {tail}.`, tail `8번, 3번과 6번 나란히` | Number 5 is ahead of number 8. Number 8 is ahead of number 3. Number 8 is ahead of number 6. Number 3 and number 6 are side by side. | ahead_of(5,8), (8,3), (8,6); the abreast pair gives none | `[5, 8, 3, 6]` |
| no leader: `앞에서부터 {tail}.` / `선두권은 앞에서부터 {tail}.`, tail `2번과 4번 나란히, 7번` | In the front group, number 2 and number 4 are side by side. Number 2 is ahead of number 7. Number 4 is ahead of number 7. | ahead_of(2,7), (4,7); no leads | `[None, 2, 4, 7]` |
| no leader, repeat: `순서는 그대로, 앞에서부터 {tail}.` / `앞에서부터 {tail}, 그대로입니다.` | the same sentences with "still" (… are still side by side. Number 2 is still ahead of number 7. …) | the same claims | the same |
| no leader, one horse: `(선두권은) 앞에서부터 9번.` | Number 9 is in the front group. | none (mention only) | `[None, 9]` |
| no leader, one abreast group: `앞에서부터 3번과 5번 나란히.` | In the front group, number 3 and number 5 are side by side. | none | `[None, 3, 5]` |

Relations link consecutive groups only, every member of one group to every member of the next.
The leader group is included: `그 뒤로 8번` says 8 is behind the leader.
That claim is implied by leads(5), but the line states it.

### v11 (`statements` = leading-group set, sorted by number; `order` = pairs)

| Korean pattern | English | Claims (v3.3) | state |
|---|---|---|---|
| `선두는 {L}.` / `{L}{이/가} 선두입니다.` / `{L}, 선두에 있습니다.` | Number 4, Wonderful Tune Up, leads. | leads(4) | `[4]` |
| repeat: `여전히 선두는 {L}.` / `{L}, 계속 선두입니다.` | Number 4, Wonderful Tune Up, still leads. | leads(4) | `[4]` |
| + ` 선두권에 {G}.` / ` {G}도 선두권입니다.` | Number 9, Senna K, is in the front group. | none | `[4, 9]` |
| no leader, new, with a pair: `선두권에 {G}. {A}{이/가} {B}보다 앞에 있습니다.` | Number 2, Centi Force, and number 7, Pns Work, are in the front group. Number 7 is ahead of number 2. | ahead_of(7,2) | `[None, 7, 2]` |
| no leader, repeat: `선두권은 그대로 {G}.` / `{G}, 계속 선두권입니다.` | Number 2, Centi Force, and number 7, Pns Work, are still in the front group. | none: the Korean repeat drops the pair | `[None, 2, 7]` |
| no leader, no pair: `선두권에 {G}{이/가} 있습니다.` / `{G}, 선두권에서 달립니다.` | Number 1, Global Hanam, number 3, Road To Spear, and number 5, Unicorn Prince, are in the front group. | none | `[None, 1, 3, 5]` |

The v11 leading group has no order of its own.
State lists it in saddle order after the leader (or after `None`), with the stated pair first.
This is a convention: v11 exposes no running order beyond the leader and that pair.

### Wording rules (checked in team_model/tests/test_identifier_render.py)

- `Number N`, never `No. N` or `the number N`.
  The resolver needs the token `number` (names.py `_numbers`), and `no` is a negation word (extract.py NEGATION).
- No `leading`, `leader` or `leading group`.
  "Number 3 and number 6 are in the leading group." extracts leads(6), a claim the model never made.
  "front group" asserts nothing.
- No number lists ("From the front: 8, 4 and 3."), since they give mentions only.
  Each relation is its own sentence; an abreast pair is rendered faithfully and gives no claim.
- An appositive name always takes a comma after it.
  Name words lose edge punctuation (`Powerful Mr.` -> `Powerful Mr`), so no name ends a sentence early.
- `at Seoul` is left out when the extractor's resolver, run on the race's own start, filler and finish sentences
  against the race's field, reads the place word as a runner.
  Examples: 11-01 R11 Love In Seoul (lost the meeting fact), 11-15 R06 Soul Beat (no shared word).
  These are the only 2 of the 52 eval races where it is left out.
- The English card must be the card the run was given: its (number, name) list equals live.json's racecard.
  It supplies the names; counts, race, distance and place come from live.json's racecard (what the Korean said).

## state and order_abstain

- `order_abstain` is true on the start, a time filler and a finish without a winner call.
  Every other line states order.
- `state` is omitted on abstain steps, so the scorer keeps the last stated order (the same mechanics as B3 / B4).
- `[None] + groups` is used when no leader is stated, because the first named horse is not necessarily the leader.
- `[winner]` is used on a winner call.

## Measured claim recall

Samples:

- v11: the 11-01 live4 runs A and B (22 race runs), with English names from the release card (make_cards.py logic).
- v12: the 10/25 test runs (11 races).
  They are not in runners.csv, so their English names are synthetic.

Rendered with render_en.py sha256 `3e7edf1ac4bf…` (render-en-v1).
Each sentence was run through `extract.extract_race(..., version="v3.3")` on its own.
Its claims also add up exactly to a whole-race run (as metrics_v1 runs it) on every line.
Facts were checked with `src/scoring/confirmed_facts.Matcher` and the 11-01 sheets.

| Korean relation | English sentence | v11 sentences | v11 claims extracted / intended | v12 sentences | v12 claims extracted / intended |
|---|---|---|---|---|---|
| 선두 (leader, new + repeat) | Number N, NAME, (still) leads. | 346 | 346 / 346 | 169 | 169 / 169 |
| 그 뒤로 / 앞에서부터, consecutive groups | (In the front group,) Number X is (still) ahead of number Y. | - | - | 448 | 448 / 448 |
| A가 B보다 앞에 | Number A is ahead of number B. | 60 | 60 / 60 | - | - |
| 가장 먼저 들어옵니다 (winner call) | Number N, NAME, is first past the post! | 18 | 18 / 18 | 3 | 3 / 3 |
| 나란히 (abreast) | Number X and number Y are (still) side by side. | - | - | 155 | 0 / 0 |
| 선두권 membership | … (is / are) (still) in the front group. | 524 | 0 / 0 | 13 | 0 / 0 |

Over all sentences:

- Spurious claims: 0.
- Hedged claims: 0.
- Every horse a sentence names resolves to that number (v11 1,232 of 1,232; v12 1,442 of 1,442) and to no other horse.
- Totals: v11 1,014 sentences, 424 of 424 claims; v12 856 sentences, 620 of 620 claims.

Confirmed facts (11-01 only): 118 intended, 118 found, 116 correct.
The two wrong ones are both "a field of 7" on R02 (runs A and B).
The teammate's card listed 7 runners, the release has 8, and the line repeats what the Korean said.
