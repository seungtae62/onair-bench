"""Dummy stand-in for a team model that runs its own live loop outside the harness: writes adapter-format JSONL
(team_model/README.md, "Adapter line format") for the given races. No model, no video, no network.

It sees only what a system may see: the pre-race card (dataset.Race.card(), the harness card fields) and the video
clock (start_offset_s). Every 2.5 s of video from the off it either guesses an order from the card (lowest saddle
numbers first; order_abstain false) or says a card fact (order_abstain true); its "processing" takes 0.8 s, so
t_emit = t_content + 0.8. A silent step every fifth step shows the silent-row form.

Usage: uv run python -I -B team_model/examples/dummy_live_loop.py OUT.jsonl --races 1-20261107-04 [...]
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import dataset  # noqa: E402

STEP_S, LATENCY_S, N_STEPS = 2.5, 0.8, 30


def race_rows(race):
    card = race.card(odds=False)
    facts = [f"{len(card.runners)} runners go to post over {card.distance_m} metres."] + \
        [f"Number {r.chulNo}, {r.hrNameEn.title()}, carries {r.wgBudam:g} kilograms." for r in card.runners
         if r.wgBudam is not None]
    rows, t0 = [], race.start_offset_s
    for k in range(N_STEPS):
        b = round(t0 + k * STEP_S, 3)
        row = {"race_key": race.race_key, "step": k, "t_content": b, "t_emit": round(b + LATENCY_S, 3)}
        if k % 5 == 4:
            rows.append({**row, "text": "", "order_abstain": True})
        elif k % 2 == 0:
            front = [r.chulNo for r in card.runners[:2]]
            rows.append({**row, "text": f"Number {front[0]} leads from number {front[1]}.", "kind": "claim",
                         "order_abstain": False, "confidence": 0.6})
        else:
            rows.append({**row, "text": facts[(k // 2) % len(facts)], "kind": "fallback", "order_abstain": True,
                         "meta": {"route": "card_fact"}})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--races", nargs="+", required=True)
    a = ap.parse_args(argv)
    by_key = {r.race_key: r for r in dataset.load_races("eval")}
    unknown = [k for k in a.races if k not in by_key]
    if unknown:
        raise SystemExit(f"not eval races: {unknown}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for k in a.races:
            for row in race_rows(by_key[k]):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
