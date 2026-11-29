"""Claim-level diff of two claims files: added / removed / changed (same race, subject and time, new content).

  uv run python -I src/claims/diff_claims.py OLD.jsonl NEW.jsonl [--ignore-time] [--list N]
"""
import argparse
import collections
import json
from pathlib import Path


def load(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def content(c):
    return (c["predicate"], c["k"], tuple(c["object"] or ()), c["hedge"], c["correction"], c["resolver"])


def diff(old, new, ignore_time=False):
    """Returns counts and examples. Claims are paired on (race, subject, t_video) (or text when ignoring time)."""
    def anchor(c):
        return (c["race_key"], tuple(c["subject"]), c["text"] if ignore_time else round(c["t_video"], 2))

    def full(c):
        return anchor(c) + content(c)

    co, cn = collections.Counter(map(full, old)), collections.Counter(map(full, new))
    gone, came = co - cn, cn - co
    by_a_gone, by_a_came = collections.defaultdict(list), collections.defaultdict(list)
    for k, n in gone.items():
        by_a_gone[k[:3]] += [k] * n
    for k, n in came.items():
        by_a_came[k[:3]] += [k] * n
    changed, removed, added = [], [], []
    for a in set(by_a_gone) | set(by_a_came):
        g, c = by_a_gone.get(a, []), by_a_came.get(a, [])
        m = min(len(g), len(c))
        changed += list(zip(g[:m], c[:m]))
        removed += g[m:]
        added += c[m:]
    return {"added": added, "removed": removed, "changed": changed}


def summary(d):
    def preds(xs):
        return dict(collections.Counter(x[3] for x in xs).most_common())
    return {"added": len(d["added"]), "removed": len(d["removed"]), "changed": len(d["changed"]),
            "added_by_pred": preds(d["added"]), "removed_by_pred": preds(d["removed"]),
            "changed_by_pred": dict(collections.Counter(f"{a[3]}->{b[3]}" for a, b in d["changed"]).most_common())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--ignore-time", action="store_true")
    ap.add_argument("--list", type=int, default=0, help="print up to N examples per kind")
    a = ap.parse_args()
    old, new = load(a.old), load(a.new)
    d = diff(old, new, a.ignore_time)
    print(json.dumps(summary(d)))
    if a.list:
        texts = {(c["race_key"], tuple(c["subject"]), round(c["t_video"], 2)): c["text"] for c in old + new}
        for kind in ["added", "removed"]:
            for x in sorted(d[kind])[:a.list]:
                print(kind, x, "|", texts.get(x[:3], x[2]) if not a.ignore_time else "")
        for o, n in sorted(d["changed"])[:a.list]:
            print("changed", o, "->", n[3:])


if __name__ == "__main__":
    main()
