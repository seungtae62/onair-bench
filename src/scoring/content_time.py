"""Content-time claims: replace each claim's t_video (chunk end + API latency, "live") with its source
line's t_chunk_end, joined on (race_key, source, t_video). A switch_t_video (extractor phase switch, the t_video of
the line that ended the running phase) is mapped through the same index; the live values stay in t_video_live /
switch_t_video_live.

Usage:
    uv run python -I src/scoring/content_time.py CLAIMS.jsonl LINES.jsonl [LINES2.jsonl ...] OUT.jsonl

Fails if two lines of one race/source share a t_video or if a claim (or its switch_t_video) has no matching line.
"""

import json
import sys


def _key(d, field="t_video"):
    return d["race_key"], d["source"], round(float(d[field]), 3)


def content_time(claims, lines):
    idx = {}
    for ln in lines:
        k = _key(ln)
        if k in idx:
            raise ValueError(f"duplicate line t_video {k}: the join would be ambiguous")
        idx[k] = ln
    out = []
    for c in claims:
        ln = idx.get(_key(c))
        if ln is None:
            raise ValueError(f"claim {c.get('claim_id')} {_key(c)} has no source line")
        row = {**c, "t_video": ln["t_chunk_end"], "t_end": ln["t_chunk_end"], "t_video_live": c["t_video"]}
        if c.get("switch_t_video") is not None:
            sw = idx.get(_key(c, "switch_t_video"))
            if sw is None:
                raise ValueError(f"claim {c.get('claim_id')} switch_t_video {_key(c, 'switch_t_video')} has no source line")
            row.update(switch_t_video=sw["t_chunk_end"], switch_t_video_live=c["switch_t_video"])
        out.append(row)
    return out


def _read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def main(argv):
    claims, lines, out = _read(argv[0]), [ln for p in argv[1:-1] for ln in _read(p)], argv[-1]
    rows = content_time(claims, lines)
    with open(out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"{len(rows)} claims -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
