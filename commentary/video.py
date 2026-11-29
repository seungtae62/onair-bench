"""Chunk schedule and per-chunk clips: no audio (the source audio is the human commentary), optional ticker mask."""

import math
import re
import subprocess
from pathlib import Path

import imageio_ffmpeg

# bottom running-order ticker on 1920x1080 broadcasts, [x0, y0, x1, y1) (same band as vision/rankeval.py)
TICKER_BAND = (540, 962, 1740, 1052)
CONDITIONS = ("ticker", "masked")


def schedule(t_start, t_stop, chunk_s, min_last_s=None):
    """Consecutive [a, b) chunks covering [t_start, t_stop]; a last piece shorter than min_last_s joins the previous one."""
    if chunk_s <= 0 or t_stop <= t_start:
        raise ValueError("need chunk_s > 0 and t_stop > t_start")
    min_last_s = chunk_s / 2 if min_last_s is None else min_last_s
    out, a = [], t_start
    while a < t_stop - 1e-9:
        b = min(a + chunk_s, t_stop)
        out.append([round(a, 3), round(b, 3)])
        a = b
    if len(out) > 1 and out[-1][1] - out[-1][0] < min_last_s - 1e-9:
        tail = out.pop()
        out[-1][1] = tail[1]
    return [tuple(c) for c in out]


def race_window(race, pre_s, post_s):
    """From pre_s before the official start to post_s after the official winner time (no replay)."""
    return max(0.0, race["start_offset_s"] - pre_s), race["finish_video_s"] + post_s


def mask_filter(band=TICKER_BAND):
    x0, y0, x1, y1 = band
    return f"drawbox=x={x0}:y={y0}:w={x1 - x0}:h={y1 - y0}:color=black:t=fill"


# re-cuts hash the same: bit-exact muxing/encoding, one encoder thread, bit-exact scaler (same ffmpeg build)
BITEXACT = ["-fflags", "+bitexact", "-flags:v", "+bitexact", "-map_metadata", "-1", "-threads", "1"]
SWS = ["-sws_flags", "bitexact+accurate_rnd"]


def cut_cmd(src, out, a, b, condition, out_fps=24, crf=23, ffmpeg=None):
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    ffmpeg = ffmpeg or imageio_ffmpeg.get_ffmpeg_exe()
    vf = ([mask_filter()] if condition == "masked" else []) + [f"fps={out_fps}"]
    return [ffmpeg, "-hide_banner", "-nostats", "-nostdin", "-y", *SWS, "-ss", f"{a:.3f}", "-i", str(src),
            "-t", f"{b - a:.3f}",
            "-an", "-sn", "-dn", "-vf", ",".join(vf), "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", *BITEXACT, str(out)]


def cut_chunk(src, out, a, b, condition, out_fps=24, crf=23):
    """Re-encode [a, b) of src (input seek is frame-accurate when transcoding). Returns the ffmpeg command."""
    cmd = cut_cmd(src, out, a, b, condition, out_fps, crf)
    p = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {p.stderr[-1500:]}")
    return cmd


def probe_source(path):
    """fps, frame size, duration and stream start of a source video (start is needed for frame indices)."""
    gen = imageio_ffmpeg.read_frames(str(path))
    meta = next(gen)
    gen.close()
    p = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", str(path)],
                       check=False, capture_output=True, text=True)
    m = re.search(r"start: (-?[0-9.]+)", p.stderr)
    return {"fps": float(meta["fps"]), "size": list(meta["size"]), "duration": meta["duration"],
            "codec": meta["codec"], "start": float(m.group(1)) if m else 0.0}


def frame_offsets(a, b, fps, src_fps):
    """Source-frame offsets from the first frame at/after a: one still every 1/fps s, round(dur * fps) stills."""
    n = max(1, round((b - a) * fps))
    return [round(i * src_fps / fps) for i in range(n)]


def frames_cmd(src, out_dir, a, offsets, condition, quality=3, ffmpeg=None):
    """Input seek to a (timestamps kept), select the given decoded-frame offsets, mask, print pts, write JPEGs."""
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    ffmpeg = ffmpeg or imageio_ffmpeg.get_ffmpeg_exe()
    sel = "select='" + "+".join(f"eq(n\\,{o})" for o in offsets) + "'"
    vf = [sel] + ([mask_filter()] if condition == "masked" else []) + ["showinfo"]
    return [ffmpeg, "-hide_banner", "-nostats", "-nostdin", "-y", *SWS, "-copyts", "-ss", f"{a:.3f}", "-i", str(src),
            "-an",
            "-vf", ",".join(vf), "-frames:v", str(len(offsets)), "-fps_mode", "passthrough", *BITEXACT,
            "-q:v", str(quality), str(Path(out_dir) / "f_%03d.jpg")]


def parse_showinfo(stderr, src_fps, src_start=0.0):
    """Per written frame: pts, time base, source time and source frame index (from showinfo, not from the plan)."""
    tb = re.search(r"config in time_base: (\d+)/(\d+)", stderr)
    if not tb:
        raise RuntimeError("showinfo printed no input time_base; cannot map frames to source indices")
    num, den = int(tb.group(1)), int(tb.group(2))
    rows = {}
    # no line anchor: other log output can land mid-line; the first record per output frame n wins
    for m in re.finditer(r"\bn:\s*(\d+)\s+pts:\s*(-?\d+)", stderr):
        n, pts = int(m.group(1)), int(m.group(2))
        if n not in rows:
            t = pts * num / den
            rows[n] = {"n": n, "pts": pts, "time_base": f"{num}/{den}", "src_time": round(t, 6),
                       "src_frame": round((t - src_start) * src_fps)}
    return [rows[n] for n in sorted(rows)]


def cut_frames(src, out_dir, a, b, condition, fps, quality=3, src_fps=60.0, src_start=0.0):
    """[a, b) of src as JPEG stills, one every 1/fps s (exact source frames; one encode, bit-exact).
    Returns [{path, src_frame, src_time, pts, time_base, n}] in time order, plus the ffmpeg command."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in out_dir.glob("f_*.jpg"):
        p.unlink()
    offsets = frame_offsets(a, b, fps, src_fps)
    cmd = frames_cmd(src, out_dir, a, offsets, condition, quality)
    p = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {p.stderr[-1500:]}")
    paths = sorted(out_dir.glob("f_*.jpg"))
    info = parse_showinfo(p.stderr, src_fps, src_start)
    if not paths or len(paths) != len(info) or len(paths) != len(offsets):
        raise RuntimeError(f"[{a}, {b}): {len(paths)} files, {len(info)} showinfo rows, {len(offsets)} planned")
    first = math.ceil(round((a - src_start) * src_fps, 6))  # first source frame at/after a
    got = [r["src_frame"] - first for r in info]
    if got != offsets:
        raise RuntimeError(f"[{a}, {b}): stills at source offsets {got} from frame {first}, planned {offsets}")
    return [{"path": pth, **row} for pth, row in zip(paths, info, strict=True)], cmd


TILE_GRIDS = {"2x2": (2, 2)}
TILE_NAMES = {"2x2": ("top-left", "top-right", "bottom-left", "bottom-right")}


def tile_boxes(size, grid="2x2"):
    """[x, y, w, h] per tile, row-major, at native resolution (no scaling)."""
    cols, rows = TILE_GRIDS[grid]
    w, h = size[0] // cols, size[1] // rows
    return [[c * w, r * h, w, h] for r in range(rows) for c in range(cols)]


def tiles_cmd(src, out_dir, a, offset, condition, boxes, quality=3, ffmpeg=None):
    """Input seek to a, select one decoded-frame offset, mask (before cropping), print pts, crop each box to a JPEG."""
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    ffmpeg = ffmpeg or imageio_ffmpeg.get_ffmpeg_exe()
    pre = [f"select='eq(n\\,{offset})'"] + ([mask_filter()] if condition == "masked" else []) + \
        ["showinfo", f"split={len(boxes)}"]
    fc = "[0:v]" + ",".join(pre) + "".join(f"[s{i}]" for i in range(len(boxes))) + \
        "".join(f";[s{i}]crop={w}:{h}:{x}:{y}[q{i}]" for i, (x, y, w, h) in enumerate(boxes))
    cmd = [ffmpeg, "-hide_banner", "-nostats", "-nostdin", "-y", *SWS, "-copyts", "-ss", f"{a:.3f}", "-i", str(src),
           "-an", "-filter_complex", fc]
    for i in range(len(boxes)):
        cmd += ["-map", f"[q{i}]", "-frames:v", "1", "-fps_mode", "passthrough", *BITEXACT, "-q:v", str(quality),
                str(Path(out_dir) / f"t_{i + 1:03d}.jpg")]
    return cmd


def cut_tiles(src, out_dir, a, b, condition, fps, grid="2x2", quality=3, src_fps=60.0, src_start=0.0,
              size=(1920, 1080)):
    """The last still of [a, b) (the source frame cut_frames ends on) cropped into grid tiles, row-major (2x2:
    top-left, top-right, bottom-left, bottom-right), native resolution, ticker mask applied before cropping; one
    decode, bit-exact. Returns [{path, tile, box, src_frame, src_time, pts, time_base, n}] plus the ffmpeg command."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in out_dir.glob("t_*.jpg"):
        p.unlink()
    last = frame_offsets(a, b, fps, src_fps)[-1]
    boxes = tile_boxes(size, grid)
    cmd = tiles_cmd(src, out_dir, a, last, condition, boxes, quality)
    p = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {p.stderr[-1500:]}")
    paths = sorted(out_dir.glob("t_*.jpg"))
    info = parse_showinfo(p.stderr, src_fps, src_start)
    if len(paths) != len(boxes) or len(info) != 1:
        raise RuntimeError(f"[{a}, {b}) tiles: {len(paths)} files, {len(info)} showinfo rows, {len(boxes)} planned")
    first = math.ceil(round((a - src_start) * src_fps, 6))
    if info[0]["src_frame"] - first != last:
        raise RuntimeError(f"[{a}, {b}) tiles from source offset {info[0]['src_frame'] - first}, planned {last}")
    return [{"path": pth, "tile": name, "box": box, **info[0]}
            for pth, name, box in zip(paths, TILE_NAMES[grid], boxes, strict=True)], cmd


def stream_kinds(path):
    """Stream types ffmpeg reports for a file, e.g. ['Video'] (used to prove the audio is gone)."""
    p = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", str(path)],
                       check=False, capture_output=True, text=True)
    return re.findall(r"Stream #\d+:\d+.*?: (Video|Audio|Subtitle|Data)", p.stderr)


def ffmpeg_version():
    p = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-version"], check=False, capture_output=True, text=True)
    return p.stdout.splitlines()[0] if p.stdout else "unknown"
