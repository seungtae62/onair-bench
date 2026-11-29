"""Pre-encode each race window to 2 fps at a model's input size, ticker and masked, with frame-level hashes (CPU only).

Per race: t0, t1 = race window (core.window); slot i at video time T_i = t0 + i / 2 for i < 2 * floor(t1 - t0). Each
slot takes the latest source frame at or before T_i (causal: a slot never shows a later moment); the selected source
frames are checked against ffmpeg showinfo pts. masked = the ticker band of commentary/video.py blacked out at native
1080p before scaling. One decode per race, split to every (profile, condition) output; scaling bicubic (bit-exact
flags), libx264 CRF --crf intra-only (X264_PARAMS: no B-frames, no lookahead, so each decoded frame depends only on its
own source frame), yuv420p, one encoder thread (re-runs hash the same with the same ffmpeg build).
Every output is decoded back to rgb24 and each frame's sha256 is recorded; the GPU runner re-decodes and compares.

Profiles (qwen-vl-utils smart_resize of a 1920x1080 source with each model's own pixel limits):
  livecc               728x392  LiveCC live_cc max_pixels 384*28*28, factor 28 (Qwen2-VL)
  proactvl-qwen3vl     864x480  Proact-VL VideoReader MAX_PIXELS 540*28*28, factor 32 (Qwen3-VL patch 16)
  proactvl-liveccbase  840x476  same limits, factor 28 (fallback checkpoint on LiveCC-7B-Base)

Output: gpu_baselines/clips/<profile>/<race>.<cond>.mp4 + .frames.json (preencode record read by core.FrameStore).
Usage:
  commentary/.venv/bin/python -I gpu_baselines/preencode.py [--races R ...|--all] [--profiles livecc,...]
      [--conditions ticker,masked] [--crf 12] [--out-dir DIR] [--force]
"""

import argparse
import math
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402
import video  # noqa: E402  (commentary/video.py, on sys.path via core)

PROFILES = {"livecc": (728, 392), "proactvl-qwen3vl": (864, 480), "proactvl-liveccbase": (840, 476)}
PROFILE_RULE = {"livecc": (28, 100 * 28 * 28, 384 * 28 * 28), "proactvl-qwen3vl": (32, 128 * 28 * 28, 540 * 28 * 28),
                "proactvl-liveccbase": (28, 128 * 28 * 28, 540 * 28 * 28)}  # (factor, min_pixels, max_pixels)
SCALE_FLAGS = "bicubic+accurate_rnd+full_chroma_int+bitexact"
DEFAULT_CRF = 12
# intra-only, no B-frames, no lookahead / macroblock tree: every decoded frame depends on its own source frame only
# (with B-frames or rc lookahead, frame i would be shaped by later frames: not causal at the bitstream level)
X264_PARAMS = "keyint=1:min-keyint=1:bframes=0:rc-lookahead=0:mbtree=0:scenecut=0"


def smart_resize(height, width, factor, min_pixels, max_pixels):
    """Port of qwen_vl_utils.vision_process.smart_resize (0.0.11 / 0.0.14 agree): (height, width) multiples of factor
    with the pixel count inside [min_pixels, max_pixels] and the aspect ratio kept."""
    h = max(factor, round(height / factor) * factor)
    w = max(factor, round(width / factor) * factor)
    if h * w > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * beta / factor) * factor
        w = math.ceil(width * beta / factor) * factor
    return h, w


def slots(t0, t1, src_fps, src_start):
    """[(i, t_slot_video, source frame index)] with the latest source frame at or before each slot time."""
    return [(i, round(t0 + i / core.FPS, 6), math.floor(round((t0 + i / core.FPS - src_start) * src_fps, 6)))
            for i in range(core.n_slots(t0, t1))]


def build_cmd(src, plan, outputs, src_fps, src_start, crf, ffmpeg):
    """One decode: input seek half a frame before the first selected frame, select the planned frames by decoded index,
    showinfo (source pts), split to every (profile, condition) output."""
    j0 = plan[0][2]
    a_seek = max(0.0, src_start + (j0 - 0.5) / src_fps)
    first = math.ceil(round((a_seek - src_start) * src_fps, 6))
    offsets = [j - first for _, _, j in plan]
    step = offsets[1] - offsets[0] if len(offsets) > 1 else 1
    if any(b - a != step for a, b in zip(offsets, offsets[1:])):  # integer src_fps / FPS keeps the grid regular
        raise RuntimeError(f"irregular source frame grid (src fps {src_fps}): {offsets[:6]}...")
    sel = f"select='gte(n\\,{offsets[0]})*lte(n\\,{offsets[-1]})*not(mod(n-{offsets[0]}\\,{step}))'"
    fc = [f"[0:v]{sel},showinfo,split={len(outputs)}" + "".join(f"[s{n}]" for n in range(len(outputs)))]
    cmd = [ffmpeg, "-hide_banner", "-nostats", "-nostdin", "-y", "-copyts", "-ss", f"{a_seek:.6f}", "-i", str(src),
           "-an", "-sn", "-dn"]
    for n, (profile, cond, out) in enumerate(outputs):
        w, h = PROFILES[profile]
        chain = ([video.mask_filter()] if cond == "masked" else []) + \
            [f"scale={w}:{h}:flags={SCALE_FLAGS}", "setsar=1", f"setpts=N/({core.FPS}*TB)"]
        fc.append(f"[s{n}]" + ",".join(chain) + f"[o{n}]")
    cmd += ["-filter_complex", ";".join(fc)]
    for n, (_, _, out) in enumerate(outputs):
        cmd += ["-map", f"[o{n}]", "-frames:v", str(len(plan)), "-fps_mode", "passthrough", "-c:v", "libx264",
                "-preset", "medium", "-crf", str(crf), "-g", "1", "-bf", "0", "-x264-params", X264_PARAMS,
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", *video.BITEXACT, str(out)]
    return cmd, first, offsets


def check_selected(stderr, plan, src_fps, src_start):
    """showinfo rows -> the selected source frames; each must be the planned one and not after its slot time."""
    info = video.parse_showinfo(stderr, src_fps, src_start)
    got = [r["src_frame"] for r in info]
    want = [j for _, _, j in plan]
    if got != want:
        raise RuntimeError(f"selected source frames {got[:5]}... != planned {want[:5]}... ({len(got)} vs {len(want)})")
    late = [(i, r["src_time"], t) for (i, t, _), r in zip(plan, info) if r["src_time"] > t + 1e-6]
    if late:
        raise RuntimeError(f"frames after their slot time (non-causal): {late[:3]}")
    early = [(i, r["src_time"], t) for (i, t, _), r in zip(plan, info) if t - r["src_time"] >= 1 / src_fps - 1e-6]
    if early:
        raise RuntimeError(f"a later source frame existed before the slot time: {early[:3]}")
    return info


def frame_types(mp4, ffmpeg=None):
    """Picture types of every decoded frame (showinfo), e.g. {"I": 132}."""
    p = subprocess.run([ffmpeg or core.ffmpeg_exe(), "-hide_banner", "-nostats", "-nostdin", "-i", str(mp4), "-vf",
                        "showinfo", "-f", "null", "-"], check=False, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg showinfo failed: {p.stderr[-500:]}")
    out = {}
    for t in re.findall(r"\btype:([IPB?])\b", p.stderr):
        out[t] = out.get(t, 0) + 1
    return out


def source_path(src):
    """The source video as recorded in a clip record: repo-relative, else $ONAIR_VIDEO_DIR/<file> (no local path)."""
    src = Path(src)
    return str(src.relative_to(core.ROOT)) if src.is_relative_to(core.ROOT) else f"$ONAIR_VIDEO_DIR/{src.name}"


def encode_race(race_key, profiles, conditions, out_dir, crf=DEFAULT_CRF, force=False, ffmpeg=None):
    ffmpeg = ffmpeg or core.ffmpeg_exe()
    race = core.load_race(race_key)
    src = Path(race["video_path"])
    probe = video.probe_source(src)
    src_fps, src_start = probe["fps"], probe["start"]
    if list(probe["size"]) != [1920, 1080]:
        raise RuntimeError(f"{src}: size {probe['size']}, the ticker band and profiles assume 1920x1080")
    t0, t1 = core.window(race)
    plan = slots(t0, t1, src_fps, src_start)
    outputs = []
    for profile in profiles:
        (out_dir / profile).mkdir(parents=True, exist_ok=True)
        for cond in conditions:
            rec = out_dir / profile / f"{race_key}.{cond}.frames.json"
            if rec.exists() and not force:
                continue
            outputs.append((profile, cond, out_dir / profile / f"{race_key}.{cond}.mp4"))
    if not outputs:
        return []
    cmd, first, offsets = build_cmd(src, plan, outputs, src_fps, src_start, crf, ffmpeg)
    t = time.perf_counter()
    p = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {p.stderr[-1500:]}")
    enc_s = round(time.perf_counter() - t, 3)
    info = check_selected(p.stderr, plan, src_fps, src_start)
    src_sha = core.sha256_file(src)
    done = []
    for profile, cond, out in outputs:
        w, h = PROFILES[profile]
        frames, dcmd = core.decode_rgb(out, w, h, ffmpeg)
        types = frame_types(out, ffmpeg)
        bad = (f"{len(frames)} frames decoded, {len(plan)} planned" if len(frames) != len(plan) else
               f"frame types {types}, expected intra-only" if types != {"I": len(plan)} else None)
        if bad:  # no frames.json for a bad clip, and the clip itself is removed
            out.unlink(missing_ok=True)
            raise RuntimeError(f"{out}: {bad}")
        rec = {"race_key": race_key, "profile": profile, "condition": cond, "width": w, "height": h, "fps": core.FPS,
               "t0": round(t0, 3), "t1": round(t1, 3), "n_frames": len(plan), "mp4": out.name,
               "mp4_sha256": core.sha256_file(out), "mp4_bytes": out.stat().st_size, "crf": crf,
               "mask_band": list(video.TICKER_BAND) if cond == "masked" else None, "scale_flags": SCALE_FLAGS,
               "x264_params": X264_PARAMS, "gop": "intra-only (-g 1 -bf 0)", "frame_types": types,
               "source": {"video_id": race["video_id"], "path": source_path(src), "sha256": src_sha,
                          "fps": src_fps, "start": src_start, "size": probe["size"]},
               "selection": {"rule": "latest source frame at or before t0 + i / fps", "first_decoded_frame": first,
                             "offsets": offsets},
               "frames": [{"i": i, "t_clip": round(i / core.FPS, 3), "t_slot_video": ts, "src_frame": j,
                           "src_time": r["src_time"], "rgb_sha256": core.sha256_bytes(fr)}
                          for (i, ts, j), r, fr in zip(plan, info, frames)],
               "ffmpeg": video.ffmpeg_version(), "encode_cmd": [str(x) for x in cmd], "decode_cmd": dcmd,
               "encode_s": enc_s, "code_sha256": {f: core.sha256_file(core.ROOT / f) for f in
                                                  ("gpu_baselines/preencode.py", "gpu_baselines/core.py",
                                                   "commentary/video.py")},
               "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        core.write_json(out.with_name(f"{race_key}.{cond}.frames.json"), rec)
        done.append(out)
    return done


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--races", nargs="*")
    ap.add_argument("--all", action="store_true", help="every eval race (core.eval_races, 52)")
    ap.add_argument("--profiles", default="livecc,proactvl-qwen3vl")
    ap.add_argument("--conditions", default="ticker,masked")
    ap.add_argument("--crf", type=int, default=DEFAULT_CRF)
    ap.add_argument("--out-dir", default=str(core.CLIPS))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    races = core.eval_races() if a.all else (a.races or [])
    if not races:
        ap.error("give --races or --all")
    profiles = [p for p in a.profiles.split(",") if p]
    conds = [c for c in a.conditions.split(",") if c]
    bad = [p for p in profiles if p not in PROFILES] + [c for c in conds if c not in core.CONDITIONS]
    if bad:
        ap.error(f"unknown profiles / conditions: {bad}")
    out_dir = Path(a.out_dir)
    for rk in races:
        t = time.perf_counter()
        done = encode_race(rk, profiles, conds, out_dir, a.crf, a.force)
        print(f"{rk}: {len(done)} clips in {time.perf_counter() - t:.1f} s "
              f"({', '.join(f'{p.parent.name}/{p.name} {p.stat().st_size / 1e6:.1f} MB' for p in done) or 'cached'})",
              flush=True)


if __name__ == "__main__":
    main()
