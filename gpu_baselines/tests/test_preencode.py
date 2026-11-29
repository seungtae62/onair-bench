"""preencode.py: profile sizes = qwen-vl-utils smart_resize, causal slot -> source frame mapping, and the real ffmpeg
command on a synthetic 60 fps video whose frame index is written into its pixels (lossless), so the frames that come
out can be traced back to source frames."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import core  # noqa: E402
import preencode as pe  # noqa: E402


def test_profiles_are_smart_resize_of_1080p():
    for name, (w, h) in pe.PROFILES.items():
        factor, lo, hi = pe.PROFILE_RULE[name]
        assert pe.smart_resize(1080, 1920, factor, lo, hi) == (h, w), name
    assert pe.PROFILES["livecc"] == (728, 392) and pe.PROFILES["proactvl-qwen3vl"] == (864, 480)


def test_slots_take_the_latest_frame_at_or_before_the_slot():
    plan = pe.slots(0.4583, 3.6, 60.0, 0.0)
    assert len(plan) == 6  # 2 * floor(3.6 - 0.4583)
    for i, t, j in plan:
        assert j / 60 <= t + 1e-9 < (j + 1) / 60
    assert [j for _, _, j in plan] == [27, 57, 87, 117, 147, 177]
    on_grid = pe.slots(20.45, 22.45, 60.0, 0.0)
    assert [j for _, _, j in on_grid] == [1227, 1257, 1287, 1317]  # exact frame times map to themselves


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    d = tmp_path_factory.mktemp("syn")
    src = d / "src.mp4"
    # 210 frames at 60 fps; luma = 16 + frame number (flat gray, inside the limited range so every frame maps to a
    # distinct RGB value), lossless, upscaled to 1920x1080 for the 1080p mask band
    subprocess.run([core.ffmpeg_exe(), "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=64x36:r=60:d=3.5",
                    "-vf", "geq=lum='16+N':cb=128:cr=128,scale=1920:1080:flags=neighbor", "-c:v", "libx264", "-qp", "0",
                    "-pix_fmt", "yuv420p", str(src)], check=True)
    return d, src


def luma_of(rgb_frame, w, h, y0=0, y1=None):
    a = np.frombuffer(rgb_frame, dtype=np.uint8).reshape(h, w, 3)[y0:y1]
    return float(a[..., 1].mean())


def test_ffmpeg_command_selects_the_planned_causal_frames(synthetic):
    d, src = synthetic
    src_frames, _ = core.decode_rgb(src, 1920, 1080)
    src_luma = [luma_of(f, 1920, 1080, 0, 500) for f in src_frames]
    assert len(set(src_luma)) == len(src_luma) == 210  # every source frame is distinguishable
    plan = pe.slots(0.4583, 3.4, 60.0, 0.0)
    outs = [("livecc", "ticker", d / "t.mp4"), ("livecc", "masked", d / "m.mp4")]
    cmd, first, offsets = pe.build_cmd(src, plan, outs, 60.0, 0.0, 0, core.ffmpeg_exe())
    p = subprocess.run(cmd, check=False, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-800:]
    info = pe.check_selected(p.stderr, plan, 60.0, 0.0)
    assert [r["src_frame"] for r in info] == [27, 57, 87, 117]
    w, h = pe.PROFILES["livecc"]
    for profile, cond, out in outs:
        assert pe.frame_types(out) == {"I": len(plan)}  # intra-only: no frame is shaped by a later one
        frames, _ = core.decode_rgb(out, w, h)
        assert len(frames) == len(plan)
        for (i, t, j), fr in zip(plan, frames):
            got = luma_of(fr, w, h, 0, 180)  # top part: never masked
            nearest = min(range(210), key=lambda n: abs(src_luma[n] - got))
            assert nearest == j and j / 60 <= t + 1e-9, (cond, i, nearest, j)
        band = np.frombuffer(frames[0], dtype=np.uint8).reshape(h, w, 3)[round(970 * h / 1080):round(1045 * h / 1080),
                                                                           round(560 * w / 1920):round(1720 * w / 1920)]
        if cond == "masked":
            assert band.max() <= 20  # black ticker band (limited-range black after scaling)
        else:
            assert band.mean() > 20


def test_frame_types_sees_b_frames():
    """The check that guards intra-only clips does detect B-frames (default x264 settings)."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "b.mp4"
        subprocess.run([core.ffmpeg_exe(), "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=128x72:r=10:d=3",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)], check=True)
        types = pe.frame_types(out)
        assert types.get("B", 0) > 0 and sum(types.values()) == 30


def test_encode_race_refuses_a_clip_with_non_i_frames(tmp_path, monkeypatch):
    """A clip that is not intra-only (here: x264 params forced back to GOP 30 with B-frames) is refused: no frames.json
    and no clip left behind."""
    race = core.load_race("1-20261101-01")
    if not Path(race["video_path"]).exists():
        pytest.skip("source video missing")
    monkeypatch.setattr(pe, "X264_PARAMS", "keyint=30:min-keyint=30:bframes=3")
    with pytest.raises(RuntimeError, match="expected intra-only"):
        pe.encode_race("1-20261101-01", ["livecc"], ["ticker"], tmp_path)
    assert not any((tmp_path / "livecc").iterdir())


def test_check_selected_rejects_a_late_frame():
    plan = [(0, 1.0, 60)]
    stderr = "config in time_base: 1/60\n n:   0 pts:     61 "
    with pytest.raises(RuntimeError, match="selected source frames"):
        pe.check_selected(stderr, plan, 60.0, 0.0)


def test_local_test_clip_record_if_present():
    rec = core.CLIPS / "livecc" / "1-20261101-01.masked.frames.json"
    if not rec.exists():
        pytest.skip("run preencode.py --races 1-20261101-01 first")
    r = json.loads(rec.read_text())
    assert r["n_frames"] == 132 and r["t0"] == 20.45 and r["width"] == 728 and r["height"] == 392
    assert all(f["src_time"] <= f["t_slot_video"] + 1e-6 for f in r["frames"])
    assert r["mask_band"] == [540, 962, 1740, 1052]
    assert r["x264_params"] == pe.X264_PARAMS and "bframes=0" in r["x264_params"] and "rc-lookahead=0" in r["x264_params"]
    assert r["frame_types"] == {"I": 132} and pe.frame_types(rec.with_name(r["mp4"])) == {"I": 132}
    st = core.FrameStore.load(rec)
    assert st.check["rgb_sha256_match"] == "132/132"
