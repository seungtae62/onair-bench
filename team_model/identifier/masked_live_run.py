"""Run the team identifier's live_run.py with the benchmark ticker band zeroed in every decoded frame.

usage (on the GPU instance; run_races.py builds this command):
  python -I -B -X utf8 team_model/identifier/masked_live_run.py --runtime RT --condition masked|ticker -- \
      --video V.mp4 --racecard C.json --out-dir D --no-video [--no-wait]

- Band: commentary/video.py TICKER_BAND, read with ast (single source; the GPU env needs no repository package).
- live_run.py decodes with cv2.VideoCapture.read() only (its warm-up frame and its main loop). The patched capture
  zeroes the band in read() and retrieve(); grab() returns no pixels; get/set/release pass through.
- TORCH_HOME = RT/model_cache and RT/identifier on sys.path, then RT/identifier/live_run.py runs via runpy as
  __main__. No RT file is modified (run with -B so no bytecode is written into RT).
- Writes D/mask.json: condition, band, frames decoded and masked (evidence that the patch was active).
"""

import argparse
import ast
import json
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VIDEO_PY = ROOT / "commentary" / "video.py"
FRAME_HW = (1080, 1920)  # the band is defined on 1920x1080 broadcasts
CONDITIONS = ("masked", "ticker")


def ticker_band(path=VIDEO_PY) -> tuple[int, int, int, int]:
    """TICKER_BAND [x0, y0, x1, y1) from commentary/video.py, without importing it."""
    for node in ast.parse(Path(path).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "TICKER_BAND" for t in node.targets):
            band = tuple(ast.literal_eval(node.value))
            x0, y0, x1, y1 = band
            if not (all(isinstance(v, int) for v in band) and 0 <= x0 < x1 <= FRAME_HW[1] and 0 <= y0 < y1 <= FRAME_HW[0]):
                raise ValueError(f"{path}: bad TICKER_BAND {band}")
            return band
    raise ValueError(f"{path}: no TICKER_BAND")


def masked_capture(base, band, stats, apply=True):
    """A VideoCapture class around `base` whose decoded frames have `band` set to 0 (counted in `stats`)."""
    x0, y0, x1, y1 = band

    def mask(ok, frame):
        if not ok or frame is None:
            return ok, frame
        stats["frames_decoded"] += 1
        if not apply:
            return ok, frame
        if tuple(frame.shape[:2]) != FRAME_HW:
            raise ValueError(f"frame {frame.shape[:2]} is not {FRAME_HW}: the ticker band would be misplaced")
        if not frame.flags.writeable:
            frame = frame.copy()
        frame[y0:y1, x0:x1] = 0
        stats["frames_masked"] += 1
        return ok, frame

    class MaskedVideoCapture:
        def __init__(self, *args, **kwargs):
            self._cap = base(*args, **kwargs)

        def read(self, *args, **kwargs):
            return mask(*self._cap.read(*args, **kwargs))

        def retrieve(self, *args, **kwargs):
            return mask(*self._cap.retrieve(*args, **kwargs))

        def __getattr__(self, name):  # grab, get, set, isOpened, release, ...
            return getattr(self._cap, name)

    return MaskedVideoCapture


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if "--" not in argv:
        raise SystemExit("usage: masked_live_run.py --runtime RT --condition masked|ticker -- <live_run.py args>")
    cut = argv.index("--")
    ap = argparse.ArgumentParser(prog="masked_live_run.py")
    ap.add_argument("--runtime", required=True, help="the teammate's runtime/ directory (never modified)")
    ap.add_argument("--condition", required=True, choices=CONDITIONS)
    a = ap.parse_args(argv[:cut])
    live_args = argv[cut + 1:]
    rt = Path(a.runtime).resolve()
    live = rt / "identifier" / "live_run.py"
    if not live.is_file():
        raise SystemExit(f"no {live}")
    band = ticker_band()
    import cv2  # the GPU env's OpenCV, imported before RT is put on sys.path

    stats = {"frames_decoded": 0, "frames_masked": 0}
    cv2.VideoCapture = masked_capture(cv2.VideoCapture, band, stats, apply=a.condition == "masked")
    os.environ["TORCH_HOME"] = str(rt / "model_cache")
    sys.path.insert(0, str(rt / "identifier"))
    out_dir = next((Path(v.split("=", 1)[1]) for v in live_args if v.startswith("--out-dir=")), None)
    if "--out-dir" in live_args[:-1]:
        out_dir = Path(live_args[live_args.index("--out-dir") + 1])
    sys.argv = [str(live), *live_args]
    try:
        runpy.run_path(str(live), run_name="__main__")
    finally:
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "mask.json").write_text(json.dumps({
                "condition": a.condition, "band_xyxy": list(band), "band_source": "commentary/video.py TICKER_BAND",
                "fill": 0 if a.condition == "masked" else None, "patched": ["VideoCapture.read", "VideoCapture.retrieve"],
                **stats}, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
