"""B2: LiveCC-7B-Instruct (Chen et al., CVPR 2025, arXiv 2504.16030) under the causal queue replay of core.py.

Upstream code is used unchanged: showlab/livecc @ fdaa91e (Apache-2.0), demo/infer.py LiveCCDemoInfer.live_cc, the
streaming generator of the LiveCC demo (KV cache kept across turns, 2 fps, first turn 6 frames = Time=0.0-3.0s, then
one turn per second with 2 frames, " ..." = silence). The wrapper only changes where frames come from:
  - the clip is a pre-encoded 2 fps race window at the model's input size (728x392 = smart_resize of 1080p with
    max_pixels 384*28*28, the demo default), served through GuardedReader, a decord-compatible reader whose frame
    times are the 2 fps slot times and which refuses any frame outside the current turn or after `now`;
  - state['video_timestamp'] is set to the end of the turn being dispatched (the turn is dispatched only after its end
    has passed on the replay clock), so live_cc reads exactly that turn's frames (the first call is clamped to 3.0 s
    upstream, which is exactly the first turn's end).
Settings (recipe, notes/baselines_lit.md B): max_new_tokens 16 (hard-coded in live_cc), repetition_penalty 1.15 (the
authors' evaluation value, live_cc_once_for_evaluation; the demo default is 1.05; user decision 2026-11-25),
greedy (do_sample False; the checkpoint's generation_config has top_k 1, so the demo's sampling is greedy too),
streaming EOS threshold processor as demo/cli.py (base 0.0, step 0 = no-op).
[Con] slot (evaluation/livesports3kcc/distributed_generate_livecc.py:73-82 template): "This is a video titled ..."
with a race title, and the race card (the same text the API pipeline gets, commentary/racecard.race_card with odds) in
the "previous commentary" slot, then "Please continue to comment the video." Logged per race in prompts/.

Usage (GPU instance, env/livecc venv):
  python -I gpu_baselines/livecc/run_livecc.py OUT_DIR --model-dir DIR --repo-dir DIR [--races ...] [--clock wall|sim]
  python -I gpu_baselines/livecc/run_livecc.py OUT_DIR --fake --clock sim --races R   (CPU, no torch)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core  # noqa: E402

MODEL_ID = "chenjoya/LiveCC-7B-Instruct"
UPSTREAM = {"repo": "https://github.com/showlab/livecc", "commit": "fdaa91e08861f72ece8166cb6571ed2f7fbac671",
            "entry": "demo/infer.py LiveCCDemoInfer.live_cc", "license": "Apache-2.0"}
PROFILE = "livecc"
MAX_PIXELS = 384 * 28 * 28
SETTINGS = {"max_pixels": MAX_PIXELS, "repetition_penalty": 1.15, "max_new_tokens": 16, "do_sample": False,
            "streaming_eos_base_threshold": 0.0, "streaming_eos_threshold_step": 0, "fps": 2,
            "initial_fps_frames": 6, "streaming_fps_frames": 2, "seed": 0}
COMMENTARY_PROMPT = ("You are an expert video commentator providing real-time, insightful, "
                     "and engaging commentary on visual content.\n")


def title_of(race):
    d = race["date"]
    return f"Horse racing at Seoul Racecourse, Korea: Race {race['race_no']}, {d[:4]}-{d[4:6]}-{d[6:]}"


def con_prompt(race, card):
    """The [Con] text of the LiveSports-3K-CC evaluation template with title = race title, previous commentary =
    race card."""
    return (COMMENTARY_PROMPT + f"This is a video titled \"{title_of(race)}\".\n"
            + f"Here is previous commentary of the video:\n\n{card}\n\n" + "Please continue to comment the video.")


class _Batch:
    def __init__(self, arr):
        self._arr = arr

    def asnumpy(self):
        return self._arr


class GuardedReader:
    """decord.VideoReader stand-in for livecc_utils.get_smart_resized_clip: _frame_pts[:, 1] = slot times, so the
    upstream timestamp search maps t = i / 2 to frame i; get_batch goes through the turn's TurnFrames (causal check)."""

    def __init__(self, store):
        import numpy as np
        self.store, self.view = store, None
        t = np.asarray(store.times, dtype=np.float64)
        self._frame_pts = np.stack([t, t], axis=1)

    def __len__(self):
        return len(self.store.times)

    def get_frame_timestamp(self, i):
        return self._frame_pts[i]

    def get_batch(self, idxs):
        if self.view is None:
            raise core.CausalityError("frames requested outside a turn")
        return _Batch(self.view.arrays(list(idxs)))


class LiveCCModel(core.StreamingModel):
    system = "sys-livecc"
    label = "livecc-7b-instruct"
    first_turn_s = SETTINGS["initial_fps_frames"] / SETTINGS["fps"]

    def __init__(self, infer, info=None, to_tensor=None, tokenizer=None, seed_fn=None):
        self.infer, self.info = infer, info or {}
        self.to_tensor = to_tensor or (lambda x: x)
        self.tokenizer, self.seed_fn = tokenizer, seed_fn
        self.state = self.reader = self.message = None

    def describe(self):
        return {"system": self.system, "label": self.label, "model_id": MODEL_ID, "upstream": UPSTREAM,
                "settings": SETTINGS, "profile": PROFILE, "con_template": con_prompt(
                    {"date": "YYYYMMDD", "race_no": "N"}, "<race card>"), **self.info}

    def start_race(self, race, card, condition, store):
        if self.seed_fn:
            self.seed_fn(SETTINGS["seed"])
        self.reader = GuardedReader(store)
        key = f"preencoded://{race['race_key']}.{condition}"
        self.infer._cached_video_readers_with_hw = {key: (self.reader, store.height, store.width)}
        self.state = {"video_path": key, "video_pts": self.to_tensor(self.reader._frame_pts[:, 1]),
                      "last_video_pts_index": -1}
        self.message = con_prompt(race, card)
        return {"con": self.message}

    def step(self, k, a, b, frames):
        self.reader.view = frames
        self.state["video_timestamp"] = b
        try:
            out = list(self.infer.live_cc(
                message=self.message, state=self.state, max_pixels=SETTINGS["max_pixels"],
                do_sample=SETTINGS["do_sample"], repetition_penalty=SETTINGS["repetition_penalty"],
                streaming_eos_base_threshold=SETTINGS["streaming_eos_base_threshold"],
                streaming_eos_threshold_step=SETTINGS["streaming_eos_threshold_step"]))
        finally:
            self.reader.view = None
        if len(out) != 1:
            raise RuntimeError(f"turn {k} [{a}, {b}): live_cc yielded {len(out)} turns, expected 1")
        (s, e), response, self.state = out[0]
        if abs(float(s) - a) > 1e-6 or abs(float(e) - b) > 1e-6:
            raise RuntimeError(f"turn {k}: live_cc window {float(s)}-{float(e)} != [{a}, {b})")
        past = self.state.get("past_ids")
        tokens = {"context_after": int(past.shape[1]) if past is not None and hasattr(past, "shape") else None,
                  "out": len(self.tokenizer(response, add_special_tokens=False).input_ids) if self.tokenizer else None}
        return {"raw_text": response, "text": core.clean_text(response), "tokens": tokens,
                "meta": {"window_label": f"Time={float(s):.1f}-{float(e):.1f}s"}}


def load_real(model_dir, repo_dir, allow_mismatch=False):
    import random

    import numpy as np
    import torch
    sys.path.insert(0, str(repo_dir))
    from demo.infer import LiveCCDemoInfer  # noqa: E402  (applies the liger kernel patch on import)

    weights = core.weights_record(model_dir, MODEL_ID)
    if not weights["all_match"] and not allow_mismatch:
        raise SystemExit(f"weights differ from the pinned revision: {weights['problems'][:5]}")
    git = core.git_state(repo_dir)
    if git["commit"] != UPSTREAM["commit"] or git["dirty"]:
        raise SystemExit(f"upstream checkout {git} is not {UPSTREAM['commit']} (clean)")
    infer = LiveCCDemoInfer(model_path=str(model_dir), device="cuda")

    def seed(s):
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        torch.cuda.manual_seed_all(s)

    info = {"weights": weights, "upstream_checkout": git, "attn_implementation": "flash_attention_2",
            "dtype": str(infer.model.dtype), "visual_tokens_per_turn": (392 // 28) * (728 // 28)}
    return LiveCCModel(infer, info, to_tensor=torch.from_numpy, tokenizer=infer.processor.tokenizer, seed_fn=seed)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    core.add_run_args(ap)
    ap.add_argument("--model-dir", help="local snapshot of chenjoya/LiveCC-7B-Instruct at the pinned revision")
    ap.add_argument("--repo-dir", help="showlab/livecc checkout at the pinned commit")
    a = ap.parse_args(argv)
    if a.fake:
        import fakes
        model = LiveCCModel(fakes.FakeLiveCCInfer(), {"fake": True})
    else:
        if not (a.model_dir and a.repo_dir):
            ap.error("--model-dir and --repo-dir are required (or --fake)")
        model = load_real(a.model_dir, a.repo_dir, a.allow_weight_mismatch)
    return core.run_from_args(model, a, PROFILE, SETTINGS)


if __name__ == "__main__":
    sys.exit(main())
