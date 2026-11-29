"""B6 (optional): Proact-VL (ICML 2026, arXiv 2603.03447) under the causal queue replay of core.py.

Upstream code is used unchanged: microsoft/AnthropomorphicIntelligence @ ff6a7d8, Proact-VL/ (code MIT; checkpoints
oaaoaa/proactvl_base_* are cc-by-nc-4.0 and gated "auto" on the Hub). Entry
proactvl/infer/multi_assistant_inference.py MultiAssistantStreamInference.infer_one_chunk(sec, history, user_query,
previous_responses), one call per second as evaluation/gaming/distributed_generate_gaming.py: the user turn is
[history at sec 0] + <|VIDEO|> (2 frames) + <|FLAG|>; sigmoid(FLAG logit) > tau -> the assistant speaks (at most
max_new_tokens), else " ..." (silence) is prefilled; KV cache max 16,384 tokens, oldest 20% evicted.
The wrapper only replaces the video reader (`infer.video_reader`): GuardedSecondReader.get_inputs(sec) returns the
same processor inputs as proactvl/infer/video_reader.py for second sec, built from the pre-encoded 2 fps clip
(frames sec and sec + 0.5; Qwen3-VL: 864x480 = smart_resize of 1080p with MAX_PIXELS 540*28*28 and factor 32,
metadata fps 2 and clip frame indices, do_resize False; Qwen2-VL / LiveCC-Base fallback: 840x476) and only after the
turn's end has passed on the replay clock (TurnFrames causal check).
Prompts (logged per race): system = our horse-racing prefix + persona, joined like
proactvl/utils/conversations.construct_val_system_prompt with SOLO_COMMENTARY_PROMPTS[0]; race card in the history
slot at sec 0 only (as the driver: history is cleared after the first second).
Settings: tau 0.3 (paper main) or 0.5 (sensitivity); sampling as the driver (do_sample, temperature 0.7, top_p 0.9,
repetition_penalty 1.15, max_new_tokens 12) with a fixed seed per race (torch / cuda / numpy / random) -> 3 seeds.

Usage (GPU instance, env/proactvl venv):
  python -I gpu_baselines/proactvl/run_proactvl.py OUT_DIR --ckpt-dir DIR --base-dir DIR --repo-dir DIR
      [--checkpoint oaaoaa/proactvl_base_qwen3vl] [--tau 0.3] [--seed 0] [--races ...] [--clock wall|sim]
  python -I gpu_baselines/proactvl/run_proactvl.py OUT_DIR --fake --clock sim --races R   (CPU, no torch)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core  # noqa: E402

UPSTREAM = {"repo": "https://github.com/microsoft/AnthropomorphicIntelligence", "subdir": "Proact-VL",
            "commit": "ff6a7d8e7381f9a88f3ae2841848af52134b26da",
            "entry": "proactvl/infer/multi_assistant_inference.py MultiAssistantStreamInference.infer_one_chunk",
            "license": "MIT (code); checkpoints cc-by-nc-4.0"}
CHECKPOINTS = {  # checkpoint -> (base model loaded first by ProAct_OmniModel.__init__, clip profile, processor class)
    "oaaoaa/proactvl_base_qwen3vl": ("Qwen/Qwen3-VL-8B-Instruct", "proactvl-qwen3vl", "Qwen3VLProcessor"),
    "oaaoaa/proactvl_base_liveccbase": ("chenjoya/LiveCC-7B-Base", "proactvl-liveccbase", "Qwen2VLProcessor"),
}
PRIMARY, FALLBACK = "oaaoaa/proactvl_base_qwen3vl", "oaaoaa/proactvl_base_liveccbase"
MIN_PIXELS, MAX_PIXELS = 128 * 28 * 28, 540 * 28 * 28  # proactvl/infer/video_reader.py
GENERATE = {"do_sample": True, "max_new_tokens": 12, "temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.15}
INFER = {"use_audio_in_video": False, "max_kv_tokens": 16384, "assistant_num": 1, "enable_tts": False}
TAUS = (0.3, 0.5)
# ours (no horse-racing prefix upstream; modelled on SOCCERNET_PREFIX_PROMPT "You are a live commentator for a soccer
# match.") and our persona; the task prompt is upstream SOLO_COMMENTARY_PROMPTS[0], copied here and checked against the
# checkout at load time
PREFIX = "You are a live commentator for a horse race at Seoul Racecourse, Korea."
PERSONA = ("A professional horse racing race caller who follows the whole field, names the horses by their saddle "
           "numbers and names, and calls the running order, the leaders and the finish clearly and accurately.")
SOLO_PROMPT_0 = (
    "Your role is to independently analyze and narrate the game, delivering insightful, engaging, and natural "
    "commentary just like a human expert. Focus on key plays, tactics, player actions, and exciting moments to keep "
    "viewers informed and entertained. It is not necessary to speak continuously—during uneventful or transitional "
    "parts of the match, you may remain silent. Always maintain a lively yet professional tone, and adapt your "
    "commentary to the real-time action shown in the video. Please always use polite, restrained, and family-friendly "
    "language, and do not use any profanity, insults, or discriminatory slurs.")
HISTORY_HEADER = "Race card:\n"


def system_prompt():
    """construct_val_system_prompt layout: " ".join([prefix, persona block, task prompt])."""
    return " ".join([PREFIX, f"Here is the persona of the commentator:\n{PERSONA}\n", SOLO_PROMPT_0])


def system_id(tau, seed, checkpoint=PRIMARY):
    tag = "" if checkpoint == PRIMARY else "-liveccbase"
    return f"sys-proactvl{tag}-tau{tau:g}-seed{seed}"


class GuardedSecondReader:
    """proactvl VideoReader stand-in: get_inputs(sec) -> processor kwargs for the 2 frames of second sec."""

    def __init__(self, store, processor_class, torch_mod=None):
        self.store, self.processor_class, self.torch, self.view = store, processor_class, torch_mod, None
        self.calls = []

    def get_inputs(self, sec):
        if self.view is None:
            raise core.CausalityError("frames requested outside a turn")
        idx = [2 * int(sec), 2 * int(sec) + 1]
        arr = self.view.arrays(idx)  # (2, H, W, 3) uint8, causal + own-turn check
        self.calls.append(int(sec))
        clip = arr.transpose(0, 3, 1, 2)  # TCHW like qwen-vl-utils fetch_video
        if self.torch is not None:
            clip = self.torch.from_numpy(clip.copy()).float()
        if self.processor_class == "Qwen3VLProcessor":
            meta = {"fps": float(core.FPS), "frames_indices": idx, "total_num_frames": len(self.store.times),
                    "video_backend": "preencoded"}
            return {"images": None, "videos": [clip], "video_metadata": [meta], "return_tensors": "pt",
                    "do_resize": False, "do_sample_frames": False}
        if self.processor_class in ("Qwen2VLProcessor", "Qwen2_5_VLProcessor"):
            return {"images": None, "videos": [clip], "return_tensors": "pt", "padding": True,
                    "size": {"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS}}
        raise NotImplementedError(self.processor_class)


class ProactVLModel(core.StreamingModel):
    label = "proactvl"
    first_turn_s = core.TURN_S

    def __init__(self, infer, checkpoint, tau, seed, info=None, torch_mod=None, seed_fn=None):
        self.infer, self.checkpoint, self.tau, self.seed = infer, checkpoint, tau, seed
        self.info, self.torch, self.seed_fn = info or {}, torch_mod, seed_fn
        self.system = system_id(tau, seed, checkpoint)
        self.label = "proactvl-" + checkpoint.split("/")[-1].removeprefix("proactvl_base_")
        self.processor_class = CHECKPOINTS[checkpoint][2]
        self.reader = self.history = None

    def describe(self):
        return {"system": self.system, "label": self.label, "checkpoint": self.checkpoint,
                "base_model": CHECKPOINTS[self.checkpoint][0], "profile": CHECKPOINTS[self.checkpoint][1],
                "upstream": UPSTREAM, "tau": self.tau, "seed": self.seed, "generate": GENERATE, "infer": INFER,
                "system_prompt": system_prompt(), "history_template": HISTORY_HEADER + "<race card>", **self.info}

    def start_race(self, race, card, condition, store):
        if self.seed_fn:
            self.seed_fn(self.seed)
        a = self.infer.assistants[0]
        a.clear_session()
        a.prime_system_prompt(system_prompt())
        a.set_threshold(self.tau)
        self.reader = GuardedSecondReader(store, self.processor_class, self.torch)
        self.infer.video_reader = self.reader
        self.history = HISTORY_HEADER + card
        return {"system": system_prompt(), "history": self.history}

    def step(self, k, a, b, frames):
        if abs(a - k) > 1e-9:
            raise RuntimeError(f"turn {k} starts at {a}, Proact-VL turns are whole seconds")
        self.reader.view = frames
        try:
            resp, extra = self.infer.infer_one_chunk(k, history=self.history if k == 0 else "", user_query="",
                                                     previous_responses="")
        finally:
            self.reader.view = None
        r = resp[0]
        raw = r.commentary or ""
        a0 = self.infer.assistants[0]
        kv = getattr(a0, "kv", None)
        kv_len = None
        if kv is not None and hasattr(kv, "get_seq_length"):
            kv_len = int(kv.get_seq_length())
        return {"raw_text": raw, "text": core.clean_text(raw) if r.active else "",
                "tokens": {"out": (extra.get("forward") or {}).get("token_cnt"), "kv_len": kv_len,
                           "dynamic": getattr(a0, "dynamic_token_cnt", None)},
                "meta": {"active": bool(r.active), "score": round(float(r.score), 6), "tau": self.tau,
                         "cache_s": round((extra.get("cache") or {}).get("time", 0.0), 4),
                         "forward_s": round((extra.get("forward") or {}).get("time", 0.0), 4)}}


def load_real(checkpoint, ckpt_dir, base_dir, repo_dir, tau, seed, allow_mismatch=False):
    import os
    import random

    import numpy as np
    import torch
    base_id = CHECKPOINTS[checkpoint][0]
    weights = {"checkpoint": core.weights_record(ckpt_dir, checkpoint), "base": core.weights_record(base_dir, base_id)}
    bad = [p for w in weights.values() for p in w["problems"]]
    if bad and not allow_mismatch:
        raise SystemExit(f"weights differ from the pinned revisions: {bad[:5]}")
    git = core.git_state(repo_dir)
    if git["commit"] != UPSTREAM["commit"] or git["dirty"]:
        raise SystemExit(f"upstream checkout {git} is not {UPSTREAM['commit']} (clean)")
    # ProAct_OmniModel.__init__ loads the base by its Hub id: resolve it offline from the pinned local snapshot
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, str(Path(repo_dir) / UPSTREAM["subdir"]))
    from proactvl.infer.multi_assistant_inference import MultiAssistantStreamInference  # noqa: E402
    from proactvl.utils.conversations import SOLO_COMMENTARY_PROMPTS  # noqa: E402
    if SOLO_COMMENTARY_PROMPTS[0] != SOLO_PROMPT_0:
        raise SystemExit("SOLO_COMMENTARY_PROMPTS[0] in the checkout differs from the copy in run_proactvl.py")
    infer = MultiAssistantStreamInference(None, str(ckpt_dir), {**INFER, "state_threshold": tau}, dict(GENERATE),
                                          None, "cuda:0")

    def seed_all(s):
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        torch.cuda.manual_seed_all(s)

    cls = infer.model.processor.__class__.__name__
    if cls != CHECKPOINTS[checkpoint][2]:
        raise SystemExit(f"processor {cls}, expected {CHECKPOINTS[checkpoint][2]}")
    info = {"weights": weights, "upstream_checkout": git, "processor": cls, "dtype": str(infer.model.llm.dtype)}
    return ProactVLModel(infer, checkpoint, tau, seed, info, torch, seed_all)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    core.add_run_args(ap)
    ap.add_argument("--checkpoint", choices=sorted(CHECKPOINTS), default=PRIMARY)
    ap.add_argument("--ckpt-dir", help="local snapshot of the checkpoint at the pinned revision")
    ap.add_argument("--base-dir", help="local snapshot of its base model (HF cache layout, resolved offline)")
    ap.add_argument("--repo-dir", help="AnthropomorphicIntelligence checkout at the pinned commit")
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.fake:
        import fakes
        model = ProactVLModel(fakes.FakeProactInfer(), a.checkpoint, a.tau, a.seed, {"fake": True})
    else:
        if not (a.ckpt_dir and a.base_dir and a.repo_dir):
            ap.error("--ckpt-dir, --base-dir and --repo-dir are required (or --fake)")
        model = load_real(a.checkpoint, a.ckpt_dir, a.base_dir, a.repo_dir, a.tau, a.seed, a.allow_weight_mismatch)
    settings = {"tau": a.tau, "seed": a.seed, "checkpoint": a.checkpoint, "generate": GENERATE, "infer": INFER}
    return core.run_from_args(model, a, CHECKPOINTS[a.checkpoint][1], settings)


if __name__ == "__main__":
    sys.exit(main())
