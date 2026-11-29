"""CPU fakes of the two upstream inference objects (no torch): used by --fake runs and the tests.

FakeLiveCCInfer.live_cc is a line-by-line port of the frame-selection path of showlab/livecc @ fdaa91e
demo/infer.py LiveCCDemoInfer.live_cc (steps 1-4) and livecc_utils.get_smart_resized_clip (padding the timestamps
to an even count, the pts search, trimming to an even count), with numpy in place of torch. Generation is replaced by
a scripted text. So the adapter's state handling and the causal guard are exercised through the upstream logic.
FakeProactInfer.infer_one_chunk mirrors multi_assistant_inference.infer_one_chunk: reads video_reader.get_inputs(sec),
gates on a scripted score against the assistant threshold, returns ([AssistantResponse], extra_info).
Both spend a scripted latency on the replay clock when it is a SimClock (else they sleep it).
"""

import re
import time
from dataclasses import dataclass

import numpy as np

FRAGMENTS = ("Number {no}", "{name}", "is in front.", "", "{name}", "leads", "from number {no2}.", "", "",
             "They are", "in the straight now,", "{name}", "kicks clear.", "")


def runners_from_card(text):
    """(no, name) pairs from the race card table rows "5 | WINNER RISING | ..."."""
    out = []
    for line in text.splitlines():
        m = re.match(r"^(\d+) \| ([^|]+?) \|", line)
        if m:
            out.append((int(m.group(1)), m.group(2).title()))
    return out or [(1, "Horse One"), (2, "Horse Two")]


def scripted(k, runners):
    frag = FRAGMENTS[k % len(FRAGMENTS)]
    no, name = runners[(k // len(FRAGMENTS)) % len(runners)]
    no2 = runners[(k // len(FRAGMENTS) + 1) % len(runners)][0]
    return frag.format(no=no, name=name, no2=no2)


def spend(reader, dt):
    clock = getattr(getattr(reader, "view", None), "clock", None)
    if clock is not None and hasattr(clock, "spend"):
        clock.spend(dt)
    else:
        time.sleep(dt)


def default_latency(k):
    return 0.30 + 0.05 * (k % 4)


class FakeLiveCCInfer:
    fps = 2
    initial_fps_frames = 6
    streaming_fps_frames = 2
    initial_time_interval = initial_fps_frames / fps
    streaming_time_interval = streaming_fps_frames / fps
    frame_time_interval = 1 / fps
    FRAME_FACTOR = 2  # qwen_vl_utils FRAME_FACTOR
    FPS = 2.0  # qwen_vl_utils FPS (the padding step in get_smart_resized_clip)

    def __init__(self, latency=default_latency):
        self._cached_video_readers_with_hw = {}
        self.latency, self.turn, self.requests = latency, 0, []

    def _clip(self, video_reader, timestamps, video_pts, video_pts_index_from):
        """get_smart_resized_clip, numpy port (resize omitted: the pre-encoded frames already have the input size)."""
        while len(timestamps) % self.FRAME_FACTOR != 0:
            timestamps = np.concatenate([timestamps, timestamps[-1:] + 1 / self.FPS])
        clip_idxs = []
        for timestamp in timestamps:
            while video_pts_index_from < len(video_pts) and video_pts[video_pts_index_from] < timestamp:
                video_pts_index_from += 1
            if video_pts_index_from >= len(video_pts):
                break
            clip_idxs.append(video_pts_index_from)
        while len(clip_idxs) % self.FRAME_FACTOR != 0:
            clip_idxs = clip_idxs[:-1]
            timestamps = timestamps[:-1]
        clip = video_reader.get_batch(clip_idxs).asnumpy()
        return clip, timestamps, clip_idxs

    def live_cc(self, message, state, max_pixels=384 * 28 * 28, default_query="Please describe the video.",
                do_sample=True, repetition_penalty=1.05, streaming_eos_base_threshold=None,
                streaming_eos_threshold_step=None, hf_spaces=False, **kwargs):
        video_timestamp, last_timestamp = state.get("video_timestamp", 0), state.get("last_timestamp", -1 / self.fps)
        video_path = state.get("video_path", None)
        if not video_path:
            return
        if video_path not in self._cached_video_readers_with_hw:
            raise RuntimeError("fake: the adapter must install the reader")  # upstream would open the path with decord
        video_pts = state.get("video_pts", None)
        if video_pts is None:
            return
        video_timestamp = min(video_timestamp, video_pts[-1])
        if last_timestamp + self.frame_time_interval > video_pts[-1]:
            state["video_end"] = True
            return
        video_reader, resized_height, resized_width = self._cached_video_readers_with_hw[video_path]
        last_video_pts_index = state["last_video_pts_index"]
        initialized = last_timestamp >= 0
        if not initialized:
            video_timestamp = max(video_timestamp, self.initial_time_interval)
            self.turn = 0  # fake only: a new race restarts the script, so every race-run is reproducible
        if video_timestamp <= last_timestamp + self.frame_time_interval:
            return
        timestamps = np.arange(last_timestamp + self.frame_time_interval, video_timestamp, self.frame_time_interval)
        clip, clip_timestamps, clip_idxs = self._clip(video_reader, timestamps, video_pts, last_video_pts_index + 1)
        if len(clip_idxs) == 0:
            return
        state["last_video_pts_index"] = clip_idxs[-1]
        state["last_timestamp"] = clip_timestamps[-1]
        interleave_clips, interleave_timestamps = [], []
        if not initialized:
            interleave_clips.append(clip[:self.initial_fps_frames])
            interleave_timestamps.append(clip_timestamps[:self.initial_fps_frames])
            clip = clip[self.initial_fps_frames:]
            clip_timestamps = clip_timestamps[self.initial_fps_frames:]
        if len(clip) > 0:
            n = self.streaming_fps_frames
            interleave_clips.extend([clip[i:i + n] for i in range(0, len(clip), n)])
            interleave_timestamps.extend([clip_timestamps[i:i + n] for i in range(0, len(clip_timestamps), n)])
        runners = runners_from_card(message or "")
        for clip, timestamps in zip(interleave_clips, interleave_timestamps):
            start_timestamp, stop_timestamp = float(timestamps[0]), float(timestamps[-1]) + self.frame_time_interval
            if message and state.get("message", None) != message:
                state["message"] = message
            self.requests.append({"window": (start_timestamp, stop_timestamp), "n_frames": len(clip),
                                  "shape": tuple(clip.shape), "message_sent": self.turn == 0})
            text = scripted(self.turn, runners)
            spend(video_reader, self.latency(self.turn))
            self.turn += 1
            state["past_ids"] = np.zeros((1, 100 * self.turn))
            yield (start_timestamp, stop_timestamp), (" " + text + " ..." if text else " ..."), state


@dataclass
class AssistantResponse:
    assistant_id: int = None
    assistant_name: str = None
    commentary: str = None
    active: bool = False
    score: float = 0.0
    begin_second: int = -1


class FakeAssistant:
    def __init__(self):
        self.state_threshold, self.system_prompt, self.kv, self.dynamic_token_cnt = 0.5, None, None, 0

    def clear_session(self):
        self.system_prompt, self.dynamic_token_cnt = None, 0

    def prime_system_prompt(self, system_prompt=None):
        self.system_prompt = system_prompt

    def set_threshold(self, t):
        self.state_threshold = t


class FakeProactInfer:
    silence_eos_token = " ..."

    def __init__(self, latency=default_latency, scores=None):
        self.assistants = [FakeAssistant()]
        self.video_reader, self.latency, self.histories, self.inputs = None, latency, [], []
        self.scores = scores or (lambda sec: 0.9 if sec % 5 != 4 else 0.1)

    def infer_one_chunk(self, begin_second, history=None, user_query=None, previous_responses=None):
        mm = self.video_reader.get_inputs(begin_second)
        self.inputs.append({"sec": begin_second, "n_frames": len(mm["videos"][0]),
                            "meta": (mm.get("video_metadata") or [None])[0]})
        self.histories.append(history)
        if history:
            self.card = history  # sec 0 of each race
        a = self.assistants[0]
        score = self.scores(begin_second)
        active = score > a.state_threshold
        a.dynamic_token_cnt += 420
        runners = runners_from_card(getattr(self, "card", "") or "")
        text = scripted(begin_second, runners)
        spend(self.video_reader, self.latency(begin_second))
        r = AssistantResponse(0, "SPEAKER_0", (" " + text if text else self.silence_eos_token) if active
                              else self.silence_eos_token, active, score, begin_second)
        return {0: r}, {"cache": {"time": 0.01}, "forward": {"time": 0.02, "token_cnt": 6 if active else 0}}
