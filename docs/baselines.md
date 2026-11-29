# Baselines

Six baselines, one per method class of the prior work on live (sports) commentary. The first evaluation runs them in
the masked condition only (the on-screen running-order band is blacked out). Every baseline gets the same inputs:
the pre-race card, the race video (frames or clips at its own published input policy), the same race window and the
same scorer. Deviations from the source papers are logged in code (`DEVIATIONS` lists, step meta, run manifests).

Classes: [T] trained end-to-end video LLM, [P] zero-shot prompting harness on an off-the-shelf multimodal LLM,
[M] modular pipeline (perception -> state -> writer), [V] verifier / abstention gate, [A] agentic tool-use loop.

| ID | System (code) | Source | Class | What the source trains | Our adaptation |
|---|---|---|---|---|---|
| B1 | Pause-aware VLM prompting (`commentary/systems/video2text.py`) | Video2Text, Afzal et al., LREC 2026, arXiv 2603.02655 | [P] | nothing (GPT-4.1, LLaVA-NeXT-Video-7B, Qwen2.5-VL-7B zero-shot, Sec 4.3) | reimplemented from the paper and the behaviour of its code (no code or text copied; the repository has no licence); realtime variant: `<WAIT>` or one line, 2 stills per query, history with times, next call after words / 4 s; prompts adapted to horse racing; race card appended |
| B2 | LiveCC-7B-Instruct (`gpu_baselines/livecc/`) | LiveCC, Chen et al., CVPR 2025, arXiv 2504.16030 | [T] | full LLM of Qwen2-VL-7B on YouTube ASR (Live-CC-5M pretrain, Live-WhisperX-526K SFT) | official weights, upstream `live_cc` unchanged, zero-shot; race card in the previous-commentary slot; run 2026-11-29: masked, `CLOCK=sim`, on an L40S (g6e.xlarge; the L4 smoke had RTF 1.087), ~$2.1 at list prices, `results/20261129-gpu-livecc-runs.md` |
| B3 | Perception -> LLM writer, ungated (`commentary/systems/writer_ungated.py`) | Mori et al., ACL 2025 demo (2025.acl-demo.38); Renella and Eger 2023 (CEUR-WS vol. 3626, paper 7) | [M] | Mori: nothing (third-party tracker / OCR, GPT-4o writer) | shared order stream as the state, template event string, zero-shot writer; colour lines at the human non-checkable share (prior-rate policy) |
| B4 | Verifier-gated writer (`commentary/systems/verifier_gated.py`) | Pitwall, arXiv 2607.06495 | [V] | LoRA Phi-4-mini serving generator on verifier-gated targets (Sec 6.2, 7.7) | training-free: Pitwall's corpus loop run online (write, extract typed claims, verify against the current state, retry up to 2x, template / inventory fallback) with B3's writer |
| B5 | Agentic VLM with bounded tools (`commentary/systems/agentic_vlm.py`) | DVD, NeurIPS 2025, arXiv 2505.18079; VideoAgent, ECCV 2024, arXiv 2403.10517 | [A] | nothing (DVD: GPT-4.1 + o3; VideoAgent: GPT-4) | causal tools over the current context only (crop / zoom, race card, ticker read in the ticker condition), 1 tool round; a deadline variant is a sensitivity |
| B6 (optional) | Proact-VL (`gpu_baselines/proactvl/`) | Proact-VL, ICML 2026, arXiv 2603.03447 | [T] | LLM + gated FLAG head from LiveCC-7B-Base, 128k samples (Sec 4.3, 5.1) | official weights, upstream driver, zero-shot; we run the Qwen3-VL checkpoint (`oaaoaa/proactvl_base_qwen3vl`, gated; fallback `proactvl_base_liveccbase`), while the paper's main tables use the LiveCC-Base variant; speak if p >= 0.3 (0.5 sensitivity); 3 seeds |

Reference and bound rows (cheap, no model): the human broadcast (YouTube auto captions; its claim files are not
part of the public repository, `docs/data.md` section 5), a floor
(`floor_colour`: card colour lines at a fixed interval, no order claims) and an oracle upper bound
(`oracle_template`: template on the official checkpoint orders, `--oracle-stream`).

## Backbone policy

- Trained models (B2, B6): the authors' released weights; the model is the contribution.
- Method baselines (B1, B3, B4, B5) and the shared order stream: one shared backbone, so table differences are method
  differences (Video2Text runs one harness on several backbones, Sec 4.3; DVD swaps its reasoning model, Tab. 6).
  Backbone: `openai/gpt-6-luna` at reasoning effort low through OpenRouter (list price $0.1 / $0.5 per M tokens,
  2026-11-28).
- Known limitation: luna reads the masked-frame running order poorly (tau-b about 0.21 against the official order on
  44 probe checkpoints, a stronger model about 0.82), so order-based scores of every API baseline and of the luna
  order stream will be low. Its own per-runner confidences were nearly all above 0.5 and did not rank right above
  wrong orders, so the stream's unsure flag is uninformative; confidences are kept as reported (no calibration, no
  override).
- Faithfulness rows, optional: B1 on the paper's GPT-4.1 for a few races; B5 with o3 offline on a few races.
- Terra run set (2026-11-29): B1, B3, B4, B5 and the shared order stream with backbone `openai/gpt-6.1-terra` at
  reasoning effort low, provider openai, list price $1 / $5 per M tokens; every other setting as in the luna
  commands of `README.md`. Requests went through the Vercel AI Gateway via `scripts/vercel_gateway_shim.py` (same
  request body, `--allow-custom-base`); the recorded cost is the gateway's billed cost (market price plus a
  $0.0001 per-request surcharge). Records and scores: `results/20261129-terra-runs.md`.

## Shared order stream (B3, B4)

`commentary/order_stream.py` reads the running order from masked stills (3 stills per call) with the shared backbone
and writes `<race>.order-stream.jsonl` rows with a measured `t_available`. B3 and B4 read it through
`commentary/run.py run --stream`, in realtime mode only (offline gating would show readings before they existed).
The stream run records its window (`config.policy.pre_s` / `post_s`, defaults 2.5 / 2.0); the B3 / B4 run must use
the same window.

## Logged deviations (summary)

- B1: backbone = the shared model, not GPT-4.1; prompts adapted per domain ("car racing games" -> "horse racing", as
  the paper adapts prompts per dataset, Tables 8-9); realtime closing instruction reworded from the paper code's
  behaviour (no text copied, the repository has no licence); visible 50-token cap enforced in code because reasoning
  tokens count against the request limit; after `<WAIT>` the next call goes at the next chunk boundary; force rule by
  video time (20 s since the last spoken line). Full list: `video2text.py` `DEVIATIONS`.
- B2: frames pass ffmpeg bicubic scaling and intra-only x264 (CRF 12) instead of decord; generation follows the
  streaming demo (16 new tokens per turn, KV cache across turns) with the evaluation repetition penalty 1.15 instead of
  the demo's 1.05; the card sits in a slot trained on ASR text. The KV cache is never trimmed (upstream), so long
  races run past the model's 32,768-token limit (max_position_embeddings; 36 of 52 races, 15% of turns in the
  2026-11-29 run).
- B3: Mori's soccer perception replaced by the shared order stream; colour probability 0.591 = the human
  non-checkable sentence share on 7 of the eval races (a style statistic, not tuned on any system metric).
- B4: the verifier's extractor is the scorer's frozen extractor (Pitwall used an LLM extractor; this favours the
  baseline); the state is a noisy stream with unit confidences, not an exact timing snapshot; finish calls held to a
  finish-line reading; zero-shot writer instead of a LoRA fine-tune; the retry turn names the failed claims.
  Sensitivity: retries = 1, and the strict arm fail_unsupported = true.
- B5: tools read only the current context (the sources' tools search a whole-video database, which is not causal);
  one tool round; the deadline variant (fallback when the step would miss its deadline) is ours and a sensitivity
  only.
- B6: Proact-VL frames on the exact 2 fps grid with clip-relative timestamps; our horse-racing system-prompt prefix and
  persona joined with the upstream solo-commentary prompt; race card in the history slot at second 0 only.
- B2 / B6 runner details and their replay contract: `gpu_baselines/README.md`.

## Is zero-shot use fair for B2 and B6?

Later work runs both models zero-shot on new domains (Proact-VL Sec 5.1 runs LiveCC and StreamingVLM on gaming; DirCast,
arXiv 2610.31734, runs both on Dota 2). The reference commentary is English, so English output is not a language
mismatch. Neither paper names horse racing in its training data. Their headline numbers are LLM-judge win rates, which
this benchmark does not use, so no published number transfers to our tables.

## Not runnable

DirCast (no weights; needs per-player feeds), StreamMind (no checkpoint), Gemini Live (not used).
