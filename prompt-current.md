# The prompt — current version

> **This is the version that works today** (2026-08-14), against this repository
> and current upstream. Use this one.
>
> The version shown in the video is preserved verbatim in
> [`prompt.md`](prompt.md). What changed is listed at the bottom of this file.

Paste everything below the line into Claude Code, opened in your install
directory.

---

I'm building a fully local, real-time voice conversation AI on this machine. Walk me through it one step at a time.

## Environment

- **Windows 11, native — no WSL.** This runs on Windows Python directly.
- GPU: RTX 5080, **16 GB VRAM** (Blackwell, sm_120)
- Working directory: `D:\ai\s2s` — deliberately short and ASCII. Chinese characters, spaces or `+` in the path are the number one beginner failure.
- **Everything lives on the D drive**, including the virtual environment. Model weights plus CUDA wheels run to roughly 19 GB and I don't want that on C. Create the venv at `D:\ai\s2s\.venv` and use it for every `pip install` — never system Python.
- This repository is checked out at `D:\ai\s2s\ai-companion`. **Read `tutorial.md` in it before doing anything.** It is written against current upstream and its commands are known to work.

## Two things specific to my machine — check these before anything else

**① The 5080 is Blackwell (sm_120). PyTorch compatibility is not guaranteed.**

My driver reports CUDA UMD 13.3. Install `torch==2.9.1 torchaudio==2.9.1` from the `cu128` index **before** installing the project, then verify — **before downloading any model weights**:

```python
import torch
print(torch.__version__, torch.version.cuda)
print(torch.cuda.get_arch_list())          # must contain sm_120
print(torch.cuda.get_device_capability(0)) # must be (12, 0)
x = torch.randn(1000, 1000, device="cuda") @ torch.randn(1000, 1000, device="cuda")
torch.cuda.synchronize()
print(x.sum().item())                       # must not throw
```

If `sm_120` is missing, or you get `no kernel image is available for execution on the device`, **stop** and fix PyTorch before downloading 9.7 GB of weights. Re-run this same check after `pip install -e .` — a silent torch downgrade is exactly the kind of thing that surfaces three hours later as a mysterious CUDA error.

**② The model target is Qwen3-8B-Q5_K_M, not 14B. This is decided — don't talk me up to 14B.**

Older advice recommends 14B Q4 for 16 GB cards. I've measured and rejected it:

| | 14B Q4 | 8B Q5 |
|---|---|---|
| LLM weights | 8.5 GB | 5.7 GB |
| Whisper + Qwen3-TTS + CUDA context | ~6.1 GB | ~6.1 GB |
| Subtotal | **14.6 GB** | **11.8 GB** |
| + Windows desktop baseline, measured | +2.3–2.6 GB | +2.3–2.6 GB |
| My card is 16.3 GB | **16.9–17.2 GB — does not fit** | ~14.1–14.4 GB |

**14B does not actually fit.** The card is 16.3 GB and Windows is holding 2.3–2.6 GB before a single model loads — that is the measured idle floor after display hygiene, and it does not go lower. 14.6 GB of models on top is over budget by 0.6–0.9 GB. Guides recommending 14B for a 16 GB card are quoting sticker capacity, not what the compositor leaves you.

At a two-sentence reply cap, 8B and 14B are hard to tell apart by ear anyway.

**VRAM hygiene comes first.** Before anything loads, confirm `nvidia-smi` shows roughly 2.3 GB used. If it shows ~5 GB, the fix is display settings, not closing apps: single display, 2560×1600 @ 60 Hz, HDR off, NVIDIA overlay off. That's worth 3.3 GB; killing every closeable process was worth 107 MiB.

CUDA sysmem fallback is **disabled** on purpose — I want a clean OOM, not a silent 10× slowdown that would poison the latency numbers.

**If we hit OOM, step down in this order** and tell me what you changed and what it cost:

1. `-c 4096` instead of 8192 — saves 0.5–1 GB. Replies are two sentences, so 4K is plenty.
2. Qwen3-TTS **0.6B** instead of 1.7B — saves ~2 GB, voice quality drops. **Ask me first**; the voice is the product.
3. Reduce `-ngl` below 99 — last resort, it directly hurts the latency I'm measuring.

Never re-enable sysmem fallback to make something fit.

## Architecture

Four stages, five models:

`Silero VAD + Smart Turn v3.2 → Whisper large-v3-turbo → llama.cpp (Qwen3-8B) → Qwen3-TTS (voice cloning)`

No digital human, no lip sync in this phase.

## What's already in this repo

- `mods/characters.json` — personas. **Upstream never reads this file.** The persona only takes effect because `run.ps1` injects `system_prompt` via `--init_chat_prompt`. Don't assume copying it anywhere does anything.
- `mods/voice_registry.py` — persona registry plus a switch panel on port 8900. Complete, but not wired into upstream.
- `run.ps1` / `start.ps1` — launchers. Every default has a reason; the reasons are in `notes/build-decisions.md`.
- `llama-swap.yaml` — LLM config. llama-swap on **8090**, llama-server on 8081.
- `measure.py` — latency extraction from the pipeline log.

**Do not download or write a Qwen3-TTS handler.** Upstream integrates Qwen3-TTS natively; `--tts qwen3` is the default. Any instruction to patch three files into `TTS/` is out of date.

## What this is for

I need **numbers I measured myself**, not inherited ones.

### ① Real VRAM usage

Verify with `nvidia-smi` once every model is loaded **and warmed up** — Whisper and TTS allocate lazily, so a reading taken at startup is wrong. Report the total, the split per component if you can get it, and how much headroom remains with a screen recorder running.

### ② End-to-end first-response latency

Build a **repeatable measurement that reads timestamps from logs**, not a stopwatch. `measure.py` already does this — verify it works and extend it if needed. Break it into: VAD silence wait, Whisper transcription, LLM time-to-first-token, TTS first packet, and end-to-end last word → first sound.

Report the **first utterance separately** from the rest. Warmup makes turn one roughly 15× slower on TTS, and averaging them together describes neither.

Log every run to `notes/measurements.md` with the parameters in effect.

### ③ My actual best `--min_silence_ms`

⚠️ **Before tuning this, confirm `--no_enable_live_transcription` is set.** With live transcription on (upstream default), the turn-end rule is `live_transcription_min_silence_ms` and `--min_silence_ms` is silently ignored — you can tune an inert knob for an hour.

Once it's live: start at 1200, walk **down** — 1000, 900, 800, 700 — until she starts interrupting me. Report the smallest working value **and what it costs**: every millisecond is added unconditionally to every turn's end-to-end latency.

## Division of labor

**You do:** environment checks, `git clone`, `pip install`, ModelScope downloads, writing configs, launching services, `curl` verification, reading logs, debugging, VRAM monitoring, `ffmpeg` on the reference audio, measurement scripts.

**I do (you can only instruct me):** recording the reference voice clip, listening and telling you whether it sounds right, deciding audio routing, anything requiring the NVIDIA App GUI.

When we reach one of my steps, **stop and wait for my confirmation.** Don't assume and move on.

## Traps — avoid these upfront

1. **Python 3.10 or 3.11.** Not 3.12+.
2. **No Chinese characters, spaces or `+` in any path.**
3. Download models from **ModelScope**, not HuggingFace. Set `HF_HUB_DISABLE_SYMLINKS=1` for the Whisper pre-fetch or it dies with `WinError 1314`.
4. Reference audio: 5–10 s, mono, 24 kHz, clean. **Tone is cloned along with timbre** — a flat sample gives a flat voice. `--qwen3_tts_ref_text` must match the clip **word for word**; a mismatch raises no error and silently degrades cloning.
5. **Kill NVIDIA Broadcast.** It gates the mic to digital silence (noise floor exactly `0.0000`), Whisper then hallucinates on the silence, and she answers her own invented sentences. It also squats port 8080. Closing the window is not enough — it stays in the tray.
6. **Resolve audio devices by name, never index.** Indices renumber whenever any audio device connects or disconnects.
7. **Run the smoke test** with `--tts facebookMMS` before wiring in Qwen3-TTS. Don't let me skip it. (`--tts melo` no longer exists.)
8. **Don't proceed past the llama-swap step until `curl http://127.0.0.1:8090/v1/models` returns JSON** containing `qwen3-8b-q5`. First model load takes 10–30 s. Then force a real inference and confirm ~120 tok/s — that's the proof the CUDA build has working sm_120 kernels.
9. **Qwen3 thinks by default**, returning empty `content` with everything in `reasoning_content`. Use `--responses_api_disable_thinking` **and** `/no_think` at the end of every system prompt.
10. **The model key `qwen3-8b-q5` must match in three places**: `llama-swap.yaml`, `characters.json` → `llm_model`, and `--model_name`. A mismatch means "transcript appears, no reply" while curl still works.
11. **Persona must cap replies at two sentences / 25 words** and ban markdown, lists, emoji and stage directions. TTS reads them out literally.

Use `pwsh` (PowerShell 7), never `powershell` (5.1) — 5.1 reads `.ps1` as ANSI and mangles non-ASCII.

## Phase 2 — plan for it, don't build it

Later I'm adding a lip-synced digital human (LiveTalking + wav2lip256, ~1.3 GB VRAM). That path does need WSL2.

While building this phase: keep the audio output path clean enough that another consumer can tap it, note where VRAM headroom sits, and **preserve the latency baseline** — the most valuable number for my video is how much latency the digital human adds, and that's unmeasurable without the before-number.

Don't install anything for Phase 2 yet.

## How I want you to work

- **One step at a time.** Report, then wait for my confirmation.
- Before each step: what it does, how long it takes, where it's most likely to fail.
- When a decision is mine, give me the options and their costs. Don't decide for me.

Start by reading `tutorial.md`, verifying my Python and CUDA versions, and giving me a plan tailored to a 16 GB Blackwell card.

---

## What changed from the video version, and why

Compared line by line against [`prompt.md`](prompt.md), which is the prompt shown
on screen.

| Changed | Why |
|---|---|
| **`Qwen3-14B-Q4_K_M` → `Qwen3-8B-Q5_K_M`** | The biggest change. 14B was described in the video prompt as "the recommended 16GB config". It is not: 14.6 GB of models plus a measured 2.3–2.6 GB desktop floor is 16.9–17.2 GB on a 16.3 GB card. **It does not fit** — 14B was never loaded on this machine, so treat that as arithmetic from measured component sizes, not a load test. See the table above. |
| **Removed the three patch files** (`qwen3_tts_handler.py` plus the "3 edits to `s2s_pipeline.py`") | Upstream added native Qwen3-TTS before this build started. `--tts qwen3` is now the default, and the edits target a file that has moved to `src/speech_to_speech/`. Applying them would conflict with working code. |
| **`--tts melo` → `--tts facebookMMS`** for the smoke test | melo was removed from upstream. The step itself is kept — it is still the right thing to do first. |
| **`./tutorial.md (in Chinese)` → the English `tutorial.md` in this repo** | The original was written 2026-07-26; upstream refactored 2026-08-08. Roughly half its commands no longer exist. |
| **`driver >= 550` → an explicit sm_120 check** | A driver version tells you nothing about whether PyTorch has kernels for your card. On Blackwell the real gate is `sm_120` in `torch.cuda.get_arch_list()`, checked **before** downloading 9.7 GB of weights. |
| **Added an explicit llama-swap port (8090)** | The video prompt says "set up `llama-swap.yaml`" without naming a port. The obvious default, 8080, is squatted by NVIDIA Broadcast, which stays resident in the tray after you close its window. |
| **Added trap: `--min_silence_ms` is inert by default** | Upstream enables live transcription, which silently overrides it. It doesn't break anything — it invalidates tuning, which is worse, because you get plausible-looking results from an inert knob. |
| **Added trap: NVIDIA Broadcast gates the mic** | Cost about an hour, and presented as three separate false problems before the real cause surfaced. |
| **Added the "resolve audio devices by name" rule** | Indices renumber on any audio device change. Observed live during this build: shutting Broadcast down moved the default output from index 18 to 20. |
| **Added the model-key-in-three-places rule** | Produces "transcript appears, no reply" while curl still works perfectly. |
| **Added the `--init_chat_prompt` requirement** | `characters.json` alone genuinely does nothing — upstream never reads it. The video prompt assumes placing the file is sufficient. It is not. |
| **Added VRAM hygiene up front** | Display settings freed 3.3 GB; killing every closeable process freed 107 MiB. Doing this first changes what fits. |
| **Added "report first utterance separately"** to the measurement ask | Warmup makes turn one ~15× slower on TTS. Averaged together, the number describes neither. |
| **Kept unchanged** | "STOP after each stage to verify", the `VAD → STT → LLM → TTS` diagnostic chain, "do not skip" on the smoke test, recording your own reference voice, and the re-implement-with-attribution instruction. Those all held up. |
