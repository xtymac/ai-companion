# Build decisions and environment facts

> Every fact here was measured on the reference machine during the build
> (2026-08-09 to 2026-08-14), and every decision records what it cost.
> Where this disagrees with any older tutorial, this document is what was
> actually observed.

---

## 1. Upstream refactored; older tutorial steps are void

Cloned HEAD was `speech-to-speech` v0.2.12 (2026-08-08).

| Older tutorials assume | Reality |
|---|---|
| `s2s_pipeline.py` at repo root | `src/speech_to_speech/s2s_pipeline.py`, packaged, entry `cli.py` |
| `requirements.txt` | does not exist — `pyproject.toml` + optional-dependencies |
| `TTS/` at root | `src/speech_to_speech/TTS/` |
| `--tts melo` | **melo removed.** Available: `chatTTS` / `facebookMMS` / `pocket` / `kokoro` / `qwen3` |
| `--llm open_api` | does not exist — `--llm_backend chat-completions` |
| `--open_api_base_url` | `--responses_api_base_url` |
| `--open_api_api_key` | `--responses_api_api_key` |
| `--open_api_model_name` | **`--model_name`** |
| `--mode local` | `local` is a subcommand |
| "three patch files needed for Qwen3-TTS" | **false now** — upstream supports `--tts qwen3` natively, and it is the default |

### Disposition of the integration files

| File | Kept? | Why |
|---|---|---|
| `qwen3_tts_handler.py` | **dropped** | Upstream has its own native implementation |
| `voice_registry.py` | kept, rewritten | Upstream still has no hot-swap panel |
| `characters.json` | kept, rewritten | Same, plus it is now actually loaded by `run.ps1` |

---

## 2. GGML quantization is unavailable on Windows

**Conclusion: `--qwen3_tts_backend ggml` cannot work on native Windows. TTS is
torch + fp16 only.**

Evidence:

1. Upstream's `pyproject.toml` excludes the extra on Windows deliberately:
   ```
   faster-qwen3-tts[ggml]>=0.3.2; platform_system != 'Darwin' and platform_system != 'Windows'
   faster-qwen3-tts>=0.3.2;       platform_system == 'Windows'     <- this branch
   ```
2. The `[ggml]` extra needs `qwentts-cpp-python`, which on PyPI ships only
   `manylinux_2_39_x86_64` and `manylinux_2_39_aarch64` wheels. No `win_amd64`.
3. Confirmed locally: `importlib.util.find_spec("qwentts_cpp")` → `False`.

**Effect:** both `Q8_0` and `Q4_K_M` are unavailable, so TTS sits at fp16
(~3.5 GB) with no quantization step available on the VRAM ladder.

**Rejected alternatives:** building qwentts.cpp from source (needs cmake plus
CUDA Toolkit 13.x with sm_120 build flags, 1–3 hours, no guarantee), and WSL2
(explicitly out of scope for Phase 1).

---

## 3. The desktop consumes ~5 GB before any model loads

After two rounds of closing every closeable application, **5055 MiB of 16303 MiB
was still in use** — leaving 10923 MiB.

**On a 16 GB card, the desktop takes roughly 31% before a single model loads.**

The occupants cannot be killed: `dwm` (the compositor itself, and the dominant
consumer), `explorer` / `ShellHost` / `SearchHost` / `StartMenuExperienceHost` /
`ShellExperienceHost` / `TextInputHost`, `WindowsTerminal`, `WUDFHost`, plus
motherboard vendor utilities.

A second targeted pass (WebView2 ×2, NVIDIA Overlay ×2, SystemSettings,
ApplicationFrameHost) **freed only 107 MiB** — proving the floor is dominated by
`dwm`, not by scattered applications.

⚠️ `msedgewebview2` and `NVIDIA Overlay` **respawn automatically** after being
killed. To remove the overlay you must disable it in the NVIDIA App, not kill the
process.

**What actually worked** — all of it display settings, none of it touching the
configuration under test:

| State | Used | Free |
|---|---|---|
| Floor after two process-kill passes | 5055 MiB | 10923 MiB |
| HDR off (refresh + monitor count did not apply yet) | 5721 MiB | 10257 MiB |
| **Single display, 2560×1600 @ 60 Hz** | **2342 MiB** | **13635 MiB** |

**3379 MiB freed by display settings — over 30× what the process-kill pass
returned.**

Pixel count fell from ~11.1 M (5120×2160 physical plus an 11.8 M virtual monitor
composited on top) to 4.1 M. 1600 rather than 1080 was chosen to preserve
headroom for a 9:16 vertical crop.

> Note: `Win32_VideoController` still reported the old mode afterwards — stale
> WMI cache. Verified via `[System.Windows.Forms.Screen]::AllScreens` and by the
> VRAM drop itself.

---

## 4. Smart Turn v3.2 changes how turn-taking must be tuned

First successful run surfaced this in the log:

```
Loaded Smart Turn v3.2 from .../smart-turn-v3.2-cpu.onnx
  using CPUExecutionProvider (threshold=0.50)
Smart Turn: complete (p=0.973, 54.5ms); using 800ms speculative reopen grace
```

**No older tutorial mentions this model.** Upstream now supplements the crude
silence threshold with **learned turn detection**, including an **800 ms
speculative reopen**: it decides you are finished, starts processing, and if you
resume within 800 ms it cancels and merges the segments.

Related parameters in `vad_arguments.py`: `smart_turn`, `smart_turn_threshold`,
`smart_turn_max_wait_ms`, `smart_turn_incomplete_delay_ms`,
`speculative_reopen_ms`, `unanswered_reopen_ms`, `short_segment_merge_ms`.

**Effect:** `--min_silence_ms` is no longer the only thing deciding when she
thinks you are done, and may not even be the main one. Sweeping it without
controlling Smart Turn produces a curve that is two mechanisms superimposed, and
is not interpretable.

Suggested method: disable Smart Turn, sweep `min_silence_ms` alone, then re-enable
it and re-run the same values. The difference between the curves is what learned
turn detection is worth.

⚠️ Smart Turn knobs were tried at 0.99 / 1500 / 5000 and **had no visible effect
while trap 1 was still active** — retune them only after live transcription is
off and `--min_silence_ms` is confirmed working.

---

## 5. First full run: three real problems

Full pipeline up, `ASSISTANT: <audio done>` confirming synthesis. VRAM
**15598 MiB used / 380 MiB free**.

| # | Symptom | Root cause | Fix |
|---|---|---|---|
| ① | A dozen `TTS generation cancelled (interruption)` | Speaker output re-entering the mic | Headphones, or mute the mic during playback |
| ② | `IndexError: index 1 is out of bounds` ×2, non-fatal, STT thread recovered | **Upstream bug**: `whisper_stt_handler.py:120` reads `pred_ids[0, 1]` unguarded. A very short segment (192 ms) produces one token, so index 1 is out of range | Raise `--min_speech_ms` 300 → 500. No code change |
| ③ | Replies in generic assistant voice, over 25 words | **`characters.json` was never loaded by the main program.** Upstream's default system prompt was in effect | Inject via `--init_chat_prompt` |

⚠️ ③ means that until the injection was added, **every constraint in
`system_prompt` — two sentences, 25 words, no markdown, `/no_think` — was
inert.** Reply length was therefore uncontrolled, which also makes any
end-to-end latency measured before that point non-comparable to later ones.

---

## 6. The audio investigation: root cause was NVIDIA Broadcast

**Symptoms:** her voice sounded broken up; she answered questions never asked;
she repeated herself.

**Root cause: NVIDIA Broadcast held the microphone exclusively and gated it to
digital silence.**

| State | Level |
|---|---|
| Broadcast running | peak 0.0045 / rms 0.00048 / **−66 dBFS**, long stretches reading exactly **0.0000** |
| Broadcast killed | peak 0.2204 / active rms 0.03384 / **−29.4 dBFS** |

About 36×. **The decisive tell is the noise floor of exactly `0.0000`** — a
genuinely quiet mic still picks up continuous room noise. Only gating produces
absolute digital silence.

**Three false leads it produced**, each of which sent the investigation sideways:

1. **"The microphone is broken."** The Windows endpoint showed 90.1% and unmuted.
   The problem was upstream of Windows.
2. **"Echo cancellation is working — 26.3 dB of suppression!"** A dead input
   measures beautifully. **An AEC test needs a live-speech control group**, or
   you cannot distinguish suppression from receiving nothing.
3. **"She is talking to herself."** Whisper **hallucinated** on the silence,
   producing generic phrases like "You can ask" / "What question are you", and
   she answered those. **This was not echo.**

**Methodological lesson:** `TTS generation cancelled` dropping to zero does
**not** mean echo is solved — it only means she was not interrupted. The correct
test is whether **her own sentences appear as `USER:` in the log**. That signal
was visible the entire time while the wrong metric was being used for acceptance.

**Secondary findings:**

- Broadcast squats **port 8080**, which is why llama-swap moved to 8090.
- Broadcast does not exit when its window closes; it stays in the tray.
- **Device indices drift.** Disconnecting a Bluetooth headset moved the output
  device from 20 to 21; starting Broadcast moved it again. Observed later:
  shutting Broadcast down moved the default output from 18 to 20. Devices are now
  resolved by **name substring**.
- `Start-Process -ArgumentList` re-splits on whitespace, so a multi-word device
  name becomes several arguments. Pass a single word, or use the call operator.
- Ruled out as causes (all measured healthy): the output device itself (0
  underruns at both 16k and 48k), offline synthesis (no internal gaps),
  24k→16k resampling, `local_audio_chunk_size` (1024 vs 4096 identical), and
  generation speed (RTF 3.2–3.35, TTFA 0.23 s).

---

## 7. The recording tap

`_stream()` in `TTS/qwen3_tts_handler.py` has an **additive** tap: it accumulates
the int16 blocks the pipeline already yields and writes
`voices/recordings/reply_<timestamp>.wav` **after the final yield**.

- Writing happens after all yields → **adds no audio output latency**
- Wrapped in try/except → a failed recording warns, never interrupts the
  conversation
- Controlled by `S2S_TAP_DIR`, **off by default** — a run without `-Record`
  executes the pre-modification code path exactly, so the latency baseline is
  uncontaminated
- Output is raw int16 PCM at 16 kHz — no Bluetooth, no screen recorder, no
  re-encoding

This is also the **Phase 2 attachment point**, now demonstrated not to affect
main-chain timing.

---

## 8. The OOM ladder

Revised after quantization turned out to be unavailable:

| Step | Action | Saves | Cost | Confirm first? |
|---|---|---|---|---|
| ① | `-c 4096` instead of 8192 | 0.5–1 GB | Almost none — replies are two sentences | Applied proactively, not a downgrade |
| ② | Qwen3-TTS 1.7B → 0.6B | ~2 GB | **Audible quality drop** | **Yes, always ask** |
| ③ | `-ngl` below 99 | varies | Directly harms the latency being measured | Last resort |

- ② is deliberately **not** an automatic downgrade. Voice quality is the point of
  the build; it must not be swapped out silently.
- **Never re-enable CUDA sysmem fallback.** A clean OOM is preferable to a silent
  10× slowdown that would corrupt every latency number.

---

## 9. Other settled trade-offs

- **LLM fixed at Qwen3-8B-Q5_K_M**, and not reverted to 14B regardless of spare
  VRAM. Not a headroom preference — **14B does not fit.** 14.6 GB of models plus
  the measured 2.3–2.6 GB desktop floor is 16.9–17.2 GB on a 16.3 GB card. The
  spare VRAM 8B leaves is then genuinely useful for screen recording and Phase 2,
  but that is a consequence of the choice, not the reason for it.
- **TTS uses `-Base`, not upstream's `-CustomVoice` default** — the workflow is
  cloning from a recorded reference, and only `-Base` clones.
- **PyTorch 2.9.1+cu128**, not cu130 / torch 2.13. CUDA 12.8 is Blackwell's first
  supported version and has the widest ecosystem compatibility; 2.13 is new
  enough to conflict with the project's dependency ranges. Verified: `arch_list`
  contains `sm_120`, capability `(12, 0)`, matmul passes.
- **llama.cpp `b10331-bin-win-cuda-13.3-x64`**, not `cuda-12.4` — the 12.4
  toolkit has no sm_120 kernels and fails on Blackwell. The `cudart` archive
  avoids installing the full CUDA Toolkit.
- **The model key must match in three places**, standardised on `qwen3-8b-q5`:
  `llama-swap.yaml`, `characters.json` → `llm_model`, and `--model_name`.

---

## 10. Qwen3 thinking mode must be disabled

The first curl verification returned:

```json
"message": {"content": "", "reasoning_content": "..."}
```

**`content` empty, all output in `reasoning_content`.** Qwen3 enables thinking by
default. For this pipeline that is fatal in two ways:

- TTS receives an empty string and produces no sound — which presents exactly
  like "there is reply text but no audio", despite a completely different cause.
- Even with output, the reasoning chain inflates time-to-first-token enough to
  invalidate the latency baseline.

Fixed with `--responses_api_disable_thinking` plus `/no_think` at the end of
every `system_prompt`.

⚠️ Note that a raw curl **still** shows this behaviour, because the flag is
passed by the pipeline, not by curl. That is expected, not a regression.

---

## 11. Known and deliberately unfixed

**Persona hot-swap is not wired.** `voice_registry.py` exposes the current
prompt, reference audio and model key, but upstream has no hook that consults
them, so switching personas means restarting with `-Character`.

Deferred deliberately: wiring it means modifying the LLM handler, which carries
two risks — the pipeline may need re-stabilising, and latency before and after
would not be comparable. The baseline is the one irreplaceable output of this
phase, since Phase 2's entire value proposition ("how much latency does the
digital human add?") is measured against it.

⚠️ Baselines taken before the persona was injected are marked as a separate
batch in `measurements.md`. Reply length affects end-to-end timing, so they are
not comparable across that change.
