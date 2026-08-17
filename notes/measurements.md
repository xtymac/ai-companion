# Measurements — Phase 1 (voice only, no digital human)

Machine: RTX 5080, 16303 MiB VRAM, Windows 11 native (no WSL), Python 3.11.9
PyTorch 2.9.1+cu128 (sm_120 verified) · llama.cpp b10331 win-cuda-13.3 · llama-swap v248
CUDA sysmem fallback: **disabled** (clean OOM preferred over a silent 10× slowdown)

---

## This file is the source of truth

Every figure elsewhere is a copy. When a number here changes, the copies do not
follow on their own, and a stale copy reads exactly like a measurement.

**Before correcting any figure, list where it already lives.** Correcting one
site and not the rest turns the correction itself into a new source of drift.
The known copy sites:

| Where | Note |
|---|---|
| `tutorial.md` | Headline table, VRAM-by-stage table, §3 model sizing, §14 summary |
| `notes/stack.md` | Component table, latency table |
| `notes/build-decisions.md` | Rationale for settled trade-offs |
| `prompt-current.md` | Sizing table, changelog rows |
| `prompt.md` | Analysis table only — **the prompt block is verbatim and never edited** |
| `README.md` | Headline latency and total VRAM |
| Published article, video description, pinned comment | Outside this repo, cannot be grepped |

The last row is the dangerous one. A figure that has shipped in a video cannot be
edited afterwards, so a correction has to reach the pinned comment and the
article instead — and the pinned comment is itself easy to copy the original
error into while writing it.

Two errors have already propagated this way: a VRAM figure copied wrong into a
planning doc and inherited downstream, and "14B fits but leaves no room", which
was wrong in four files here plus the video and its own correction draft.
**Take every number from this file, never from a document that quotes it.**

---

## VRAM

### Run 1 — baseline hygiene

| State | Used (MiB) | Free (MiB) |
|---|---|---|
| Session start (browser, background apps, overlay) | 4710 | 11593 |
| After closing some applications | 4221 | 11757 |
| **+ Qwen3-8B-Q5_K_M, `-ngl 99 -c 8192`** | **10916** | **5062** |
| Later, with screen recorder + Broadcast + camera plugin running | 8775 | 7203 |
| After a scripted cleanup pass | 5162 | 10816 |
| After a second targeted pass | **5055** | **10923** |

**LLM net cost: ~6695 MiB (6.5 GiB)** = 5.45 GiB weights + KV cache + CUDA context.

⚠️ Measured at `-c 8192`. The config later moved to `-c 4096`, so this figure is
**not** comparable with later runs — the difference between them is the KV cache
delta itself.

### Run 2 — display settings

Process killing had hit its floor at 5055 MiB. Everything below was achieved
**without touching the configuration under test** — no model, quantization or
context change.

| State | Used (MiB) | Free (MiB) |
|---|---|---|
| Floor after two process-kill passes | 5055 | 10923 |
| After HDR off (refresh + monitor count had not applied yet) | 5721 | 10257 |
| **Single display, 2560×1600 @ 60 Hz** | **2342** | **13635** |

**Display settings alone freed 3379 MiB — over 30× what the second process-kill
pass returned (107 MiB).**

Pixel count went from ~11.1 M to 4.1 M.

> 📌 The fastest way to free VRAM on this build was not closing applications. It
> was turning off a second display and lowering the refresh rate.

**The idle floor could not be pushed below ~2.3 GB.** What remains is `dwm` (the
compositor) plus shell processes and vendor utilities, none safely killable
before a recording session.

### Predicted vs. budget

| Component | Estimate |
|---|---|
| Qwen3-8B-Q5_K_M (`-c 8192`) | 6.5 GiB (measured) |
| Whisper large-v3-turbo fp16 | ~1.6 GiB |
| Qwen3-TTS 1.7B fp16 (torch — GGML unavailable on Windows) | ~3.5 GiB |
| **Total** | **~11.6 GiB** |
| Free after hygiene | 10.7 GiB |

→ **Predicted shortfall of ~0.9 GiB before a screen recorder is even started.**
Resolved with ladder step ① (`-c 4096`).

### Run 3 — full pipeline loaded

Screen recorder active throughout. `-c 4096`, TTS 1.7B fp16 torch backend,
Whisper large-v3-turbo fp16.

| State | Used (MiB) | Free (MiB) |
|---|---|---|
| Idle, single display 2560×1600 @ 60 Hz | 2342 | 13635 |
| **+ screen recorder** | **5408** | 10570 |
| **recorder delta** | **+3066** | |
| + llama-swap + Qwen3-8B-Q5 | 7866 | 8112 |
| **+ Whisper + Qwen3-TTS — everything loaded** | **15598** | **380** |

**Total pipeline cost: ~10190 MiB (9.95 GiB)** on top of the recorder-loaded
baseline.

**The screen recorder cost 3066 MiB, not the 300–800 MiB predicted — off by ~4×.**
It was not the recorder alone: it pulled in a camera-beauty plugin (3 processes)
and NVIDIA Broadcast (2). Both are optional.

> ⚠️ **Superseded by Run 5.** Attributing 3066 MiB to "the recorder" was wrong.
> Re-measured against a purpose-built capture scene, the same recorder costs
> **183–281 MiB**. The 3 GiB was entirely the optional plugins.

**It fit with 380 MiB to spare, and synthesis succeeded at that margin.**
Inference-time activations did fit, contrary to the concern raised beforehand.
This is the tightest the build has run and it did not OOM.

### Run 4 — clean relaunch, no screen recorder

| State | Used (MiB) | Free (MiB) |
|---|---|---|
| Idle after display hygiene | 2473 | 13505 |
| + monitor reconnected (display memory) | 2890 | 13088 |
| + llama-swap + Qwen3-8B-Q5 resident | 8200 | 7778 |
| **Full pipeline, warmed up** | **15593** | **385** |

Consistent with Run 3 to within ~100 MiB.

### Run 5 — recording session

Reopened after a break. Idle floor had regressed from 2342 MiB to **7752 MiB**
with nothing loaded — worse than any earlier run.

The cause was a **virtual monitor created by remote-desktop software**, compositing
a 7680×2950 surface on top of the real 5120×2160 display: 33.7 MP total, against
the 4.1 MP that Run 2 established as workable.

| Action | Freed |
|---|---|
| Kill an idle local inference server | 17 MiB |
| **Stop the remote-desktop service** | **0 MiB** |
| **Disable the virtual monitor's display device** | **4270 MiB** |
| Kill a stale pipeline on the system Python instead of the venv | 1792 MiB |

**Quitting the application freed nothing. Disabling its display device freed
4.2 GiB.** The service and the virtual monitor are independent — the device
survives the service exiting, so "close the app" is not the fix.

Third consecutive result in the same direction: **process hygiene returns tens of
MiB, display topology returns thousands** (107 and 17 MiB, versus 3379 and 4270).

Disabling a display device needs an elevated shell. So does changing a service's
start type — and a suppressed error on that call fails *silently*, which is worth
knowing before you trust a script that claims to have done it.

#### The 3066 MiB in Run 3 was not the recorder

Re-measured with a capture scene built for this purpose:

| Scene | Recording cost |
|---|---|
| Original — 3 camera-beauty sources (pull 3 plugin processes + NVIDIA Broadcast ×2) | 3066 MiB |
| Purpose-built — display capture + 2 audio captures, 3840×2160 @ 60 canvas | 689 MiB |
| **Same, 2560×1600 @ 30 canvas** | **183–281 MiB** |

**The recorder itself costs ~50 MiB idle.** The 3 GiB was the beauty plugin and
the NVIDIA Broadcast SDK it loads — and both are instantiated by *sources in the
scene*, not by the plugin being installed. A "safe mode" that disables
third-party plugins does not help; only a scene without those sources does. The
plugins directory was empty the entire time.

Verified end-to-end at a **300 MiB free low-water mark** across 78 samples, no
OOM, 40 s clip, 2560×1600 H.264 plus two AAC tracks.

#### Speakers plus a single audio track produce comb filtering

Recording both audio paths into one track sums two correlated copies of her
voice: the clean one from desktop audio, and the one the microphone picks up
from the speakers a few milliseconds later. The result sounds hollow.

**Muting the mic during playback does not prevent this.** That setting applies to
the pipeline's own VAD, so she does not trigger herself; the recorder captures
the same endpoint independently and is unaffected.

The fix is track separation — her voice on track 1, the microphone on track 2.
Verified with per-track silence detection over a 40 s clip: track 1 is active
only during her three replies and is **silent through both stretches of user
speech**. The bleed stays on track 2, where it can be ducked in post.

#### A muted microphone presents as a language-model bug

Reported symptom: every input, however different, drew the same reply.

The actual chain:

```
microphone mute tapped
  -> endpoint returns digital silence (peak −90.3 dBFS = one 16-bit LSB)
  -> VAD discards 52% of segments; survivors carry no signal
  -> Whisper hallucinates fluent, plausible, entirely invented sentences
  -> the 8B latches onto its own previous output and repeats it verbatim
```

Only the last link is visible in the transcript, and it is the only link that is
not the cause.

What resolved it: measuring the **audio endpoint the pipeline actually reads**,
resolved by name, from a separate process — `mic-level.py` in this repository.
Two independent readers both seeing silence ruled out device contention and
proved the source was dead.

| | Muted | After unmuting |
|---|---|---|
| Peak | −90.3 dBFS | −2.4 dBFS |
| Noise floor | −96.9 dBFS | −89.4 dBFS |
| **SNR** | **0.5 dB** | **71.3 dB** |
| VAD `active`, mean | 668 ms (threshold 500) | 2830 ms |

A real room with a condenser microphone at working gain sits around −60 to
−70 dBFS when silent. **−96.9 dBFS is the 16-bit quantization floor**, which no
room produces. That one number separates "gain too low" from "signal is dead",
and the two need opposite fixes.

Clearing the repetition needs a pipeline restart. The poisoned history lives in
the model's context, so fixing the microphone alone does not stop it.

> 📌 The recorder's level meter looked normal throughout. It shows a *post-fader
> copy* of the same endpoint, so it says nothing about what the pipeline
> receives — and once you have touched that fader, it is actively misleading.
> Measure the endpoint, not the meter.

**Do not ask the model whether your microphone is too quiet.** It never receives
audio, only Whisper's text, so it has no way to know and will simply improvise an
answer in character. The evidence is transcription accuracy: if Whisper returns
your words verbatim, the level is fine regardless of what she says about it.

Target: **peak −18 to −3 dBFS, SNR ≥ 20 dB.**

---

## Latency

### LLM only (via llama-swap)

Cold start, `qwen3-8b-q5`, `-ngl 99`:

| Metric | Value |
|---|---|
| Cold load + inference, wall clock | 3.7 s |
| Prompt eval | 376.0 tok/s (9 tokens, 23.9 ms) |
| Generation | **125.9 tok/s** (40 tokens, 317.8 ms) |

A second measurement on a colder cache gave **116.4 tok/s** generation with
51.0 tok/s prompt eval — same order, and either figure confirms real GPU offload.

**~120 tok/s on an 8B Q5 is impossible on CPU.** This is the practical proof that
llama.cpp's cuda-13.3 build has working sm_120 kernels.

⚠️ These runs returned `content: ""` with all output in `reasoning_content`
(Qwen3 thinking mode). Mitigated with `--responses_api_disable_thinking` **and**
`/no_think` in every `system_prompt`. Latency figures taken before that fix are
not comparable.

### End-to-end

| Metric | Measured |
|---|---|
| **End-to-end** (last word → first sound) | **median 0.70 s**, min 0.60 s |
| LLM response | 0.19 s median |
| TTS first packet, warm | **0.24 s** |
| TTS first packet, cold | **3.49 s** |
| TTS realtime factor | 3.0–3.35× |
| Cold start to ready | ~37–40 s |

The pipeline logs the headline metric itself:

```
Last speech detected to first speech out: 0.698s (turn=turn_3 rev=0)
```

**Cold-to-warm TTS ratio is ~15×.** Judge nothing from the first utterance.

A separate cold TTS warmup was observed at **25.30 s (voice_clone)** during the
CUDA-graph capture path on first load — that is model preparation, not per-turn
cost, and it happens before `session.updated`.

---

## Outstanding

### The real `--min_silence_ms` threshold

**Not yet done.** Everything measured before trap 1 was fixed measured nothing,
because the parameter was inert.

Method now that it works:

1. Confirm 1200 stops the interruptions
2. Walk **down** — 1000, 900, 800, 700 — until she interrupts again
3. Report the smallest working value **and what it costs**: every millisecond is
   added unconditionally to every turn's end-to-end latency

The threshold is the interesting number, not a safely large setting.

---

## Config in effect

- **LLM:** `Qwen3-8B-Q5_K_M.gguf`, `-ngl 99`, `-c 4096`, `-fa on`, key `qwen3-8b-q5`
- **STT:** `whisper` / `openai/whisper-large-v3-turbo`, `--language en`
- **TTS:** `qwen3`, `Qwen3-TTS-12Hz-1.7B-Base`, torch backend, fp16
- **Reference audio:** 7.81 s, mono, 24 kHz, pcm_s16le, mean −15.0 dB / max −1.2 dB
  (no clipping). Synthetic in origin, so a synthetic voice was being cloned.
- **VAD:** `--thresh 0.4 --min_speech_ms 500 --min_silence_ms 1200`,
  `--no_enable_live_transcription`

⚠️ Baselines taken before the persona was injected via `--init_chat_prompt` form
a **separate batch** — reply length affects end-to-end timing, so they are not
comparable with later runs.
