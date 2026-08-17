# Building a fully local real-time voice AI on Windows

A four-stage speech-to-speech pipeline that runs entirely on your own machine.
No API key, no account, no network calls once the weights are downloaded.

**Measured end-to-end latency on the reference build: median 0.70 s** from your
last word to her first sound.

---

## What this document is

This is an independently written English tutorial based on a build that works
**as of 2026-08-14**. It exists because the Chinese tutorial that inspired this
project (by 零度解說 — see ATTRIBUTION in the README) was written on
2026-07-26, and upstream `speech-to-speech` was refactored on **2026-08-08**.
Roughly half the commands in the original no longer exist.

That is not a criticism of the original — it was correct when written, and it is
the reason this build happened at all. It is a warning that you cannot follow it
verbatim today, and a note that **every number in this document was measured on
the hardware below**, not inherited.

Where this document and any older tutorial disagree, prefer this one, then prefer
`--help` and the actual source in `src/` over both.

---

## 1. Hardware and software requirements

The reference machine:

| | |
|---|---|
| GPU | **RTX 5080, 16 GB** (Blackwell, sm_120) |
| RAM | 61.6 GB (16 GB is the realistic floor) |
| OS | Windows 11, **native — no WSL** |
| Python | **3.11.9** (3.10 or 3.11; **not** 3.12+, dependencies are not ported) |
| Driver | CUDA UMD 13.3 |

### Disk

| Item | Size |
|---|---|
| Model weights | 9.7 GB |
| `.venv` (PyTorch + CUDA wheels dominate) | 7.8 GB |
| llama.cpp binaries + CUDA runtime | 672 MB |
| Project and repo | ~20 MB |
| **Total on your chosen drive** | **~19 GB** |
| HuggingFace cache on `C:` (Whisper) | **~1.6 GB** |

That last row is not relocatable without setting `HF_HOME`. Budget for it.

### Will 16 GB actually do this?

Yes, but with less margin than the spec sheet suggests, and the reason is worth
internalising before you start:

**The Windows desktop consumes ~5 GB of a 16 GB card before you load anything.**
On the reference machine, with every closeable application shut, 5055 MiB was in
use and only 10923 MiB was free. The occupant is `dwm` — the compositor itself —
plus `explorer` and shell processes. You cannot kill them.

Section 2 gets 3.3 GB of that back, and it is the highest-leverage step in the
entire build.

### Prerequisites to verify first

```powershell
py -0p              # must list 3.10 or 3.11
git --version
ffmpeg -version
nvidia-smi
```

`cmake` is **not** needed — we use prebuilt llama.cpp binaries.

Two path rules, both of which have cost people entire evenings:

- **No Chinese characters, spaces, or `+` anywhere in the install path.** Use
  something like `D:\ai\s2s`. This document assumes that path throughout.
- There is usually a **Microsoft Store `python.exe` stub** on `PATH`. Always
  create the venv with the **absolute path** to the real Python 3.11.

---

## 2. Free VRAM before you do anything else

Do this first. It is pure display settings, it takes two minutes, and it is worth
more than any optimisation later in this document.

1. **Disconnect all but one monitor.** Include virtual displays — a remote-desktop
   virtual monitor was composited on top of the real panel on the reference
   machine and cost over a gigabyte by itself.
2. **Set 2560×1600 @ 60 Hz**, down from 5120×2160 @ 165 Hz. Choosing 1600 rather
   than 1080 leaves headroom for a 9:16 vertical crop later.
3. **HDR off.**
4. **NVIDIA App → disable the in-game overlay.** Killing `NVIDIA Overlay.exe`
   does not work; the NVIDIA App respawns it.
5. **Kill NVIDIA Broadcast** if present. See trap 2 — this one is not optional.

Measured:

| State | Used | Free |
|---|---|---|
| Two displays, 165 Hz, all apps closed | 5055 MiB | 10923 MiB |
| **Single display, 2560×1600 @ 60 Hz** | **2342 MiB** | **13635 MiB** |

**Display settings alone freed 3379 MiB.** For comparison, a second pass killing
every closeable process returned **107 MiB** — a 30× difference.

The fastest way to free VRAM was not closing applications.

---

## 3. The pipeline: four stages, five models

```
You speak
  │
  ▼
① VAD    Silero VAD v5 (CPU)  +  Smart Turn v3.2 (ONNX, CPU)      ~0 VRAM
  │      decides whether you have finished talking
  ▼
② STT    Whisper large-v3-turbo (fp16, CUDA)                      ~1.6 GB
  │      speech -> text
  ▼
③ LLM    llama.cpp b10331 (cuda-13.3)                             ~6.5 GB
  │      Qwen3-8B-Q5_K_M.gguf, -ngl 99 -c 4096
  │      behind llama-swap on :8090, OpenAI-compatible
  ▼
④ TTS    Qwen3-TTS-12Hz-1.7B-Base (fp16, CUDA)                    ~3.5 GB
  │      text -> speech, cloning your reference voice
  ▼
You hear (16 kHz int16 mono)
                                            full pipeline: ~15.5 GB
```

Five models, four stages: VAD is two models (Silero plus Smart Turn), and both
run on CPU, so they cost no VRAM.

**Smart Turn v3.2 deserves a mention** because no older tutorial covers it.
Upstream now uses learned turn detection with an 800 ms *speculative reopen*: it
decides you are done, starts processing, and if you resume within 800 ms it
cancels and merges the segments. It runs alongside the silence threshold rather
than replacing it, which matters in section 11.

### Why Qwen3-8B-Q5, not 14B-Q4

Older advice recommends 14B Q4 for 16 GB cards. Measured, on this build, that is
wrong:

| | 14B Q4 | 8B Q5 |
|---|---|---|
| LLM weights | 8.5 GB | 5.7 GB |
| Whisper + TTS + CUDA context | ~6.1 GB | ~6.1 GB |
| Subtotal | 14.6 GB | 11.8 GB |
| + desktop baseline, measured (§2) | +2.3–2.6 GB | +2.3–2.6 GB |
| On a 16.3 GB card | **16.9–17.2 GB — does not fit** | ~14.1–14.4 GB |

**14B does not actually fit.** The card is 16.3 GB, and Windows is holding
2.3–2.6 GB before a single model loads — that is the measured idle floor from §2,
after display hygiene, and it could not be pushed lower. 14.6 GB of models on top
of it is over budget by 0.6–0.9 GB.

Guides that recommend 14B for a 16 GB card are quoting the sticker capacity, not
what is left after the compositor has taken its share.

The measured route agrees and is harsher: the 8B stack came in at **15593 MiB**
loaded and warmed, with no screen recorder running. 14B Q4's weights are 2.8 GB
heavier, which puts the same stack around 18.4 GB — roughly 2 GB past the card.

And at a two-sentence reply cap, 8B and 14B are hard to tell apart by ear.

Measured full-pipeline usage came out at **~15.5 GB with 380–385 MiB free**, and
synthesis succeeded at that margin.

**CUDA sysmem fallback stays disabled.** A clean OOM is wanted. A silent 10×
slowdown would poison every latency number in this document.

### If you run short of VRAM

1. `-c 4096` instead of 8192 — saves 0.5–1 GB. **Already applied** in this
   repo's `llama-swap.yaml`. Replies are two sentences; 4K was always plenty.
2. Qwen3-TTS **0.6B** instead of 1.7B — saves ~2 GB, and voice quality drops.
   Decide deliberately; the voice is the product.
3. Reduce `-ngl` below 99 — last resort. It directly harms the latency you are
   measuring.

Never re-enable sysmem fallback to make something fit.

---

## 4. Environment (~25 min, ~3 GB)

### 4.1 Create the venv

```powershell
& "C:\Path\To\Python311\python.exe" -m venv D:\ai\s2s\.venv
& D:\ai\s2s\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
```

Verify `sys.prefix` is `D:\ai\s2s\.venv`. Use the absolute
`.venv\Scripts\python.exe` for every command from here on — never rely on
`activate`.

### 4.2 PyTorch for Blackwell, before the project

Install this **first and separately**. The point is to fail cheaply: if sm_120
support is missing you find out now, not after 9.7 GB of downloads.

```powershell
& D:\ai\s2s\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchaudio==2.9.1 `
    --index-url https://download.pytorch.org/whl/cu128
```

**Why cu128 / 2.9.1:** CUDA 12.8 is Blackwell's first supported version. cu130
with torch 2.13 also has sm_120 but is too new for the project's dependency
ranges. Skip `torchvision` — unused, saves ~1 GB.

### 4.3 The gate — verify sm_120 before downloading any weights

```powershell
& D:\ai\s2s\.venv\Scripts\python.exe -c @'
import torch
print("torch:", torch.__version__, "| cuda:", torch.version.cuda)
arch = torch.cuda.get_arch_list()
print("arch_list:", arch)
print("sm_120 present:", "sm_120" in arch)
print("capability:", torch.cuda.get_device_capability(0))
x = torch.randn(1000, 1000, device="cuda") @ torch.randn(1000, 1000, device="cuda")
torch.cuda.synchronize()
print("matmul ok:", float(x.sum()))
'@
```

Known-good output:

```
torch: 2.9.1+cu128 | cuda: 12.8
arch_list: ['sm_70','sm_75','sm_80','sm_86','sm_90','sm_100','sm_120']
sm_120 present: True
capability: (12, 0)
matmul ok: -61487.96875
```

**If `sm_120` is missing, or you get `no kernel image is available for execution
on the device` — stop here.** Do not proceed to downloads. Install a CUDA 12.8+
build first.

A `Failed to initialize NumPy` warning at this point is harmless; numpy arrives
in the next step.

> On a pre-Blackwell card (30-series, 40-series) this gate is less critical — but
> run it anyway. It costs five seconds and it is the difference between a
> five-minute fix and a two-hour one.

### 4.4 Clone and install the project

```powershell
cd D:\ai\s2s
git clone --depth 1 https://github.com/huggingface/speech-to-speech
cd speech-to-speech
& D:\ai\s2s\.venv\Scripts\python.exe -m pip install -e .
& D:\ai\s2s\.venv\Scripts\python.exe -m pip install modelscope pycaw comtypes
```

**Do not clone `QwenLM/Qwen3-TTS`.** Older tutorials tell you to; it is not used.
Upstream integrates Qwen3-TTS natively through the `faster-qwen3-tts` package,
which `pip install -e .` brings in automatically.

### 4.5 Re-run the gate

Numpy and 60+ packages just landed, and `torch>=2.4.0` is the declared floor, so
2.9.1 should not have been replaced. Confirm it anyway — re-run 4.3. Five
seconds, and it catches a silent torch downgrade that would otherwise surface as
a baffling CUDA error much later.

---

## 5. llama.cpp binaries (~5 min, ~525 MB)

These are not pip packages. Older tutorials call `./llama-server` as though it
already exists.

```powershell
$dl = "D:\ai\s2s\dl"; New-Item -ItemType Directory -Force -Path $dl | Out-Null
curl.exe -sL -o "$dl\llama.zip"      https://github.com/ggml-org/llama.cpp/releases/download/b10331/llama-b10331-bin-win-cuda-13.3-x64.zip
curl.exe -sL -o "$dl\cudart.zip"     https://github.com/ggml-org/llama.cpp/releases/download/b10331/cudart-llama-bin-win-cuda-13.3-x64.zip
curl.exe -sL -o "$dl\swap.zip"       https://github.com/mostlygeek/llama-swap/releases/download/v248/llama-swap_248_windows_amd64.zip

Expand-Archive "$dl\llama.zip"  -DestinationPath D:\ai\s2s\llama -Force
Expand-Archive "$dl\cudart.zip" -DestinationPath D:\ai\s2s\llama -Force
Expand-Archive "$dl\swap.zip"   -DestinationPath "$dl\swap" -Force
Copy-Item "$dl\swap\llama-swap.exe" D:\ai\s2s\ -Force
Remove-Item -Recurse -Force $dl
```

**Pick `cuda-13.3`, never `cuda-12.4`.** The 12.4 toolkit has no sm_120 kernels
and fails on Blackwell with `no kernel image is available`. The `cudart` archive
supplies the CUDA runtime DLLs so you do not need the CUDA Toolkit installed.

Verify:

```powershell
& D:\ai\s2s\llama\llama-server.exe --version        # version: 10331 (7ba604f1c)
& D:\ai\s2s\llama\llama-server.exe --list-devices   # CUDA0: NVIDIA GeForce RTX 5080 (16302 MiB)
& D:\ai\s2s\llama-swap.exe --version                # v248
```

`--list-devices` recognising your GPU proves the CUDA backend loads. It does
**not** prove sm_120 kernels are compiled in — the real proof is throughput in
section 8.

---

## 6. Model weights (~50 min, 9.7 GB)

From **ModelScope**, which is materially faster than HuggingFace for these:

```powershell
$ms = "D:\ai\s2s\.venv\Scripts\modelscope.exe"
& $ms download --model Qwen/Qwen3-8B-GGUF Qwen3-8B-Q5_K_M.gguf --local_dir D:\ai\s2s\models
& $ms download --model Qwen/Qwen3-TTS-12Hz-1.7B-Base --local_dir D:\ai\s2s\models\qwen3-tts
```

Pre-fetch Whisper so it does not download mid-conversation:

```powershell
$env:HF_HUB_DISABLE_SYMLINKS = "1"
& D:\ai\s2s\.venv\Scripts\python.exe -c @'
from huggingface_hub import snapshot_download
print(snapshot_download("openai/whisper-large-v3-turbo",
      allow_patterns=["*.json","*.txt","*.safetensors","*.model"]))
'@
```

**`HF_HUB_DISABLE_SYMLINKS=1` is mandatory on Windows.** Without it the download
dies with `OSError: [WinError 1314] A required privilege is not held by the
client` — the HF cache tries to create symlinks, which a non-elevated Windows
account cannot do. `start.ps1` sets this for the same reason.

Expected:

| File | Size |
|---|---|
| `models\Qwen3-8B-Q5_K_M.gguf` | 5.45 GiB |
| `models\qwen3-tts\model.safetensors` | 3.59 GiB |
| `models\qwen3-tts\speech_tokenizer\model.safetensors` | 0.64 GiB |
| Whisper (in the HF cache) | 1.51 GiB |

Confirm no `*.incomplete` files remain.

**Why the `-Base` variant:** Qwen3-TTS ships three. `-Base` clones a voice from
a reference sample — **this is the one you want**. `-CustomVoice` (upstream's
default) offers preset voices. `-VoiceDesign` builds a voice from a text
description. Voice cloning requires `-Base`.

**On Windows the TTS runs fp16, unquantized.** The GGML backend needs
`qwentts-cpp-python`, which publishes **manylinux wheels only**; upstream's
`pyproject.toml` deliberately excludes the `[ggml]` extra on Windows.
`--qwen3_tts_ggml_quantization` does nothing here.

---

## 7. Reference audio — your part

**Requirements:** 5–10 s, mono, 24 kHz, clean voice, no music, no reverb.

**Tone is cloned along with timbre.** A flat sample produces a flat voice
forever.

```powershell
ffmpeg -y -i raw.mp3 -ac 1 -ar 24000 -c:a pcm_s16le D:\ai\s2s\ai-companion\voices\reference.wav
```

Then write `voices\reference.txt` containing **word for word** what the clip
says. `run.ps1` reads that file and passes it as `--qwen3_tts_ref_text`. A
mismatch raises no error and silently degrades cloning — and upstream's default
value is an unrelated English paragraph, so leaving it unset is always wrong.

Full details, verification commands, known-good levels, and the consent rules are
in [`voices/README.md`](voices/README.md).

> **Never clone a real person's voice without their explicit consent.** Use your
> own voice, or a synthetic one.

---

## 8. Start the LLM server and prove sm_120 works

`llama-swap.yaml` is in this repo. **Edit the two paths inside it** if you did
not install to `D:\ai\s2s`.

```powershell
Start-Process D:\ai\s2s\llama-swap.exe -ArgumentList `
  '--config','D:\ai\s2s\ai-companion\llama-swap.yaml','--listen','127.0.0.1:8090' `
  -WindowStyle Hidden

curl.exe -s http://127.0.0.1:8090/v1/models
```

**Do not continue until this returns JSON containing `qwen3-8b-q5`.** An HTML
404 means something else owns the port.

Then force a real inference:

```powershell
'{"model":"qwen3-8b-q5","messages":[{"role":"user","content":"hello"}],"max_tokens":40}' |
  Set-Content -Path "$env:TEMP\body.json" -Encoding ascii
curl.exe -s http://127.0.0.1:8090/v1/chat/completions `
  -H "Content-Type: application/json" -d "@$env:TEMP\body.json"
```

Known-good: ~3.7 s cold, and in `timings`:

```
prompt_per_second     376.0
predicted_per_second  125.9   <- this is the sm_120 proof
```

**~126 tok/s on an 8B Q5 is impossible on CPU.** This is the real confirmation
that the cuda-13.3 build has working Blackwell kernels. (A second run measured
116.4 tok/s from a colder cache — anything in that range is fine. Anything under
~10 tok/s means you are on the CPU.)

⚠️ This raw curl returns `"content": ""` with everything in `reasoning_content`.
That is Qwen3's thinking mode, and it is **expected here** — the flag that
disables it is passed by the pipeline, not by curl. It is not a bug. Section 10
explains why it would be fatal if left on.

---

## 9. Smoke test before wiring everything together

Prove VAD, Whisper and your audio devices work **before** adding voice cloning to
the list of things that could be broken.

First, list your devices and note the **names**:

```powershell
& D:\ai\s2s\.venv\Scripts\python.exe -c "import sounddevice; print(sounddevice.query_devices())"
```

Then run the pipeline with a cheap TTS backend:

```powershell
cd D:\ai\s2s\speech-to-speech
& D:\ai\s2s\.venv\Scripts\python.exe -m speech_to_speech.s2s_pipeline local `
    --stt whisper --stt_model_name openai/whisper-large-v3-turbo --language en `
    --llm_backend chat-completions `
    --responses_api_base_url http://127.0.0.1:8090/v1 `
    --responses_api_api_key local --model_name qwen3-8b-q5 `
    --tts facebookMMS
```

Note `local` is a **subcommand** (`serve` / `talk` / `local`). The older
`--mode local` flag no longer exists.

`--tts melo` from older tutorials is gone. Current backends: `chatTTS`,
`facebookMMS`, `pocket`, `kokoro`, `qwen3`.

Do not skip this step. If audio is broken you want to find out now, with one
model loaded, not with five.

---

## 10. Persona — and why `characters.json` alone does nothing

**Upstream never reads `characters.json`.** It has no idea the file exists.
Copying it next to the project accomplishes nothing at all: you get upstream's
default prompt, which is a generic assistant with a ~20-word target.

The persona takes effect only because **`run.ps1` reads the JSON and injects
`system_prompt` via `--init_chat_prompt`**. That injection is the integration.
This repo's `run.ps1` does it; older tutorials do not mention it, and it is the
single most confusing failure in the whole build — everything works, she just
is not who you wrote.

### Required constraints in every persona

These are not style preferences. Each one is a failure mode:

1. **Two sentences maximum, under 25 words.** Unbounded length is the number one
   experience killer — TTS will read for thirty seconds straight.
2. **No markdown, lists, numbering, emoji, or parenthetical stage directions.**
   The LLM has no idea its output becomes sound. It will emit `*laughs*` and TTS
   will **pronounce the asterisks**.
3. **An explicit ban list**: `"I'm here to help"`, `"How can I assist"`, `"Let me
   know if you need anything"`, `"What's on your mind"`, `"Have a great day"`,
   plus `You are not a service. You never offer assistance.`
4. **`/no_think` as the final line.** Belt and braces with the CLI flag below.
5. **Two or three example exchanges.** Far more effective than adjectives.
6. **Explicit fragment handling**: *if they trail off, do NOT guess at a task.*
7. **Numbers spelled out** — "three o'clock", not "3 o'clock".

> **Why a sharper persona holds better:** handed a half-heard fragment, an 8B
> model falls back to the safest thing in its training distribution — "I'm here
> to help!" A dry or sarcastic persona sits *further* from that attractor, so it
> drifts less. It also converts the failure mode into content: mumbling becomes
> something to tease you about rather than a task to guess at.

### Thinking mode must be off

Qwen3 defaults to thinking mode, which returns an empty `content` with
everything in `reasoning_content`. Two consequences, both bad: TTS receives an
empty string and plays silence, and the reasoning chain inflates
time-to-first-token enough to invalidate every latency measurement.

Fixed two ways, deliberately redundant: `--responses_api_disable_thinking` on the
command line, **and** `/no_think` ending every `system_prompt`.

### The model key must match in three places

The string `qwen3-8b-q5` appears in:

1. `llama-swap.yaml` — the key under `models:`
2. `mods/characters.json` — `llm_model`
3. the launch flag `--model_name` (`run.ps1` takes it from #2)

A mismatch produces *"the transcript appears but she never replies"* **while curl
still works perfectly**. Budget an hour if you do not know to look for it.

---

## 11. Launch

```powershell
pwsh -File D:\ai\s2s\ai-companion\run.ps1 -InName 'Wave:3' -OutName 'ULTRAGEAR'
```

Variations:

```powershell
pwsh -File run.ps1 -Character companion    # warm persona
pwsh -File run.ps1 -Headphones             # barge-in enabled
pwsh -File run.ps1 -MinSilence 900         # tune turn-taking
pwsh -File run.ps1 -Record                 # save replies to voices\recordings\
pwsh -File run.ps1 -WhatIf                 # print the resolved command, run nothing
```

⚠️ Use **`pwsh`** (PowerShell 7), not `powershell` (5.1). 5.1 reads `.ps1` files
as ANSI and mangles non-ASCII characters.

### The full command it builds

`run.ps1` is a wrapper. This is what actually gets executed — run
`pwsh -File run.ps1 -WhatIf` to print the resolved version for your machine
without launching anything:

```
python -u -m speech_to_speech.s2s_pipeline local
  --local_audio_block_mic_during_playback        # unless -Headphones
  --local_audio_input_device  <resolved by name>
  --local_audio_output_device <resolved by name>
  --no_enable_live_transcription
  --init_chat_role system
  --init_chat_prompt "<system_prompt from mods/characters.json>"
  --stt whisper --stt_model_name openai/whisper-large-v3-turbo --language en
  --llm_backend chat-completions
  --responses_api_base_url http://127.0.0.1:8090/v1
  --responses_api_api_key local
  --model_name qwen3-8b-q5
  --responses_api_disable_thinking
  --tts qwen3
  --qwen3_tts_model_name <install root>/models/qwen3-tts
  --qwen3_tts_ref_audio  <repo>/voices/reference.wav
  --qwen3_tts_ref_text   "<verbatim contents of voices/reference.txt>"
  --qwen3_tts_backend torch --qwen3_tts_language en
  --thresh 0.4 --min_speech_ms 500 --min_silence_ms 1200
```

Note `--init_chat_prompt` — that single flag is the entire reason the persona
works. Section 10 explains why.

### Known-good parameters

| Parameter | Value | Why |
|---|---|---|
| `--thresh` | 0.4 | Silero VAD sensitivity |
| `--min_speech_ms` | **500** | 300 lets sub-200 ms blips through and trips an upstream `IndexError` in `whisper_stt_handler.py` (unguarded `pred_ids[0,1]`) |
| `--min_silence_ms` | **1200** | Turn-end silence — **only effective with the next flag** |
| `--no_enable_live_transcription` | on | **Trap 1.** Live transcription targets `parakeet-tdt`; this build uses whisper, so nothing is lost |
| `--responses_api_disable_thinking` | on | Otherwise `content` is empty |

### Startup sequence (~40 s)

```
Silero VAD -> Smart Turn v3.2 -> Whisper (warmup) -> LLM (warmup)
-> Qwen3-TTS load -> CUDA graphs captured -> "Qwen3TTSHandler warmed up"
-> server on ws://127.0.0.1:8765 -> EVENT: session.updated
```

**She is ready at `EVENT: session.updated`.** TTS loads last, so any OOM appears
there.

### Audio routing — pick one, they are not interchangeable

Her voice reaching your microphone is the most destructive failure in this build:
VAD opens a new turn, the queue flushes mid-sentence, and she ends up in
conversation with herself.

| Option | Echo | Barge-in | Notes |
|---|---|---|---|
| **Headphones** (`-Headphones`) | none | ✅ kept | Best for demonstrating interruption |
| **Speakers + mic muting** (default) | impossible | ❌ lost | Mic muted during playback |
| Speakers, no mitigation | **fails** | ✅ | She converses with herself. Confirmed twice |

Raising `--thresh` to 0.55 and placing the speaker in the microphone's null was
tried and **did not work**. A threshold cannot distinguish her voice from yours.

**Device binding happens at stream open.** Changing the Windows default output
while running does nothing; plugging in headphones mid-session sends her voice to
the old device. Restart to rebind.

---

## 12. Measure it

```powershell
& D:\ai\s2s\.venv\Scripts\python.exe D:\ai\s2s\ai-companion\measure.py --label "baseline" --append
```

This parses timestamps out of `notes\pipeline.log` — repeatable against a saved
log, no stopwatch. The pipeline logs the headline metric itself:

```
Last speech detected to first speech out: 0.698s (turn=turn_3 rev=0)
```

### Measured results

| Metric | Measured |
|---|---|
| **End-to-end** (last word → first sound) | **median 0.70 s**, min 0.60 s |
| LLM response | 0.19 s median |
| LLM generation | **125.9 tok/s** |
| TTS first packet, warm | **0.24 s** |
| TTS first packet, cold | **3.49 s** |
| TTS realtime factor | 3.0–3.35× |
| Full pipeline VRAM | **~15.5 GB** (380–385 MiB free) |
| Cold start to ready | ~37–40 s |

VRAM by stage:

| Stage | Used | Free |
|---|---|---|
| Idle (single display, 60 Hz) | 2342 MiB | 13635 MiB |
| + OBS recording | 5408 MiB | 10570 MiB |
| + Qwen3-8B-Q5 | 7866 MiB | 8112 MiB |
| + Whisper + Qwen3-TTS | **15598 MiB** | **380 MiB** |

Two notes on the numbers. **The cold-to-warm TTS ratio is ~15×** (3.49 s → 0.24 s),
so judge nothing from the first utterance. And **OBS cost 3066 MiB**, roughly 4×
the 300–800 MB usually estimated — though most of that was a camera-beauty plugin
(3 processes) and NVIDIA Broadcast (2), both optional.

> **Update (Run 5):** that 3,066 MiB is what OBS cost *in the scene I was
> running* — it included a webcam beauty filter and NVIDIA Broadcast. A clean
> capture-only scene costs 183–281 MiB. Recording is roughly ten times cheaper
> than this table implies; what was expensive was everything I had attached to
> it. Full data in `notes/measurements.md`.
>
> **This does not change the 8B decision.** Even with recording at 0.3 GB, the
> best idle floor §2 reaches leaves **13635 MiB free**, and the 14B stack needs
> **14.6 GB** before the desktop is counted (§3). 14B was never going to fit.
> The reason changes — from "I need 3 GB for the recorder" to "14B is over
> budget on its own" — but the choice does not.

This is the third time on this build that the expensive thing turned out to be
the environment rather than the model: the desktop eating ~5 GB, display
settings returning 3379 MiB where killing every closeable process returned 107,
and now a beauty filter costing ten times what the recorder does. **You spend
most of this build thinking you are competing with the model for VRAM. You are
competing with your own environment.**

---

## 13. The five traps

Every one of these was hit, diagnosed, and fixed on the reference build. All five
are already handled by the scripts in this repo; this section explains why they
look the way they do.

### Trap 1 — `--min_silence_ms` does nothing by default

**Symptom:** she answers ~700 ms after you *start* talking. Raising the value
changes nothing at all.

**Cause:** upstream enables live transcription by default. When it is on, the
turn-end rule is `live_transcription_min_silence_ms` (500), and `--min_silence_ms`
is **silently ignored**. Measured: the reply was emitted ~700 ms after speech
started while the VAD segment did not soft-end for another 6.8 s.

**Fix:** pass `--no_enable_live_transcription`. Only then does any tuning advice
about `--min_silence_ms` mean anything.

This one invalidates measurements rather than breaking the build, which makes it
the most expensive of the five — you can tune for an hour against an inert knob.

### Trap 2 — NVIDIA Broadcast gates the microphone to digital silence

**Symptom:** she appears to talk to herself, answering questions you never asked.

**Cause:** Broadcast takes exclusive control of the microphone and gates it.
Measured levels on the same mic with the same speaker:

| State | Level |
|---|---|
| Broadcast running | peak 0.0045 / **−66 dBFS**, noise floor exactly `0.0000` |
| Broadcast killed | peak 0.2204 / **−29.4 dBFS** |

A ~36× difference. **The diagnostic tell is the noise floor of exactly 0.0000** —
a genuinely quiet microphone still has continuous room noise. Only gating
produces absolute digital silence.

Whisper then **hallucinates on the silence**, inventing generic phrases like
"You can ask" — and she answers those. It looks exactly like echo. It is not.

**Fix:** kill Broadcast entirely; closing its window leaves it in the tray. It
also squats port **8080**, which is why this build uses 8090.

> Two false leads this created, both of which wasted time: "the microphone is
> broken" (Windows showed the endpoint at 90% and unmuted — the problem was
> above Windows), and "echo cancellation is working, 26 dB of suppression!" —
> a dead input measures beautifully. **Any AEC test needs a live-speech control
> group**, or you cannot tell suppression from receiving nothing.

### Trap 3 — audio device indices renumber

**Symptom:** her voice silently goes nowhere; you hear nothing.

**Cause:** indices shift whenever any audio device connects or disconnects. A
Bluetooth headset pairing is enough. Observed live during this build: shutting
down NVIDIA Broadcast moved the default output from index 18 to index 20, with no
other hardware change.

**Fix:** resolve devices **by name**, never by index. `start.ps1` does this and
prints what it resolved. Check that the default is not a virtual sink — a
Windows default of "Elgato Virtual Audio" or similar means silence.

### Trap 4 — the desktop eats ~5 GB of VRAM

Covered in section 2. Display settings returned 3.3 GB; killing every closeable
process returned 107 MiB.

### Trap 5 — `characters.json` is never read, and Qwen3 thinks by default

**Symptom:** generic assistant tone and unbounded replies; or an empty `content`
with everything in `reasoning_content`, so nothing is spoken at all.

**Fix:** inject the persona via `--init_chat_prompt` (this repo's `run.ps1`), and
use `--responses_api_disable_thinking` **plus** `/no_think` at the end of the
prompt. Covered in section 10.

---

## 14. Known issues

- **Hot-swap panel not wired.** `mods/voice_registry.py` is complete and runnable
  on its own, but upstream has no hook to call it from, so personas are selected
  at launch with `-Character` rather than switched live.
- **`whisper_stt_handler.py` upstream bug.** An unguarded `pred_ids[0,1]` throws
  `IndexError` on single-token output from very short audio. Mitigated by
  `--min_speech_ms 500`; non-fatal, the STT thread recovers.
- **`Whisper detected unsupported language:`** with an empty value — cosmetic,
  same code path, short fragments.
- **`SoX could not be found`** — the Python wrapper is installed, the binary is
  not. No observed impact.
- **8B drifts under fragmentary input.** Even with the ban list it occasionally
  reverts to assistant tone. Better input matters more than more prompt
  engineering here.

---

## 15. What changed since the older tutorials

Upstream refactored on 2026-08-08.

| Older tutorials say | Reality |
|---|---|
| `s2s_pipeline.py` at repo root | `src/speech_to_speech/`, packaged, entry `cli.py` |
| `requirements.txt` | `pyproject.toml` + optional-dependencies |
| `TTS/` at root | `src/speech_to_speech/TTS/` |
| `--tts melo` for the smoke test | melo removed; use `facebookMMS` |
| `--mode local` | `local` is a subcommand |
| `--llm open_api` | `--llm_backend chat-completions` |
| `--open_api_base_url` | `--responses_api_base_url` |
| `--open_api_model_name` | `--model_name` |
| Three patch files needed for Qwen3-TTS | **Native now** — `--tts qwen3` is the default |
| llama-swap on 8080 | 8090 (Broadcast squats 8080) |
| `--min_silence_ms` 500, tune it | **Inert** unless live transcription is disabled |
| 16 GB → 14B Q4 | 8B Q5 — **14B does not fit** once the desktop's 2.3–2.6 GB is counted |

Undocumented mechanisms no older tutorial mentions: **Smart Turn v3.2**, **live
transcription** (trap 1), and **`local_audio_block_mic_during_playback`**.
