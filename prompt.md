# The prompt — as used in the video

> **This is the exact prompt shown full-screen in the video, reproduced verbatim.**
> It is preserved unchanged so you can pause the video and compare line by line.
>
> ⚠️ **It does not work against current upstream, and that is not a typo — it is
> the point.** This prompt was written before the build started, against a
> tutorial dated 2026-07-26. Upstream `speech-to-speech` was refactored on
> 2026-08-08, and roughly half of what this prompt assumes no longer exists:
> it asks for a 14B model, `melo` TTS, three patch files, and three manual edits
> to `s2s_pipeline.py`. None of those apply any more.
>
> **For a prompt that works today, use
> [`prompt-current.md`](prompt-current.md).** That file lists every difference
> and why it changed.

---

```
I want to build a fully local, offline voice AI companion on this Windows PC.
The full tutorial is in ./tutorial.md (in Chinese — read it carefully, it is the
source of truth). The tutorial author's modified files are in ./mods/.

My hardware: RTX 5080 (16GB VRAM), 32GB RAM, Windows 11.
Per the tutorial, that means: Whisper large-v3-turbo + Qwen3-TTS-12Hz-1.7B-Base
+ Qwen3-14B-Q4_K_M GGUF via llama-swap — the recommended 16GB config.

Guide me through this step by step, and STOP after each stage to verify
before continuing:

1. Check prerequisites: Python 3.10/3.11 (NOT 3.12+), git, nvidia-smi
   showing driver >= 550
2. Clone huggingface/speech-to-speech and install dependencies
3. Download the models (prefer ModelScope mirrors)
4. Help me cut a reference audio with ffmpeg (I'll record 8 seconds of
   my own voice)
5. Place the files from ./mods/ and make the 3 edits to s2s_pipeline.py
   exactly as the tutorial describes
6. IMPORTANT: run the vanilla pipeline with melo TTS FIRST to verify
   mic/speakers, per the tutorial — do not skip this
7. Set up llama-swap.yaml, start it, and verify with the curl test
   before touching the main program
8. Launch the full pipeline and debug until I can talk to her

If anything breaks, diagnose along the four-layer chain: VAD → STT → LLM → TTS.
Run commands for me where you can; explain what each step does in one line.

As we go, also keep a clean English README.md documenting every step, and
re-implement the three files from ./mods/ from scratch (based on tutorial.md's
descriptions, not by copying) so I can publish everything in my own GitHub
repo with attribution to the original tutorial.
```

---

## What this prompt got wrong, and what it got right

Worth being honest about both, because the failures are the more useful half.

**Wrong, because upstream moved:**

| In the prompt | Reality today |
|---|---|
| `Qwen3-14B-Q4_K_M`, "the recommended 16GB config" | **8B Q5. 14B does not fit at all.** 14.6 GB of models plus a measured 2.3–2.6 GB desktop floor is 16.9–17.2 GB on a 16.3 GB card. The "recommended 16GB config" is quoting sticker capacity |
| "the 3 edits to `s2s_pipeline.py`" | The file moved to `src/speech_to_speech/` and the edits no longer apply |
| Three patch files in `./mods/` | Only two are still needed. Qwen3-TTS is native now |
| `melo` TTS for the smoke test | **Removed from upstream.** Use `facebookMMS` |
| "driver >= 550" | Fine, but the real gate on Blackwell is **sm_120 in PyTorch**, which this never checks |
| `./tutorial.md (in Chinese)` | This repo ships an English one written against current upstream |

**Right, and worth keeping:**

- **"STOP after each stage to verify before continuing."** This is the single
  most valuable line in the prompt. It is why the build produced usable
  measurements instead of one undebuggable pile at the end.
- **"diagnose along the four-layer chain: VAD → STT → LLM → TTS."** Gives the
  model a fixed decomposition to reason with instead of guessing.
- **"do not skip this"** on the smoke test. Models love to skip verification
  steps; naming it explicitly works.
- **"re-implement ... from scratch (based on descriptions, not by copying) so I
  can publish ... with attribution."** Licensing handled up front rather than
  discovered at publish time. This repository exists because of that sentence.
- **"record 8 seconds of my own voice"** — using your own voice is the correct
  default, for consent reasons as much as quality ones.

The structure was sound. The specifics expired in thirteen days. That is worth
knowing before you copy any prompt out of any tutorial, including this one.
