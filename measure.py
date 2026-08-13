"""
Extract latency statistics from a pipeline log.

Reads timestamps the pipeline emits itself, so it is fully repeatable against a
saved log -- no stopwatch, no guessing, and you can re-run it months later
against the same file and get the same numbers.

    python measure.py [logfile] [--label "..."] [--append]

Defaults to notes/pipeline.log next to this script.

Stages reported per turn:
    VAD start -> transcript   speech detected -> transcription completed
    LLM                       time to a usable response via llama-swap
    TTS first packet          time to first audio chunk (TTFA)
    END TO END                last word -> first audible sound  <- the headline

The first turn is reported separately from the rest because it carries model
warmup. Mixing them produces a median that describes neither.
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent

TS = r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3})"

RE_SPEECH_START = re.compile(TS + r".*Speech started \(confirmed")
RE_TRANSCRIBED = re.compile(TS + r".*Transcription completed:")
RE_LLM = re.compile(TS + r".*ChatCompletionsApiModelHandler: ([\d.]+) s")
RE_TTFA = re.compile(TS + r".*Qwen3-TTS TTFA: ([\d.]+)s")
RE_E2E = re.compile(r"Last speech detected to first speech out: ([\d.]+)s")
RE_RTF = re.compile(r"generated [\d.]+s audio in [\d.]+s \(RTF: ([\d.]+)")
RE_UNDERFLOW = re.compile(r"Speaker status: output underflow")
RE_CANCEL = re.compile(r"TTS generation cancelled")
RE_SMART = re.compile(r"Smart Turn: (\w+) \(p=[\d.]+")


def parse_ts(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S,%f")


def fmt_row(name: str, xs: list[float], unit: str = "s") -> str:
    if not xs:
        return f"| {name} | - | - | - | - | 0 |"
    return (
        f"| {name} | {min(xs):.3f}{unit} | {median(xs):.3f}{unit} | "
        f"{mean(xs):.3f}{unit} | {max(xs):.3f}{unit} | {len(xs)} |"
    )


def analyse(lines: list[str]) -> dict:
    e2e: list[float] = []
    ttfa: list[float] = []
    llm: list[float] = []
    rtf: list[float] = []
    vad_gap: list[float] = []
    smart: dict[str, int] = {}
    underflow = cancels = 0
    speech_start: datetime | None = None

    for ln in lines:
        if m := RE_SPEECH_START.search(ln):
            speech_start = parse_ts(m.group(1))
        elif m := RE_TRANSCRIBED.search(ln):
            if speech_start is not None:
                vad_gap.append((parse_ts(m.group(1)) - speech_start).total_seconds())
                speech_start = None
        elif m := RE_LLM.search(ln):
            llm.append(float(m.group(2)))
        elif m := RE_TTFA.search(ln):
            ttfa.append(float(m.group(2)))

        if m := RE_E2E.search(ln):
            e2e.append(float(m.group(1)))
        if m := RE_RTF.search(ln):
            rtf.append(float(m.group(1)))
        if m := RE_SMART.search(ln):
            smart[m.group(1)] = smart.get(m.group(1), 0) + 1
        if RE_UNDERFLOW.search(ln):
            underflow += 1
        if RE_CANCEL.search(ln):
            cancels += 1

    return {
        "e2e": e2e, "ttfa": ttfa, "llm": llm, "rtf": rtf, "vad_gap": vad_gap,
        "smart": smart, "underflow": underflow, "cancels": cancels,
    }


def report(d: dict, log: Path, label: str) -> str:
    out = [f"### {label or log.name}", "", f"source: `{log.name}` | turns measured: {len(d['e2e'])}", ""]

    e2e = d["e2e"]
    if e2e:
        out.append(f"**First utterance (includes warmup): {e2e[0]:.3f}s**")
        rest = e2e[1:]
        if rest:
            out.append(
                f"**From the second onward: median {median(rest):.3f}s, "
                f"min {min(rest):.3f}s, max {max(rest):.3f}s (n={len(rest)})**"
            )
            out.append("")
            out.append(
                f"warmup penalty on turn 1: {e2e[0] - median(rest):+.3f}s "
                f"({e2e[0] / median(rest):.1f}x)"
            )
        out.append("")

    out += ["| stage | min | median | mean | max | n |", "|---|---|---|---|---|---|"]
    out.append(fmt_row("VAD start -> transcript", d["vad_gap"]))
    out.append(fmt_row("LLM (to usable response)", d["llm"]))
    out.append(fmt_row("TTS first packet (TTFA)", d["ttfa"]))
    out.append(fmt_row("END TO END (last word -> sound)", e2e))
    out.append(fmt_row("TTS realtime factor", d["rtf"], "x"))
    out += [
        "",
        f"audio underflows: {d['underflow']} | TTS cancels (barge-in): {d['cancels']} | "
        f"Smart Turn: {d['smart'] or '{}'}",
    ]
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logfile", nargs="?", default=None, help="defaults to notes/pipeline.log")
    ap.add_argument("--label", default="", help="heading for this run, e.g. 'min_silence 900'")
    ap.add_argument("--append", action="store_true", help="append the report to notes/measurements.md")
    args = ap.parse_args()

    log = Path(args.logfile) if args.logfile else HERE / "notes" / "pipeline.log"
    if not log.exists():
        print(f"no such log: {log}", file=sys.stderr)
        return 1

    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    text = report(analyse(lines), log, args.label)
    print(text)

    if args.append:
        target = HERE / "notes" / "measurements.md"
        prior = target.read_text(encoding="utf-8") if target.exists() else "# Measurements\n"
        target.write_text(prior.rstrip() + "\n\n" + text + "\n", encoding="utf-8")
        print(f"\nappended to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
