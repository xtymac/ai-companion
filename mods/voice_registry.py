"""
voice_registry.py -- runtime persona switching for a local speech-to-speech pipeline.

WHAT THIS IS FOR
----------------
The pipeline keeps Qwen3-TTS resident in VRAM. Swapping the *voice* therefore
costs nothing: the reference audio is an argument to synthesis, not part of the
loaded model, so pointing at a different clip takes effect on the next
utterance. Swapping the *persona* is likewise just a different system prompt
plus a cleared history. Neither requires a restart.

Swapping the *LLM* is the exception. Do not load or unload GGUF weights from
inside this process -- at the memory margins this build runs at (see
notes/measurements.md, ~400 MiB free) that will OOM the pipeline mid-sentence.
Instead this registry only reports which model key to put in the request body,
and llama-swap does the actual swapping behind its proxy.

STATUS
------
This module is complete and testable on its own, but nothing in upstream
speech-to-speech calls it yet -- upstream has no hot-swap hook. Wiring it up
means holding a reference in the LLM and TTS handlers and consulting it per
turn. Until then, personas are selected at launch by run.ps1, which reads the
same characters.json this module reads. The two are deliberately kept on one
file so they cannot drift apart.

USAGE
-----
    from voice_registry import PersonaRegistry, serve_panel

    reg = PersonaRegistry("mods/characters.json")
    reg.on_switch(lambda p: conversation_history.clear())
    serve_panel(reg, port=8900)

    ...
    reg.active.system_prompt   # -> str, for --init_chat_prompt / the system turn
    reg.active.ref_audio       # -> str, for Qwen3-TTS voice cloning
    reg.active.llm_model       # -> str, for the "model" field llama-swap routes on

Then open http://127.0.0.1:8900/ and click a persona.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Iterator
from urllib.parse import parse_qs, urlparse

log = logging.getLogger(__name__)

DEFAULT_CONFIG = "mods/characters.json"
DEFAULT_PORT = 8900


class PersonaError(RuntimeError):
    """characters.json is missing, malformed, or empty."""


@dataclass(frozen=True)
class Persona:
    """One entry from characters.json, validated.

    Frozen on purpose: a handler may hold a reference to this across a turn,
    and a persona that mutates halfway through synthesis is a bug that would
    only ever show up as an intermittent wrong-voice complaint.
    """

    key: str
    label: str
    system_prompt: str
    ref_audio: str
    llm_model: str

    @classmethod
    def from_json(cls, key: str, raw: dict) -> "Persona":
        missing = [f for f in ("system_prompt", "ref_audio", "llm_model") if not raw.get(f)]
        if missing:
            raise PersonaError(f"persona '{key}' is missing required field(s): {', '.join(missing)}")
        return cls(
            key=key,
            label=str(raw.get("label", key)),
            system_prompt=str(raw["system_prompt"]),
            ref_audio=str(raw["ref_audio"]),
            llm_model=str(raw["llm_model"]),
        )

    def warnings(self) -> list[str]:
        """Non-fatal problems worth printing at startup.

        Every one of these was an actual failure during the build, and every one
        of them is silent at runtime -- you get a worse conversation, not an
        error. See notes/build-decisions.md.
        """
        out = []
        if "/no_think" not in self.system_prompt:
            out.append(
                "system_prompt does not end with '/no_think' -- Qwen3 may return an "
                "empty 'content' with everything in 'reasoning_content', which reaches "
                "TTS as an empty string and plays silence"
            )
        lowered = self.system_prompt.lower()
        if "sentence" not in lowered and "word" not in lowered:
            out.append(
                "system_prompt sets no length cap -- unbounded replies are the single "
                "biggest experience killer; TTS will read for 30 seconds straight"
            )
        if "markdown" not in lowered and "asterisk" not in lowered:
            out.append(
                "system_prompt does not ban markdown -- TTS pronounces '*sighs*' "
                "literally, asterisks and all"
            )
        # A relative ref_audio is fine and is the repo default -- run.ps1 resolves
        # it against the repository root before launch. It is only a problem if
        # nothing is there once resolved.
        if not Path(self.ref_audio).expanduser().exists():
            out.append(
                f"ref_audio not found from here: {self.ref_audio} "
                "(relative paths resolve against the working directory; run.ps1 "
                "converts them to absolute before launching -- see voices/README.md)"
            )
        return out


class PersonaRegistry:
    """Thread-safe holder for the currently selected persona.

    Reads are cheap and lock-free-ish (one lock acquisition, no I/O), because
    handlers may consult this on every turn.
    """

    def __init__(self, config_path: str | Path = DEFAULT_CONFIG, active: str | None = None):
        self._path = Path(config_path)
        self._lock = threading.RLock()
        self._callbacks: list[Callable[[Persona], None]] = []
        self._personas: dict[str, Persona] = {}
        self._active_key: str = ""
        self.reload(select=active)

    # ---- loading ---------------------------------------------------------

    def reload(self, select: str | None = None) -> None:
        """Re-read characters.json from disk. Safe to call while running.

        Keeps the current selection if it still exists, so editing a persona's
        wording does not knock you back to the first entry mid-session.
        """
        if not self._path.exists():
            raise PersonaError(f"no persona file at {self._path.resolve()}")
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise PersonaError(f"{self._path} is not valid JSON: {exc}") from exc
        if not isinstance(raw, dict) or not raw:
            raise PersonaError(f"{self._path} must be a non-empty JSON object keyed by persona name")

        parsed = {k: Persona.from_json(k, v) for k, v in raw.items()}
        with self._lock:
            self._personas = parsed
            wanted = select or self._active_key
            self._active_key = wanted if wanted in parsed else next(iter(parsed))

    # ---- reads -----------------------------------------------------------

    @property
    def active(self) -> Persona:
        with self._lock:
            return self._personas[self._active_key]

    @property
    def keys(self) -> list[str]:
        with self._lock:
            return list(self._personas)

    def __iter__(self) -> Iterator[Persona]:
        with self._lock:
            return iter(list(self._personas.values()))

    def get(self, key: str) -> Persona | None:
        with self._lock:
            return self._personas.get(key)

    # ---- switching -------------------------------------------------------

    def on_switch(self, fn: Callable[[Persona], None]) -> None:
        """Register a post-switch hook. The usual one clears conversation history --
        leaving it in place means the new persona inherits the old one's voice."""
        self._callbacks.append(fn)

    def switch(self, key: str) -> bool:
        with self._lock:
            if key not in self._personas:
                return False
            if key == self._active_key:
                return True
            self._active_key = key
            persona = self._personas[key]

        log.info("persona -> %s (%s)", persona.key, persona.label)
        for fn in self._callbacks:
            try:
                fn(persona)
            except Exception:
                # A broken hook must not strand the registry mid-switch.
                log.exception("on_switch callback failed for '%s'", persona.key)
        return True


# ---- control panel -------------------------------------------------------

_PANEL_CSS = """
:root { color-scheme: dark }
* { box-sizing: border-box }
body { margin:0; background:#0d0d12; color:#e6e6ee;
       font:15px/1.55 system-ui,-apple-system,Segoe UI,sans-serif }
.wrap { max-width:560px; margin:0 auto; padding:44px 20px }
h1 { font-size:13px; font-weight:600; letter-spacing:.08em; text-transform:uppercase;
     color:#7a7a92; margin:0 0 20px }
.card { display:block; width:100%; text-align:left; margin:0 0 10px; padding:14px 16px;
        background:#16161e; color:inherit; border:1px solid #262633; border-radius:10px;
        font:inherit; cursor:pointer; transition:background .12s,border-color .12s }
.card:hover { background:#1c1c27; border-color:#3a3a50 }
.card[aria-current=true] { background:#16243a; border-color:#3f7fd0; color:#a8ccff }
.name { font-weight:600 }
.meta { margin-top:4px; font-size:12px; color:#6f6f88; font-family:ui-monospace,monospace }
.warn { margin-top:18px; padding:11px 13px; border-radius:8px; font-size:13px;
        background:#2a1f10; border:1px solid #5a4320; color:#e2b878 }
"""

_PANEL_JS = """
async function pick(key){
  const r = await fetch('/switch?name=' + encodeURIComponent(key), {method:'POST'});
  if (r.ok) location.reload(); else alert('unknown persona: ' + key);
}
"""


def _render(reg: PersonaRegistry) -> bytes:
    from html import escape

    active = reg.active
    cards = []
    for p in reg:
        cards.append(
            f'<button class="card" aria-current="{str(p.key == active.key).lower()}" '
            f'onclick="pick({json.dumps(p.key)})">'
            f'<div class="name">{escape(p.label)}</div>'
            f'<div class="meta">{escape(p.key)} &middot; {escape(p.llm_model)} &middot; '
            f"{escape(Path(p.ref_audio).name)}</div></button>"
        )
    warn = ""
    problems = active.warnings()
    if problems:
        warn = '<div class="warn">' + "<br>".join(escape(w) for w in problems) + "</div>"

    return (
        "<!doctype html><html lang=en><meta charset=utf-8>"
        "<meta name=viewport content='width=device-width,initial-scale=1'>"
        f"<title>persona &middot; {escape(active.label)}</title>"
        f"<style>{_PANEL_CSS}</style>"
        f'<div class="wrap"><h1>Active &middot; {escape(active.label)}</h1>'
        f'{"".join(cards)}{warn}</div>'
        f"<script>{_PANEL_JS}</script>"
    ).encode("utf-8")


def serve_panel(registry: PersonaRegistry, port: int = DEFAULT_PORT, host: str = "127.0.0.1"):
    """Start the switch panel on a daemon thread and return the server.

    Bound to loopback deliberately. It has no authentication, and it can point
    the pipeline at an arbitrary file path on this machine.
    """

    class Handler(BaseHTTPRequestHandler):
        server_version = "voice_registry/1.0"

        def log_message(self, *_args):
            pass  # the pipeline log is noisy enough

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, payload: dict):
            self._send(code, json.dumps(payload).encode(), "application/json")

        def _switch(self):
            key = parse_qs(urlparse(self.path).query).get("name", [""])[0]
            ok = registry.switch(key)
            self._json(200 if ok else 404, {"ok": ok, "active": registry.active.key})

        def do_POST(self):
            route = urlparse(self.path).path
            if route == "/switch":
                self._switch()
            elif route == "/reload":
                try:
                    registry.reload()
                    self._json(200, {"ok": True, "personas": registry.keys})
                except PersonaError as exc:
                    self._json(400, {"ok": False, "error": str(exc)})
            else:
                self._json(404, {"ok": False})

        def do_GET(self):
            route = urlparse(self.path).path
            if route == "/switch":  # convenience: clickable from a browser bar
                self._switch()
            elif route == "/state":
                a = registry.active
                self._json(200, {
                    "active": a.key,
                    "label": a.label,
                    "llm_model": a.llm_model,
                    "ref_audio": a.ref_audio,
                    "warnings": a.warnings(),
                    "available": registry.keys,
                })
            elif route in ("/", "/index.html"):
                self._send(200, _render(registry), "text/html; charset=utf-8")
            else:
                self._json(404, {"ok": False})

    server = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True, name="persona-panel").start()
    log.info("persona panel: http://%s:%d/", host, port)
    return server


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CONFIG
    reg = PersonaRegistry(cfg)

    print(f"loaded {len(reg.keys)} persona(s) from {Path(cfg).resolve()}")
    for persona in reg:
        mark = "*" if persona.key == reg.active.key else " "
        print(f" {mark} {persona.key:<14} {persona.label}")
        for w in persona.warnings():
            print(f"     ! {w}")

    serve_panel(reg)
    print(f"\npanel on http://127.0.0.1:{DEFAULT_PORT}/  (ctrl-c to stop)")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        print()
