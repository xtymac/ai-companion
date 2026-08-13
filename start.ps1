<#
.SYNOPSIS
  Full parameter surface for the speech-to-speech pipeline. Called by run.ps1.

.DESCRIPTION
  Starts, in order:
    1. nvidia-smi -l 1 in its own window   (skip with -NoMonitor)
    2. llama-swap on 127.0.0.1:8090        (reused if already running)
    3. the pipeline, output teed to notes\pipeline.log

  Run this with `pwsh` (PowerShell 7), not `powershell` (5.1). 5.1 reads .ps1
  files as ANSI and mangles non-ASCII characters, which can break string
  literals outright.

  Every default here has a reason; the reasons are in notes\build-decisions.md.
#>

[CmdletBinding()]
param(
    # --- layout -------------------------------------------------------------
    # Where .venv\, llama\, models\ and speech-to-speech\ live. Defaults to this
    # repository's parent. Nothing in this file hardcodes a user profile.
    [string]$InstallRoot = '',

    # --- persona (normally supplied by run.ps1 from characters.json) --------
    [string]$SystemPrompt = '',
    [string]$RefAudio     = '',
    [string]$RefText      = '',
    [string]$LlmModel     = 'qwen3-8b-q5',

    # --- turn taking --------------------------------------------------------
    [int]$MinSilence = 1200,   # turn-end silence; ONLY effective with -NoLiveTranscription
    [int]$MinSpeech  = 500,    # 300 lets sub-200ms blips through and trips an upstream
                               # IndexError in whisper_stt_handler (unguarded pred_ids[0,1])
    [double]$Thresh  = 0.4,    # Silero VAD sensitivity

    # CRITICAL: with live transcription enabled (upstream default) the turn-end
    # rule is live_transcription_min_silence_ms (500), and --min_silence_ms is
    # silently ignored. Measured symptom: she replies ~700 ms after you START
    # talking, while the VAD segment does not soft-end for another 6.8 s.
    # Live transcription targets parakeet-tdt; this build uses whisper, so
    # turning it off costs nothing.
    [switch]$NoLiveTranscription,
    [int]$LiveSilence = 0,

    # Smart Turn v3.2 -- learned turn detection, on by default upstream and
    # absent from the original tutorial entirely. These had no visible effect
    # while live transcription was still on; tune them only afterwards.
    [switch]$NoSmartTurn,
    [double]$SmartTurnThreshold = 0,
    [int]$IncompleteDelay       = 0,
    [int]$MaxWait               = 0,

    # --- audio --------------------------------------------------------------
    # Resolve devices by NAME. Indices renumber whenever any audio device
    # connects or disconnects -- a Bluetooth headset pairing is enough to shift
    # every index, which silently routes her voice into a virtual sink.
    [string]$InName  = '',
    [string]$OutName = '',
    [int]$InDevice   = -1,
    [int]$OutDevice  = -1,
    [int]$AudioChunk = 0,      # 1024 = 64ms @16k; raise for dropout resistance
    [switch]$BlockMic,         # mute mic during playback: kills echo, kills barge-in
    [switch]$Record,           # write each reply to voices\recordings\

    # --- infrastructure -----------------------------------------------------
    [int]$SwapPort = 8090,     # NOT 8080 -- NVIDIA Broadcast squats that port
    [switch]$NoMonitor,
    [switch]$WhatIf
)

$ErrorActionPreference = 'Stop'

# --- resolve layout ---------------------------------------------------------
$RepoRoot = $PSScriptRoot
if (-not $InstallRoot) {
    $InstallRoot = if ($env:S2S_HOME) { $env:S2S_HOME } else { Split-Path $RepoRoot -Parent }
}

$VPy      = Join-Path $InstallRoot '.venv\Scripts\python.exe'
$Project  = Join-Path $InstallRoot 'speech-to-speech'
$SwapExe  = Join-Path $InstallRoot 'llama-swap.exe'
$SwapYaml = Join-Path $RepoRoot    'llama-swap.yaml'
$TtsModel = Join-Path $InstallRoot 'models\qwen3-tts'
$NotesDir = Join-Path $RepoRoot    'notes'

New-Item -ItemType Directory -Force -Path $NotesDir | Out-Null

$problems = @()
if (-not (Test-Path $VPy))     { $problems += "no venv python at $VPy" }
if (-not (Test-Path $Project)) { $problems += "no speech-to-speech checkout at $Project" }
if (-not (Test-Path $SwapExe)) { $problems += "no llama-swap.exe at $SwapExe" }
if (-not (Test-Path $TtsModel)){ $problems += "no Qwen3-TTS model at $TtsModel" }
if ($problems) {
    Write-Host 'Install layout does not look right:' -ForegroundColor Red
    $problems | ForEach-Object { Write-Host "  - $_" -ForegroundColor Red }
    Write-Host ''
    Write-Host 'Expected layout (override with -InstallRoot or $env:S2S_HOME):' -ForegroundColor Yellow
    Write-Host '  <install root>\.venv\  llama\  models\  speech-to-speech\  llama-swap.exe'
    Write-Host '  <install root>\ai-companion\   <- this repository'
    Write-Host ''
    Write-Host 'See tutorial.md if you have not built the install yet.' -ForegroundColor Yellow
    exit 1
}

# HuggingFace's cache creates symlinks, which a non-elevated Windows account
# cannot do. Without this the Whisper download dies with WinError 1314.
$env:HF_HUB_DISABLE_SYMLINKS         = '1'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'

# Recording tap. Unset means the tap code path is skipped entirely, so a
# latency baseline run is not polluted by it.
if ($Record) {
    $env:S2S_TAP_DIR = Join-Path $RepoRoot 'voices\recordings'
    New-Item -ItemType Directory -Force -Path $env:S2S_TAP_DIR | Out-Null
    Write-Host "Recording each reply to $env:S2S_TAP_DIR" -ForegroundColor Green
} else {
    Remove-Item Env:\S2S_TAP_DIR -ErrorAction SilentlyContinue
}

# --- audio device resolution ------------------------------------------------
function Resolve-AudioDevice([string]$Match, [string]$Kind) {
    $probe = @"
import sys, sounddevice as sd
want, kind = sys.argv[1].lower(), sys.argv[2]
key = 'max_input_channels' if kind == 'in' else 'max_output_channels'
hits = [(i, d['name']) for i, d in enumerate(sd.query_devices())
        if d[key] > 0 and want in d['name'].lower()]
print('NONE' if not hits else '%d|%s' % hits[0])
"@
    $r = & $VPy -c $probe $Match $Kind 2>$null
    if (-not $r -or $r -eq 'NONE') {
        Write-Host "No $Kind device matching '$Match'. Falling back to the Windows default." -ForegroundColor Yellow
        Write-Host "  ! If the Windows default is a virtual sink, you will hear nothing." -ForegroundColor Yellow
        return $null
    }
    $idx, $name = $r -split '\|', 2
    Write-Host ("{0,-3} device: [{1}] {2}" -f $Kind, $idx, $name) -ForegroundColor Green
    return [int]$idx
}

$extra = @()
if ($BlockMic) {
    $extra += '--local_audio_block_mic_during_playback'
    Write-Host 'Mic muted during playback: echo impossible, barge-in disabled.' -ForegroundColor Yellow
}
if ($InName)  { $r = Resolve-AudioDevice $InName  'in';  if ($null -ne $r) { $InDevice  = $r } }
if ($OutName) { $r = Resolve-AudioDevice $OutName 'out'; if ($null -ne $r) { $OutDevice = $r } }

# No explicit output device means the Windows default is used -- which is very
# often a virtual sink (Elgato Virtual Audio, VB-Cable, Steam Streaming, NVIDIA
# Broadcast). Her voice then goes somewhere inaudible and NOTHING reports it.
# Name the default out loud so silence is diagnosable instead of mysterious.
if ($OutDevice -lt 0) {
    $probe = @"
import sounddevice as sd
try:
    d = sd.default.device[1]
    print('%d|%s' % (d, sd.query_devices(d)['name']))
except Exception:
    print('NONE')
"@
    $def = & $VPy -c $probe 2>$null
    if ($def -and $def -ne 'NONE') {
        $didx, $dname = $def -split '\|', 2
        $why = if ($OutName) { "no match for -OutName '$OutName'" } else { 'no -OutName given' }
        Write-Host "out device: [$didx] $dname   (Windows default -- $why)" -ForegroundColor Yellow
        if ($dname -match '(?i)virtual|cable|voicemeeter|steam streaming|broadcast|sound mapper') {
            Write-Host "  ! That looks like a VIRTUAL device. You will probably hear nothing." -ForegroundColor Red
            Write-Host "  ! Pass -OutName with part of a real device name, e.g. -OutName 'Headphones'." -ForegroundColor Red
            Write-Host "  ! List devices: .venv\Scripts\python.exe -c ""import sounddevice;print(sounddevice.query_devices())""" -ForegroundColor Red
        }
    }
}

if ($InDevice   -ge 0) { $extra += @('--local_audio_input_device',  "$InDevice")  }
if ($OutDevice  -ge 0) { $extra += @('--local_audio_output_device', "$OutDevice") }
if ($AudioChunk -gt 0) { $extra += @('--local_audio_chunk_size',    "$AudioChunk") }

if ($NoSmartTurn) {
    $extra += '--no_smart_turn'
    Write-Host 'Smart Turn disabled: --min_silence_ms is the only turn-end rule now.' -ForegroundColor Yellow
}
if ($SmartTurnThreshold -gt 0) { $extra += @('--smart_turn_threshold', "$SmartTurnThreshold") }
if ($IncompleteDelay -gt 0)    { $extra += @('--smart_turn_incomplete_delay_ms', "$IncompleteDelay") }
if ($MaxWait -gt 0)            { $extra += @('--smart_turn_max_wait_ms', "$MaxWait") }
if ($NoLiveTranscription) {
    $extra += '--no_enable_live_transcription'
    Write-Host 'Live transcription OFF: --min_silence_ms is authoritative.' -ForegroundColor Yellow
}
if ($LiveSilence -gt 0) { $extra += @('--live_transcription_min_silence_ms', "$LiveSilence") }

if ($SystemPrompt) { $extra += @('--init_chat_role', 'system', '--init_chat_prompt', $SystemPrompt) }

# --- 1. VRAM monitor --------------------------------------------------------
# -WhatIf must not start services: a dry run should be free of side effects.
if (-not $NoMonitor -and -not $WhatIf) {
    $existing = Get-Process -Name pwsh -ErrorAction SilentlyContinue |
                Where-Object { $_.MainWindowTitle -eq 'VRAM LIVE' }
    if (-not $existing) {
        Start-Process pwsh -ArgumentList '-NoExit', '-Command',
            '$host.UI.RawUI.WindowTitle="VRAM LIVE"; nvidia-smi -l 1'
    }
}

# --- 2. llama-swap ----------------------------------------------------------
if ($WhatIf) {
    Write-Host 'Dry run: skipping llama-swap startup and its health check.' -ForegroundColor DarkGray
} elseif (Get-Process -Name llama-swap -ErrorAction SilentlyContinue) {
    Write-Host 'llama-swap already running, reusing it.' -ForegroundColor DarkGray
} else {
    Start-Process -FilePath $SwapExe `
        -ArgumentList '--config', $SwapYaml, '--listen', "127.0.0.1:$SwapPort" `
        -RedirectStandardOutput (Join-Path $NotesDir 'llama-swap.log') `
        -RedirectStandardError  (Join-Path $NotesDir 'llama-swap.err') `
        -WindowStyle Hidden
    Start-Sleep -Seconds 3
}

$models = if ($WhatIf) { $LlmModel } else { curl.exe -s "http://127.0.0.1:$SwapPort/v1/models" }
if ($models -notmatch [regex]::Escape($LlmModel)) {
    Write-Host "llama-swap did not register '$LlmModel' on port $SwapPort. Response:" -ForegroundColor Red
    Write-Host $models
    Write-Host ''
    Write-Host "Most likely cause: the paths inside llama-swap.yaml are wrong." -ForegroundColor Yellow
    Write-Host "  That file cannot resolve paths relative to itself -- llama-swap execs"
    Write-Host "  the command verbatim. Open it and check both absolute paths:"
    Write-Host "    $SwapYaml" -ForegroundColor Cyan
    Write-Host "  They must point at your llama-server.exe and your .gguf."
    Write-Host ''
    Write-Host "Otherwise, the model key must match in all three places:" -ForegroundColor Yellow
    Write-Host "  1. llama-swap.yaml      -> the key under models:"
    Write-Host "  2. mods\characters.json -> llm_model"
    Write-Host "  3. the launch flag      -> --model_name (taken from #2)"
    Write-Host "And check notes\llama-swap.err -- another process may own the port." -ForegroundColor Yellow
    exit 1
}
Write-Host "llama-swap OK on 127.0.0.1:$SwapPort ($LlmModel registered)" -ForegroundColor Green
Write-Host ''

# --- 3. the pipeline --------------------------------------------------------
# Invoked with the call operator so PowerShell passes $RefText and $SystemPrompt
# as SINGLE arguments. Do NOT switch to Start-Process -ArgumentList: it re-splits
# array elements on whitespace, and a 23-word reference transcript becomes 23
# stray arguments that the parser rejects.
Set-Location $Project

$cmd = @(
    '-u', '-m', 'speech_to_speech.s2s_pipeline', 'local'
) + $extra + @(
    '--stt', 'whisper', '--stt_model_name', 'openai/whisper-large-v3-turbo', '--language', 'en'
    '--llm_backend', 'chat-completions'
    '--responses_api_base_url', "http://127.0.0.1:$SwapPort/v1"
    '--responses_api_api_key', 'local'
    '--model_name', $LlmModel
    '--responses_api_disable_thinking'
    '--tts', 'qwen3'
    '--qwen3_tts_model_name', ($TtsModel -replace '\\', '/')
    '--qwen3_tts_ref_audio', $RefAudio
    '--qwen3_tts_ref_text', $RefText
    '--qwen3_tts_backend', 'torch', '--qwen3_tts_language', 'en'
    '--thresh', "$Thresh", '--min_speech_ms', "$MinSpeech", '--min_silence_ms', "$MinSilence"
)

if ($WhatIf) {
    Write-Host 'Resolved command (not executed):' -ForegroundColor Cyan
    Write-Host "  $VPy"
    $cmd | ForEach-Object { Write-Host "    $_" }
    exit 0
}

& $VPy @cmd 2>&1 | Tee-Object -FilePath (Join-Path $NotesDir 'pipeline.log')
