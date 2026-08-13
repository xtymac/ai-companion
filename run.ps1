<#
.SYNOPSIS
  One-shot launcher for the local speech-to-speech pipeline.

.DESCRIPTION
  Loads a persona from mods/characters.json and starts the pipeline with it.

  This is the part the original tutorial got wrong, and it is worth being
  explicit about: upstream speech-to-speech NEVER READS characters.json. It has
  no idea the file exists. Shipping it next to the project and expecting a
  persona to appear does nothing at all -- you get upstream's default prompt,
  which is a generic assistant with a ~20-word target, and you spend an evening
  wondering why your companion keeps offering to help you with tasks.

  The persona only takes effect because this script reads the JSON and injects
  system_prompt through --init_chat_prompt. That injection is the integration.

.PARAMETER Character
  Key in mods/characters.json. Default 'snark'.

.PARAMETER InstallRoot
  Where .venv\, llama\, models\ and the speech-to-speech checkout live.
  Defaults to this repository's parent directory, which is the layout the
  tutorial builds. Override with -InstallRoot or $env:S2S_HOME.

.EXAMPLE
  pwsh -File run.ps1
  pwsh -File run.ps1 -Character companion
  pwsh -File run.ps1 -Headphones -Record
  pwsh -File run.ps1 -MinSilence 900
#>

[CmdletBinding()]
param(
    [string]$Character   = 'snark',
    [string]$InstallRoot = '',
    [string]$InName      = '',       # mic name substring, e.g. 'Wave:3'
    [string]$OutName     = '',       # speaker name substring, e.g. 'ULTRAGEAR'
    [int]$MinSilence     = 1200,
    [double]$Thresh      = 0.4,
    [switch]$Headphones,             # keep barge-in; no echo path on headphones
    [switch]$Record,                 # save each reply to voices\recordings\
    [switch]$Monitor,                # open an nvidia-smi -l 1 window
    [switch]$WhatIf                  # print the resolved command and exit
)

$ErrorActionPreference = 'Stop'

# --- paths: everything relative to this file, nothing user-specific ---------
$RepoRoot = $PSScriptRoot
if (-not $InstallRoot) {
    $InstallRoot = if ($env:S2S_HOME) { $env:S2S_HOME } else { Split-Path $RepoRoot -Parent }
}

$CharFile = Join-Path $RepoRoot 'mods\characters.json'
$StartPs1 = Join-Path $RepoRoot 'start.ps1'

foreach ($p in @($CharFile, $StartPs1)) {
    if (-not (Test-Path $p)) { throw "missing required file: $p" }
}

# --- load the persona -------------------------------------------------------
try {
    $all = Get-Content $CharFile -Raw -Encoding UTF8 | ConvertFrom-Json
} catch {
    throw "mods\characters.json is not valid JSON: $($_.Exception.Message)"
}

$char = $all.$Character
if (-not $char) {
    $available = ($all.PSObject.Properties.Name) -join ', '
    throw "character '$Character' not found in mods\characters.json. Available: $available"
}
foreach ($f in 'system_prompt', 'ref_audio', 'llm_model') {
    if (-not $char.$f) { throw "character '$Character' is missing required field '$f'" }
}

$SystemPrompt = $char.system_prompt
$LlmModel     = $char.llm_model

# ref_audio may be relative -- resolve against the repo so no absolute user
# path ever has to be written into characters.json.
$RefAudio = $char.ref_audio
if (-not [System.IO.Path]::IsPathRooted($RefAudio)) {
    $RefAudio = Join-Path $RepoRoot $RefAudio
}
$RefAudio = $RefAudio -replace '\\', '/'

# --- the reference transcript ----------------------------------------------
# MUST be word-for-word what the reference clip says. A mismatch raises no
# error; it silently degrades cloning quality. Upstream's default is an
# unrelated English paragraph, so leaving it alone is always wrong.
# Read from voices\reference.txt when present so the transcript lives next to
# the audio it describes.
$RefTextFile = Join-Path $RepoRoot 'voices\reference.txt'
if (Test-Path $RefTextFile) {
    $RefText = ((Get-Content $RefTextFile -Raw -Encoding UTF8) -replace '\s+', ' ').Trim()
} else {
    $RefText = 'This is a short sample of my voice, recorded so the model has something to clone.'
}

# --- persona sanity checks: every one of these failed silently during the build
$warn = @()
if ($SystemPrompt -notmatch '/no_think') {
    $warn += "system_prompt has no '/no_think' -- Qwen3 may return empty content and play silence"
}
if ($SystemPrompt -notmatch '(?i)sentence|word') {
    $warn += "system_prompt sets no length cap -- TTS will read for 30 seconds straight"
}
if ($SystemPrompt -notmatch '(?i)markdown') {
    $warn += "system_prompt does not ban markdown -- TTS pronounces asterisks literally"
}
if (-not (Test-Path $RefAudio)) {
    $warn += "reference audio not found: $RefAudio  (see voices\README.md)"
}
if (-not (Test-Path $RefTextFile)) {
    $warn += "voices\reference.txt missing -- using a placeholder transcript, which will degrade cloning"
}

# --- banner -----------------------------------------------------------------
Write-Host ''
Write-Host "  character   : $Character ($($char.label))" -ForegroundColor Cyan
Write-Host "  llm_model   : $LlmModel"
Write-Host "  ref_audio   : $RefAudio"
Write-Host "  install root: $InstallRoot"
Write-Host "  output      : $(if ($Headphones) {'headphones - barge-in ON'} else {'speakers - mic muted while she speaks'})"
Write-Host "  min_silence : $MinSilence ms   thresh: $Thresh"
Write-Host "  recording   : $(if ($Record) {'ON -> voices\recordings\'} else {'off'})"
Write-Host ''
Write-Host '  --- system_prompt being injected ---------------------------' -ForegroundColor DarkCyan
Write-Host $SystemPrompt -ForegroundColor DarkGray
Write-Host ("  --- {0} chars ----------------------------------------------" -f $SystemPrompt.Length) -ForegroundColor DarkCyan
Write-Host ''
Write-Host '  --- ref_text the pipeline will receive ---------------------' -ForegroundColor DarkCyan
Write-Host "  $RefText"
Write-Host ("  --- {0} chars, {1} words -----------------------------------" -f `
    $RefText.Length, ($RefText -split '\s+').Count) -ForegroundColor DarkCyan
Write-Host ''
foreach ($w in $warn) { Write-Host "  ! $w" -ForegroundColor Yellow }
if ($warn) { Write-Host '' }

# --- assemble arguments for start.ps1 ---------------------------------------
$fwd = @(
    '-InstallRoot',  $InstallRoot
    '-SystemPrompt', $SystemPrompt
    '-RefAudio',     $RefAudio
    '-RefText',      $RefText
    '-LlmModel',     $LlmModel
    '-Thresh',       "$Thresh"
    '-MinSilence',   "$MinSilence"
    # CRITICAL. With live transcription on (upstream default) the turn-end rule
    # is live_transcription_min_silence_ms and -MinSilence is silently ignored.
    '-NoLiveTranscription'
)

if ($InName)  { $fwd += @('-InName',  $InName) }
if ($Headphones) {
    # No acoustic path back to the mic, so interrupting her is safe.
    if ($OutName) { $fwd += @('-OutName', $OutName) }
} else {
    # On open speakers her voice re-enters the mic, VAD opens a new turn, and
    # she starts answering herself. Muting the mic during playback makes that
    # structurally impossible. Cost: you cannot interrupt her.
    if ($OutName) { $fwd += @('-OutName', $OutName) }
    $fwd += '-BlockMic'
}
if ($Record)      { $fwd += '-Record' }
if (-not $Monitor) { $fwd += '-NoMonitor' }
if ($WhatIf)      { $fwd += '-WhatIf' }

& pwsh -NoProfile -File $StartPs1 @fwd
exit $LASTEXITCODE
