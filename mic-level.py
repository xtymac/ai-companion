"""Measure what the pipeline actually receives from Wave:3.

Reads the same WASAPI endpoint the pipeline uses (shared mode), so this is the
signal the VAD sees -- not OBS's copy, and not whatever a fader shows.
"""
import sys
import numpy as np
import sounddevice as sd

DUR = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
SR = 16000

# resolve by name, never by index -- indices renumber (trap #3)
dev = None
for i, d in enumerate(sd.query_devices()):
    if d["max_input_channels"] > 0 and "Wave:3" in d["name"] and "Mic In" in d["name"]:
        dev = i
        break
if dev is None:
    raise SystemExit("Wave:3 mic not found")

print(f"device [{dev}] {sd.query_devices(dev)['name']}")
print(f"recording {DUR:.0f}s -- TALK NOW, normal speaking distance and volume")

buf = sd.rec(int(DUR * SR), samplerate=SR, channels=1, dtype="float32", device=dev)
sd.wait()
x = buf[:, 0]


def db(v):
    return 20 * np.log10(max(float(v), 1e-9))


peak = db(np.abs(x).max())
rms = db(np.sqrt(np.mean(x**2)))

# per-100ms frames, to separate speech from the noise floor
fr = x[: len(x) // 1600 * 1600].reshape(-1, 1600)
fdb = np.array([db(np.sqrt(np.mean(f**2))) for f in fr])
floor = float(np.percentile(fdb, 10))
speech = float(np.percentile(fdb, 90))

print()
print(f"  peak         {peak:7.1f} dBFS")
print(f"  overall RMS  {rms:7.1f} dBFS")
print(f"  noise floor  {floor:7.1f} dBFS   (10th pct of 100ms frames)")
print(f"  speech level {speech:7.1f} dBFS   (90th pct)")
print(f"  SNR          {speech - floor:7.1f} dB")
print()

if peak <= -60:
    print("  VERDICT: DIGITAL SILENCE -- nothing is reaching the pipeline.")
elif abs(peak) < 0.1:
    print("  VERDICT: CLIPPING.")
elif peak > -3:
    print("  VERDICT: too hot -- back the gain off a few dB.")
elif peak < -18:
    print(f"  VERDICT: too quiet -- raise gain by about {int(-9 - peak)} dB.")
else:
    print("  VERDICT: level is in range (peak -18..-3 dBFS).")

if speech - floor < 20:
    print(f"  WARNING: SNR only {speech - floor:.0f} dB. Whisper misreads below ~20 dB.")
