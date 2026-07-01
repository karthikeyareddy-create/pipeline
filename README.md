# Hey-Tara Wake Word — Real-Time Pipelines

Self-contained bundle to run real-time **"hey tara"** wake-word detection on a
Raspberry Pi (or any Linux/Mac with a mic), using a **BCResNet** keyword-spotting
model. Two pipeline variants are included, differing only in the denoiser:

| Script | Pipeline | Denoiser |
|---|---|---|
| `pipeline.py` | Mic → **DeepFilterNet** → VAD → BCResNet | neural (DeepFilterNet3) |
| `denoiser-dsp.py` | Mic → **DSP spectral subtraction** → VAD → BCResNet | pure NumPy DSP |

**Recommended: `denoiser-dsp.py`** — lighter compute, less audio distortion, and
better detection in noise (see "Which one to use").

---

## 1. Contents

```
hey_tara_pipeline/
├── pipeline.py             # DeepFilterNet variant
├── denoiser-dsp.py         # DSP spectral-subtraction variant (recommended)
├── bcresnet_float32.tflite # the wake-word model (round-4, 40-mel)  <- used by default
├── bcresnet_int8.tflite    # quantized model (smaller; optional)
├── labels.json             # class map: {"hey_tara":0,"noise":1,"unknown":2}
├── audios/                 # response clips played on detection (6 mp3s)
└── README.md
```

Everything resolves **relative to this folder**, so run the scripts from inside it.

---

## 2. How it works

Audio flows through 4 stages, once per **80 ms frame**, continuously:

1. **Microphone** — 16 kHz mono, 80 ms blocks (1280 samples).
2. **Denoise** *(optional but on by default)* —
   - `pipeline.py`: **DeepFilterNet3** neural denoiser (runs at 48 kHz internally,
     resampled back to 16 kHz). Gentle mode (`--dfn-atten 6`) so it doesn't distort
     speech out of the model's trained range.
   - `denoiser-dsp.py`: **deferred-noise spectral subtraction** (pure NumPy). While
     VAD reports silence it learns the background noise spectrum; at speech onset it
     freezes that noise estimate and subtracts it from every speech frame (WOLA STFT).
3. **VAD (Silero)** — a speech gate. Detections are only accepted while speech is
   present. It's also the noise/speech switch the DSP denoiser needs.
4. **BCResNet detector** — the denoised (and raw) audio slides into a **1.4 s rolling
   window**, is turned into a **40-mel natural-log spectrogram** `[1,1,40,141]`, and
   run through the `.tflite` model → a **softmax confidence 0.0–1.0** for `hey_tara`.

**Dual-path scoring:** with a denoiser on, each frame is scored on **both** the
denoised window and the raw window, and the **max** is taken. This means the denoiser
can *rescue* noisy utterances but can never drag detection below the raw signal.

**Level-invariance:** the 1.4 s window is **peak-normalized to 0.8** before the model.
The round-4 model was trained on level-randomized speech, so this makes detection work
at any volume (quiet/far or loud/near) without causing false triggers on quiet noise.

**Detection + score:** when the confidence crosses `--threshold`, a detection opens a
~0.9 s **post-roll** window. During it the pipeline tracks the **peak** confidence, then:
- prints `** HEY TARA DETECTED **  score=<peak>` (the true peak, not the rising edge),
- saves the audio clip(s),
- plays a random response from `audios/`.
A 2 s cooldown prevents double-triggering on one word.

---

## 3. Requirements

**Hardware:** a microphone. (Developed on a Raspberry Pi 5 + Google voiceHAT / INMP441.)

**System packages (Linux):**
```bash
sudo apt-get install libportaudio2 ffmpeg
# libportaudio2 -> microphone (sounddevice);  ffmpeg -> ffplay (response playback)
```

**Python (3.9+):**
```bash
python -m venv env && source env/bin/activate

# All core deps at once:
pip install -r requirements.txt

# ...or manually. Core (both scripts need these):
pip install numpy sounddevice soundfile torch torchaudio ai_edge_litert

# ONLY for pipeline.py (DeepFilterNet). denoiser-dsp.py does NOT need these:
pip install deepfilternet soxr
```

See `requirements.txt` for pinned/tested versions (DeepFilterNet deps are commented
out there — uncomment them only if you want the `pipeline.py` neural denoiser).

**First run** downloads the Silero VAD model from the internet once (cached
afterward). If offline, run with `--no-vad` (note: the DSP denoiser needs VAD, so with
`--no-vad` it runs as passthrough).

`denoiser-dsp.py` needs **no extra packages** beyond the core — its denoiser is pure NumPy.

---

## 4. Running

From inside this folder:

```bash
# Recommended — DSP denoiser
python denoiser-dsp.py --threshold 0.5

# DeepFilterNet variant (needs deepfilternet + soxr installed)
python pipeline.py --threshold 0.5

# Without any denoising (lightest)
python pipeline.py --no-dfn --threshold 0.5
```

Say **"hey tara"** from ~20–40 cm away (see Troubleshooting on clipping).

### Common flags (both scripts)
| Flag | Default | Meaning |
|---|---|---|
| `--threshold` | 0.5 | Confidence (0–1) needed to trigger. Higher = fewer false triggers. |
| `--debug` | off | Print live `raw_peak` + `score` each frame (for tuning). |
| `--no-vad` | off | Disable Silero VAD gating. |
| `--no-audio` | off | Don't play a response clip. |
| `--no-save` | off | Don't save detected-audio clips. |
| `--device N` | auto | Mic device index (see `--list-devices`). |
| `--list-devices` | — | List audio input devices and exit. |
| `--model` / `--labels` | this folder | Override model / label paths. |

`pipeline.py` only: `--no-dfn` (disable DeepFilterNet), `--dfn-atten <dB>` (denoise
strength, default 6 = gentle; 0 = full strength).

---

## 5. Output

On each detection the pipeline saves ~3 s of audio (word centered, not cut off):

| Script | Folder | Files |
|---|---|---|
| `pipeline.py` (DFN on) | `detections/` | `det_<HHMMSS>_s<score>_raw.wav` + `_dfn.wav` |
| `pipeline.py --no-dfn` | `detections_nodfn/` | `det_<HHMMSS>_s<score>_nodfn.wav` |
| `denoiser-dsp.py` | `dsp_detections/` | `det_<HHMMSS>_s<score>_raw.wav` + `_denoised.wav` |

`raw` = untouched mic audio; `dfn`/`denoised` = after denoising. The `<score>` in the
name is the **peak confidence** (0–1). Compare `raw` vs denoised to hear the denoiser.

---

## 6. Model details

| | |
|---|---|
| Wake word | `hey_tara` (index 0) |
| Classes | `hey_tara` (0), `noise` (1), `unknown` (2) — softmax, sums to 1.0 |
| Input | `[1, 1, 40, 141]` — 40 mel bins, 1.4 s @ 16 kHz |
| Front end | MelSpectrogram(n_mels=40, n_fft=512, win=480, hop=160) → **natural log** `(mel+1e-6).log()`, peak-normalized to 0.8 |
| Files | `bcresnet_float32.tflite` (default), `bcresnet_int8.tflite` (smaller) |

The score is a **confidence 0.0–1.0**. A clear, close "hey tara" peaks ~0.9; weak/
marginal utterances ~0.3–0.4. The `--threshold` is just the cutoff on that 0–1 scale.

---

## 7. Which one to use

Measured on recorded clips (threshold 0.5, dual-path):

| Pipeline | Clean (9 clips) | Noisy (6 clips) | Denoise compute | Distortion |
|---|---|---|---|---|
| No denoise (`--no-dfn`) | 7/9 | 1/6 | none | none |
| DeepFilterNet (`pipeline.py`) | 7/9 | 3/6 | ~27–40 ms/chunk | high |
| **DSP (`denoiser-dsp.py`)** | 7/9 | **4/6** | **~1–2 ms/chunk** | low |

**Use `denoiser-dsp.py`** unless you have a specific reason for DeepFilterNet — it's
lighter, distorts less, and detects better in noise.

---

## 8. Troubleshooting

**Detects nothing even when you say it clearly.**
- **Don't shout / don't put your mouth on the mic** — this *clips* the audio (peaks hit
  1.0), which garbles it and the model reads it as noise. Speak normally from ~20–40 cm.
  This is the #1 cause. (Check with `--debug`: if `raw_peak` hits 1.000, you're clipping —
  lower the mic input gain in your OS mixer.)
- Only run **one** instance at a time — a leftover process holds the mic and the new one
  gets silence. Check: `pgrep -af "pipeline|denoiser-dsp"`.

**Wrong mic / "Error opening InputStream".**
- `python denoiser-dsp.py --list-devices`, then `--device <id>`.

**DeepFilterNet errors ("No module named 'df'").**
- `pip install deepfilternet soxr`, or just use `denoiser-dsp.py` (no such dependency).

**VAD hangs on first run.**
- It downloads Silero VAD once (needs internet). Offline → `--no-vad`.

**Too many / too few detections.**
- Raise `--threshold` (e.g. 0.6–0.7) to cut false triggers; lower (0.3–0.4) to catch
  weaker utterances. Real "hey tara"s peak ~0.8–0.98, weak ones ~0.35.
# pipeline
