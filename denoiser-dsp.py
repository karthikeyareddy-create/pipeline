"""
Real-time wake word detection pipeline (BCResNet variant).

  Microphone -> [deferred-noise spectral subtraction (denoise)] -> [Silero VAD (speech gate)] -> BCResNet (detect)

The wake-word detector is the local BCResNet *.tflite* model (round-4: 40-mel,
natural-log front end), run via the LiteRT runtime — the same model and Log-Mel
frontend as pipeline.py / litert_mic.py.

On each accepted wake word it plays a random response clip from ./audios.

Denoising is ALWAYS on here (Mic -> Denoise -> VAD -> BCResNet). The denoiser is the
paper's deferred-noise spectral subtraction: pure NumPy DSP (no model, no external
package), running entirely at 16 kHz. While VAD reports no speech it keeps a rolling
noise reference; at speech onset it freezes that noise spectrum and subtracts it from
every speech frame. Silero VAD is also on by default (disable with --no-vad); the
denoiser needs it as the noise/speech switch.

On each detection it saves the raw and post-denoise audio to ./dsp_detections/.

Usage:
    python denoiser-dsp.py                       # Mic -> Denoise -> VAD -> BCResNet
    python denoiser-dsp.py --threshold 0.6       # custom threshold
    python denoiser-dsp.py --no-vad              # skip VAD gating
    python denoiser-dsp.py --no-audio            # don't play a response clip
    python denoiser-dsp.py --device 1            # select mic device
    python denoiser-dsp.py --list-devices        # list audio devices
"""
import argparse
import glob
import json
import os
import queue
import random
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
import torch
import torchaudio
from ai_edge_litert.interpreter import Interpreter

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).parent
MIC_SR = 16000
PROC_CHUNK = 1280       # 80 ms at 16 kHz — audio frame size fed through the pipeline
VAD_CHUNK = 512         # 32 ms at 16 kHz — Silero VAD frame
VAD_HOLD_MS = 800       # keep speech_active this long after VAD says "end"
COOLDOWN_SEC = 2.0      # suppress duplicate detections within this window
AUDIO_DIR = ROOT / "audios"
SAVE_DIR = ROOT / "dsp_detections"      # saves (raw + denoised) go here
SAVE_SEC = 3.0                   # seconds of audio saved per detection
SAVE_SAMPLES = int(MIC_SR * SAVE_SEC)
POST_ROLL_SEC = 1.0              # keep recording this long AFTER a detection before
POST_ROLL_FRAMES = round(POST_ROLL_SEC * MIC_SR / PROC_CHUNK)  # saving, so the wake
#                                  word isn't stuck (cut off) at the very end of the clip.

# --- Deferred-noise spectral subtraction (paper denoiser) defaults ---
NOISE_WINDOW_MS = 800   # rolling pre-speech noise reference (paper's deferred-noise idea)
SS_ALPHA = 2.0          # over-subtraction factor applied to the noise estimate
SS_BETA = 0.02          # spectral floor: min fraction of original magnitude retained
STFT_WIN = 512          # analysis/synthesis window for the overlap-add denoiser (32 ms)
STFT_HOP = 256          # 50% overlap -> Hann satisfies the constant-overlap-add (COLA) condition

# --- BCResNet front-end (must match ROUND-4 training: bcresnet_qc.py / train_qc.py) ---
# r4 uses 40 mels + natural-log (NOT 80 mels + AmplitudeToDB).
CLIP_DURATION = 1.4
N_MELS = 40
N_FFT = 512
WIN = 480
HOP = 160
CLIP_SAMPLES = int(MIC_SR * CLIP_DURATION)   # 22400 — rolling window length

DEFAULT_MODEL = str(ROOT / "bcresnet_float32.tflite")
DEFAULT_LABELS = str(ROOT / "labels.json")


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


class Denoiser:
    """Deferred-noise spectral-subtraction denoiser (paper implementation, inlined).

    Single-mic realization of the paper's multi-microphone adaptive noise-cancellation
    idea: while VAD reports no speech, the most recent NOISE_WINDOW_MS of audio is kept
    as a rolling noise reference; at speech onset its average magnitude spectrum N(f) is
    frozen and spectral-subtracted from every speech frame inside a sqrt-Hann weighted
    overlap-add (WOLA) STFT  ->  |X| = max(|Y| - alpha*N, beta*|Y|), phase preserved.

    Pure NumPy DSP — no model, no external package. Runs entirely at 16 kHz (no
    resampling). VAD state drives it, so it must be told whether the current chunk is
    speech.

    Usage:  d = Denoiser(); clean16 = d.denoise(chunk16, speech_active)
    """

    def __init__(self, alpha=SS_ALPHA, beta=SS_BETA, noise_ms=NOISE_WINDOW_MS):
        self.alpha = alpha
        self.beta = beta
        self.noise_spectrum = None          # frozen N(f) for the current utterance
        self._prev_speech_active = False
        self.noise_frames = max(1, round(noise_ms * MIC_SR / 1000 / PROC_CHUNK))
        self.noise_history = deque(maxlen=self.noise_frames)   # rolling pre-speech audio

        # Weighted overlap-add (WOLA) STFT state. sqrt-Hann on both analysis and
        # synthesis so awin*swin = Hann, which at 50% overlap sums to 1 (perfect
        # reconstruction at unity gain, smooth frame edges when the gain is modified).
        _n = np.arange(STFT_WIN)
        _hann = 0.5 - 0.5 * np.cos(2.0 * np.pi * _n / STFT_WIN)   # periodic Hann
        self._awin = np.sqrt(_hann).astype(np.float64)
        self._swin = self._awin
        # Prime the input buffer with (win - hop) zeros so every chunk in yields the
        # same number of denoised samples out (a fixed win-hop = 16 ms latency).
        self._stft_in = np.zeros(STFT_WIN - STFT_HOP, dtype=np.float64)
        self._ola = np.zeros(STFT_WIN, dtype=np.float64)         # overlap-add accumulator

    def _compute_noise_spectrum(self):
        """Average windowed-STFT magnitude over the buffered pre-speech audio -> N(f).

        Uses the same STFT_WIN/awin as the denoiser so N(f) lines up bin-for-bin.
        """
        if not self.noise_history:
            return None
        noise = np.concatenate(list(self.noise_history))
        mags = [
            np.abs(np.fft.rfft(noise[i:i + STFT_WIN] * self._awin))
            for i in range(0, len(noise) - STFT_WIN + 1, STFT_HOP)
        ]
        if not mags:
            return None
        return np.mean(mags, axis=0)

    def _stft_denoise(self, frame: np.ndarray) -> np.ndarray:
        """Streaming WOLA spectral subtraction.

        Runs continuously over the stream with a sqrt-Hann analysis/synthesis window
        and 50% overlap-add, so frame edges blend smoothly (no block-boundary clicks).
        When self.noise_spectrum is set (during speech) each STFT frame is spectral-
        subtracted; otherwise the gain is unity and the window pair reconstructs the
        input exactly.
        """
        self._stft_in = np.concatenate([self._stft_in, frame.astype(np.float64)])
        out_hops = []
        while len(self._stft_in) >= STFT_WIN:
            seg = self._stft_in[:STFT_WIN]
            self._stft_in = self._stft_in[STFT_HOP:]
            spectrum = np.fft.rfft(seg * self._awin)
            if self.noise_spectrum is not None:
                mag = np.abs(spectrum)
                phase = np.angle(spectrum)
                clean_mag = np.maximum(mag - self.alpha * self.noise_spectrum,
                                       self.beta * mag)
                spectrum = clean_mag * np.exp(1j * phase)
            y = np.fft.irfft(spectrum, n=STFT_WIN) * self._swin
            self._ola += y
            out_hops.append(self._ola[:STFT_HOP].copy())
            self._ola = np.concatenate([self._ola[STFT_HOP:], np.zeros(STFT_HOP)])
        if out_hops:
            return np.concatenate(out_hops).astype(np.float32)
        return np.zeros(0, dtype=np.float32)

    def denoise(self, audio_float: np.ndarray, speech_active: bool) -> np.ndarray:
        """16 kHz chunk in -> denoised 16 kHz out.

        Idle (no speech): accumulate the noise reference; STFT runs at unity gain.
        Speech onset: freeze N(f) from the buffered pre-speech window.
        During speech: spectral-subtract the frozen N(f) inside the WOLA STFT.
        """
        frame = np.asarray(audio_float, dtype=np.float32)
        if speech_active:
            if not self._prev_speech_active:        # non-speech -> speech transition
                self.noise_spectrum = self._compute_noise_spectrum()
        else:
            self.noise_history.append(frame.copy())  # rolling pre-speech reference
            self.noise_spectrum = None
        self._prev_speech_active = speech_active
        return self._stft_denoise(frame)


class WakeWordPipeline:
    def __init__(self, threshold=0.3, model_path=DEFAULT_MODEL, labels_path=DEFAULT_LABELS,
                 use_vad=True, play_audio=True, device=None,
                 norm_peak=0.8, save=True, debug=False):
        self.threshold = threshold
        self.norm_peak = norm_peak
        self.save = save
        self.debug = debug
        self.use_dfn = True          # DSP denoiser is always on in this variant
        self.use_vad = use_vad
        self.mic_device = device
        self.running = False
        self.audio_queue = queue.Queue()
        self.speech_active = not use_vad
        self.vad_end_time = 0.0
        self.last_detection_time = 0.0

        # Rolling 1.4 s buffers of 16 kHz audio for BCResNet.
        # `rolling`     = denoised path (or raw if DFN off); `rolling_raw` = always raw.
        self.rolling = np.zeros(CLIP_SAMPLES, dtype=np.float32)
        self.rolling_raw = np.zeros(CLIP_SAMPLES, dtype=np.float32)

        # Longer (SAVE_SEC) rolling buffers used ONLY to write detected clips to disk.
        self.save_raw = np.zeros(SAVE_SAMPLES, dtype=np.float32)   # always raw mic audio
        self.save_dfn = np.zeros(SAVE_SAMPLES, dtype=np.float32)   # denoised (when DFN on)
        self.pending_save = 0        # frames left in the post-roll window after a detection
        self.pending_peak = 0.0      # PEAK (true) score tracked across that window
        self.pending_time = ""
        if self.save:
            SAVE_DIR.mkdir(exist_ok=True)

        # --- Silero VAD (optional) ---
        if use_vad:
            print("Loading Silero VAD...")
            vad_model, vad_utils = torch.hub.load(
                "snakers4/silero-vad", "silero_vad", trust_repo=True
            )
            self.vad_model = vad_model
            VADIterator = vad_utils[3]
            self.vad_iterator = VADIterator(
                vad_model, sampling_rate=MIC_SR, threshold=0.5,
                min_silence_duration_ms=300,
            )
            print("  VAD ready")

        # --- Denoiser (paper deferred-noise spectral subtraction; always on) ---
        if not use_vad:
            print("  [warn] denoiser needs VAD as the noise/speech switch; "
                  "with --no-vad it runs as passthrough.")
        print("Loading deferred-noise spectral-subtraction denoiser...")
        self.denoiser = Denoiser(alpha=SS_ALPHA, beta=SS_BETA, noise_ms=NOISE_WINDOW_MS)
        noise_ms = self.denoiser.noise_frames * PROC_CHUNK / MIC_SR * 1000
        print(f"  Denoiser ready (WOLA STFT @ {MIC_SR} Hz, "
              f"noise window {noise_ms:.0f} ms, alpha={SS_ALPHA}, beta={SS_BETA})")

        # --- BCResNet detector (LiteRT) ---
        print("Loading BCResNet model (LiteRT)...")
        with open(labels_path) as f:
            self.labels = json.load(f)
        bg = {"unknown", "noise", "silence", "_background_noise_"}
        self.wakeword_class = next(
            (c for c in self.labels if c.lower() not in bg), list(self.labels)[0]
        )
        self.wakeword_idx = self.labels[self.wakeword_class]
        self.interp = Interpreter(model_path=model_path)
        self.interp.allocate_tensors()
        self.in_det = self.interp.get_input_details()[0]
        self.out_det = self.interp.get_output_details()[0]
        self.melspec = torchaudio.transforms.MelSpectrogram(
            sample_rate=MIC_SR, n_mels=N_MELS, n_fft=N_FFT, win_length=WIN, hop_length=HOP
        )
        # r4 frontend uses natural log (mel+1e-6).log(), NOT AmplitudeToDB.
        print(f"  BCResNet ready (wake word: '{self.wakeword_class}', idx {self.wakeword_idx})")

        # --- Response audio clips ---
        self.clips = []
        self.player = None
        if play_audio:
            exts = ("*.mp3", "*.wav", "*.ogg", "*.flac", "*.m4a")
            self.clips = sorted(f for e in exts for f in glob.glob(str(AUDIO_DIR / e)))
            self.player = "ffplay" if shutil.which("ffplay") else (
                "aplay" if shutil.which("aplay") else None)
            if not self.clips:
                print(f"  [warn] no clips in {AUDIO_DIR} — no audio response.")
            elif self.player is None:
                print("  [warn] no ffplay/aplay — no audio response.")
                self.clips = []
            else:
                print(f"  Response: {len(self.clips)} clip(s) via {self.player}")

    # ---- stages ----
    def _is_speech(self) -> bool:
        if not self.use_vad:
            return True
        if self.speech_active:
            return True
        return (time.monotonic() - self.vad_end_time) < VAD_HOLD_MS / 1000.0

    def _update_vad(self, audio_float: np.ndarray):
        for i in range(0, len(audio_float) - VAD_CHUNK + 1, VAD_CHUNK):
            result = self.vad_iterator(torch.from_numpy(audio_float[i:i + VAD_CHUNK]))
            if result is not None:
                if "start" in result:
                    self.speech_active = True
                elif "end" in result:
                    self.speech_active = False
                    self.vad_end_time = time.monotonic()

    def _denoise(self, audio_float: np.ndarray) -> np.ndarray:
        if not self.use_dfn:
            return audio_float
        # Paper denoiser is VAD-driven and 16 kHz in/out — no resampling.
        return self.denoiser.denoise(audio_float, self.speech_active)

    def _bcresnet_score(self, buf) -> float:
        """Run the BCResNet (round-4) model on a given 1.4 s buffer."""
        # PEAK-NORMALIZE the buffer to ~0.8 to match round-4 training (speech levels
        # were randomized 0.65-0.95). This makes detection LEVEL-INVARIANT: a quiet or
        # far "hey tara" is lifted into the trained range, so recall holds at any
        # volume. Because r4's NOISE class was also trained loud, normalizing quiet
        # background does NOT cause false positives (verified: noise FP 0%) — unlike
        # the r3 model, where this same step blasted noise up and caused false fires.
        peak = float(np.abs(buf).max())
        if peak > 1e-4:
            buf = buf / peak * self.norm_peak
        wav = torch.from_numpy(buf).unsqueeze(0)
        x = (self.melspec(wav) + 1e-6).log().unsqueeze(0).numpy()   # natural log; [1,1,40,141]
        if self.in_det["dtype"] == np.int8:
            scale, zp = self.in_det["quantization"]
            x = (x / scale + zp).astype(np.int8)
        else:
            x = x.astype(np.float32)
        self.interp.set_tensor(self.in_det["index"], x)
        self.interp.invoke()
        out = self.interp.get_tensor(self.out_det["index"])
        if self.out_det["dtype"] == np.int8:
            scale, zp = self.out_det["quantization"]
            out = (out.astype(np.float32) - zp) * scale
        return float(softmax(out[0])[self.wakeword_idx])

    def _feed(self, frame: np.ndarray):
        # slide the new (denoised, if DFN on) frame into the rolling buffer
        n = len(frame)
        self.rolling[:-n] = self.rolling[n:]
        self.rolling[-n:] = frame
        # long denoised save-buffer (only meaningful when DFN is on)
        if self.save and self.use_dfn:
            self.save_dfn[:-n] = self.save_dfn[n:]
            self.save_dfn[-n:] = frame

        # DUAL-PATH: with DFN on, score BOTH the denoised window and the raw window
        # and take the max. DFN can reshape clean speech out of the model's trained
        # distribution (tanking recall), so the raw path guarantees we never score
        # below raw; meanwhile the DFN path can rescue genuinely noisy utterances.
        score = self._bcresnet_score(self.rolling)
        if self.use_dfn:
            score = max(score, self._bcresnet_score(self.rolling_raw))
        if self.debug:
            peak = float(np.abs(self.rolling_raw if self.use_dfn else self.rolling).max())
            print(f"\r  raw_peak={peak:6.3f}  norm->{self.norm_peak:.2f}  score={score:5.3f}   ",
                  end="", flush=True)
        # While a detection window is open, keep the PEAK score seen — the trigger
        # frame is only the rising edge (~=threshold); the real peak comes a few
        # frames later. Tracking the max over the post-roll gives the true confidence.
        if self.pending_save > 0:
            self.pending_peak = max(self.pending_peak, score)

        if score >= self.threshold:
            now = time.monotonic()
            in_cooldown = (now - self.last_detection_time) < COOLDOWN_SEC
            if self._is_speech() and not in_cooldown and self.pending_save == 0:
                self.last_detection_time = now
                self.pending_time = time.strftime("%H:%M:%S")
                self.pending_peak = score          # start the peak at the trigger value
                # Hold for POST_ROLL_FRAMES: lets the score peak, and keeps recording
                # ~1s AFTER the word so the saved clip isn't cut off at the end.
                self.pending_save = POST_ROLL_FRAMES

        # After the post-roll window: report the PEAK score, then save + respond.
        if self.pending_save > 0:
            self.pending_save -= 1
            if self.pending_save == 0:
                print(f"  [{self.pending_time}] ** HEY TARA DETECTED **  "
                      f"score={self.pending_peak:.4f}", flush=True)
                if self.save:
                    self._save_detection(self.pending_peak)
                if self.clips:
                    self._play_response()

    def _save_detection(self, score: float):
        """Write the last SAVE_SEC seconds of audio for this detection: the raw mic
        audio and the post-denoise audio, both into dsp_detections/.
            ..._raw.wav       raw mic audio
            ..._denoised.wav  after DSP spectral-subtraction denoising"""
        # Short name: time-of-day + 2-decimal score, e.g. det_123147_s0.81_raw.wav
        base = f"det_{time.strftime('%H%M%S')}_s{score:.2f}"
        try:
            sf.write(str(SAVE_DIR / f"{base}_raw.wav"), self.save_raw, MIC_SR)
            sf.write(str(SAVE_DIR / f"{base}_denoised.wav"), self.save_dfn, MIC_SR)
            print(f"          saved -> {SAVE_DIR.name}/{base}_raw.wav + _denoised.wav", flush=True)
        except Exception as e:
            print(f"          [save error] {e}", flush=True)

    def _play_response(self):
        """Play a random response clip (blocking), then flush buffered audio so we
        don't re-trigger on our own playback."""
        clip = random.choice(self.clips)
        cmd = (["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", clip]
               if self.player == "ffplay" else ["aplay", "-q", clip])
        try:
            subprocess.run(cmd, check=False)
        except Exception as e:
            print(f"  [audio] playback error: {e}")
        with self.audio_queue.mutex:
            self.audio_queue.queue.clear()
        self.rolling[:] = 0.0
        self.rolling_raw[:] = 0.0
        self.save_raw[:] = 0.0
        self.save_dfn[:] = 0.0

    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            print(f"  [mic] {status}", flush=True)
        self.audio_queue.put(indata[:, 0].copy())

    def _process_loop(self):
        clean_buffer = np.array([], dtype=np.float32)
        while self.running:
            try:
                chunk = self.audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            # Always slide the RAW chunk into the raw buffer (dual-path).
            if self.use_dfn:
                nr = len(chunk)
                self.rolling_raw[:-nr] = self.rolling_raw[nr:]
                self.rolling_raw[-nr:] = chunk
            # Long raw save-buffer (always, for writing detected clips).
            if self.save:
                nc = len(chunk)
                self.save_raw[:-nc] = self.save_raw[nc:]
                self.save_raw[-nc:] = chunk
            clean = self._denoise(chunk)
            if not len(clean):
                continue
            clean_buffer = np.concatenate([clean_buffer, clean])
            while len(clean_buffer) >= PROC_CHUNK:
                frame = clean_buffer[:PROC_CHUNK]
                clean_buffer = clean_buffer[PROC_CHUNK:]
                if self.use_vad:
                    self._update_vad(frame)
                self._feed(frame)

    def run(self):
        stages = ["Mic"]
        if self.use_dfn:
            stages.append("DFN")
        if self.use_vad:
            stages.append("VAD")
        stages.append("BCResNet")

        print(f"\nPipeline: {' -> '.join(stages)}")
        print(f"Threshold: {self.threshold}")
        print("Say 'Hey Tara' to test. Ctrl+C to stop.\n")

        self.running = True
        proc_thread = threading.Thread(target=self._process_loop, daemon=True)
        proc_thread.start()
        try:
            with sd.InputStream(samplerate=MIC_SR, channels=1, dtype="float32",
                                blocksize=PROC_CHUNK, device=self.mic_device,
                                callback=self._audio_callback):
                print("Listening...\n")
                while True:
                    time.sleep(0.1)
        except KeyboardInterrupt:
            print("\nStopping...")
        finally:
            self.running = False
            proc_thread.join(timeout=2)


def main():
    ap = argparse.ArgumentParser(description="Real-time Hey Tara wake word pipeline (BCResNet)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--norm-peak", dest="norm_peak", type=float, default=0.8,
                    help="Peak-normalize the 1.4s buffer to this level before the model (r4 level-invariance fix).")
    ap.add_argument("--debug", action="store_true",
                    help="Print live mic raw peak + score")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--labels", default=DEFAULT_LABELS)
    ap.add_argument("--no-vad", action="store_true", help="Skip Silero VAD gating")
    ap.add_argument("--no-audio", action="store_true", help="Don't play a response clip on detection")
    ap.add_argument("--no-save", action="store_true",
                    help="Don't save detected audio clips (saved by default to dsp_detections/: raw + denoised)")
    ap.add_argument("--device", type=int, default=None, help="Mic device index")
    ap.add_argument("--list-devices", action="store_true", help="List audio devices and exit")
    args = ap.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    WakeWordPipeline(
        threshold=args.threshold,
        model_path=args.model,
        labels_path=args.labels,
        use_vad=not args.no_vad,
        play_audio=not args.no_audio,
        device=args.device,
        norm_peak=args.norm_peak,
        save=not args.no_save,
        debug=args.debug,
    ).run()


if __name__ == "__main__":
    main()
