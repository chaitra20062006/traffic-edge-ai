"""
siren_detection.py
------------------
Optional audio-based ambulance siren detection.

Uses the system microphone to listen for frequencies in the
typical ambulance siren range (700 – 1600 Hz).

If librosa / sounddevice are not installed, this module
degrades gracefully and always returns False.
"""

import threading
import numpy as np

# ── Optional imports ───────────────────────────────────────────────────────────
try:
    import sounddevice as sd
    import librosa
    AUDIO_AVAILABLE = True
except ImportError:
    AUDIO_AVAILABLE = False
    print("[Siren] librosa/sounddevice not found – siren detection disabled.")

# ── Siren frequency band ───────────────────────────────────────────────────────
SIREN_FREQ_LOW  = 700    # Hz
SIREN_FREQ_HIGH = 1600   # Hz
ENERGY_THRESHOLD = 0.15  # fraction of total energy in siren band

SAMPLE_RATE   = 22050    # Hz
BUFFER_SECS   = 1        # seconds to analyse per window


class SirenDetector:
    """
    Background thread that continuously listens to the microphone
    and sets a flag when a siren is detected.

    Usage
    -----
    detector = SirenDetector()
    detector.start()

    # In your main loop:
    if detector.siren_detected:
        ...

    detector.stop()
    """

    def __init__(self):
        self.siren_detected = False
        self._running = False
        self._thread  = None
        self._buffer  = np.zeros(SAMPLE_RATE * BUFFER_SECS, dtype=np.float32)
        self._lock    = threading.Lock()

    def start(self):
        if not AUDIO_AVAILABLE:
            return
        self._running = True
        self._thread  = threading.Thread(target=self._listen_loop, daemon=True)
        self._thread.start()
        print("[Siren] Listening on default microphone …")

    def stop(self):
        self._running = False

    # ── Internal ───────────────────────────────────────────────────────────────

    def _listen_loop(self):
        """Continuously capture audio and analyse it."""
        block_size = int(SAMPLE_RATE * BUFFER_SECS)
        try:
            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=block_size,
                callback=self._audio_callback,
            ):
                while self._running:
                    sd.sleep(int(BUFFER_SECS * 1000))
        except Exception as e:
            print(f"[Siren] Audio error: {e}")

    def _audio_callback(self, indata, frames, time_info, status):
        """Called by sounddevice on each audio block."""
        samples = indata[:, 0]  # mono

        # FFT magnitude spectrum
        fft_mag  = np.abs(np.fft.rfft(samples))
        freqs    = np.fft.rfftfreq(len(samples), d=1.0 / SAMPLE_RATE)

        # Energy in siren band vs total energy
        siren_mask   = (freqs >= SIREN_FREQ_LOW) & (freqs <= SIREN_FREQ_HIGH)
        siren_energy = np.sum(fft_mag[siren_mask] ** 2)
        total_energy = np.sum(fft_mag ** 2) + 1e-9

        ratio = siren_energy / total_energy
        detected = ratio > ENERGY_THRESHOLD

        with self._lock:
            self.siren_detected = detected

        if detected:
            print(f"[Siren] 🚨 Siren detected! Band energy ratio: {ratio:.3f}")
