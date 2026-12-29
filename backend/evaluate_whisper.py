import time
import re
import wave
import numpy as np
from faster_whisper import WhisperModel
from jiwer import wer

print("Loading faster-whisper (small.en, int8 on CPU)...")
model = WhisperModel(
    "small.en",
    device="cpu",
    compute_type="int8",
    cpu_threads=4,
)

AUDIO_FILE = "sample.wav"
REFERENCE_TEXT = "May I see a valid photo ID and payment card please"

def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(text.split())

def load_wav_16k(path: str) -> np.ndarray:
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        pcm = wf.readframes(wf.getnframes())

    audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)

    # Agar sample rate 16000Hz nahi hai (Windows TTS 22050Hz banata hai), toh resample karein
    if sr != 16000:
        new_len = int(len(audio) * 16000 / sr)
        audio = np.interp(
            np.linspace(0, len(audio) - 1, new_len),
            np.arange(len(audio)),
            audio,
        ).astype(np.float32)

    return audio

audio_array = load_wav_16k(AUDIO_FILE)

start_time = time.time()
segments, _ = model.transcribe(
    audio_array,
    language="en",
    beam_size=1,
    vad_filter=True,
    condition_on_previous_text=False,
)
raw_hypothesis = " ".join(seg.text.strip() for seg in segments).strip()
latency = time.time() - start_time

ref_clean = normalize(REFERENCE_TEXT)
hyp_clean = normalize(raw_hypothesis)

error_rate = wer(ref_clean, hyp_clean)
accuracy = max(0.0, (1.0 - error_rate) * 100)

print("\n--- FASTER-WHISPER RESULTS ---")
print(f"Reference : {REFERENCE_TEXT}")
print(f"Predicted : {raw_hypothesis}")
print(f"Latency   : {latency:.2f} sec")
print(f"WER       : {error_rate * 100:.2f}%")
print(f"Accuracy  : {accuracy:.2f}%")