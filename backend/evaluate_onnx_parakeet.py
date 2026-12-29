import time
import re
import onnx_asr
from jiwer import wer

print("Loading Parakeet (parakeet-tdt-0.6b-v3, INT8 ONNX on CPU)...")
model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", quantization="int8")

AUDIO_FILE = "sample.wav"
REFERENCE_TEXT = "May I see a valid photo ID and payment card please"

def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(text.split())

# Transcription + Latency measure karein
start_time = time.time()
raw_hypothesis = model.recognize(AUDIO_FILE)
latency = time.time() - start_time

ref_clean = normalize(REFERENCE_TEXT)
hyp_clean = normalize(raw_hypothesis)

error_rate = wer(ref_clean, hyp_clean)
accuracy = max(0.0, (1.0 - error_rate) * 100)

print("\n--- ONNX PARAKEET RESULTS ---")
print(f"Reference : {REFERENCE_TEXT}")
print(f"Predicted : {raw_hypothesis}")
print(f"Latency   : {latency:.2f} sec")
print(f"WER       : {error_rate * 100:.2f}%")
print(f"Accuracy  : {accuracy:.2f}%")