import time
import re
import onnx_asr
from jiwer import wer

print("Loading Parakeet (nemo-parakeet-tdt-0.6b-v3, INT8 ONNX on CPU)...")
model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", quantization="int8")

AUDIO_FILE = "paragraph_sample.wav"
REFERENCE_TEXT = (
    "Good evening, welcome to the hotel. Do you have a reservation under your name? "
    "Yes, my name is Rahul Sharma and I booked a deluxe room for two nights. "
    "May I see a valid photo ID and a payment card please? "
    "Sure, my card number is 4532 8910 2234 5678 and my home address is 124 Green Park Avenue. "
    "Thank you. Breakfast is served from 6:30 AM to 9:30 AM in the lobby. "
    "Is there anything else I can assist you with during your stay?"
)
def normalize(text: str) -> str:
    text = text.lower()
    text = text.replace("-", " ")  # Hyphen ko space bana do taaki 4532-8910... alag words bane
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(text.split())

start_time = time.time()
raw_hypothesis = model.recognize(AUDIO_FILE)
latency = time.time() - start_time

ref_clean = normalize(REFERENCE_TEXT)
hyp_clean = normalize(raw_hypothesis)

error_rate = wer(ref_clean, hyp_clean)
accuracy = max(0.0, (1.0 - error_rate) * 100)

print("\n--- PARAGRAPH BENCHMARK RESULTS ---")
print(f"Latency   : {latency:.2f} sec")
print(f"WER       : {error_rate * 100:.2f}%")
print(f"Accuracy  : {accuracy:.2f}%")
print(f"\nPredicted :\n{raw_hypothesis}")