import os
from dotenv import load_dotenv

load_dotenv()

ASR_ENGINE = os.getenv("ASR_ENGINE", "parakeet_v3")
MODEL_NAME = os.getenv("MODEL_NAME", "nvidia/parakeet-tdt-0.6b-v3")
SAMPLE_RATE = int(os.getenv("SAMPLE_RATE", "16000"))
CHANNELS = int(os.getenv("CHANNELS", "1"))
CHUNK_SECONDS = int(os.getenv("CHUNK_SECONDS", "3"))
PORT = int(os.getenv("PORT", "8000"))