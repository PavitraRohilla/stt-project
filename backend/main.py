import asyncio
import re
import subprocess
import requests
import spacy
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

import config

# Colab GPU Parakeet API URL (Ngrok static domain)
COLAB_API_URL = "https://slouchy-familiar-reattach.ngrok-free.dev/transcribe"

# Reusable HTTP session (avoids creating a new SSL connection on every chunk)
session = requests.Session()
session.headers.update({"ngrok-skip-browser-warning": "true"})

# Lightweight NLP model for detecting names and locations
nlp = spacy.load("en_core_web_sm")

# Regex for card/account numbers written as digits (4+ digits to catch split chunks)
CARD_DIGIT_PATTERN = re.compile(r"\b(?:\d[ -]*?){4,19}\b")

# Regex for card/account numbers transcribed as spoken English words
NUMBER_WORDS = (
    r"(?:zero|oh|one|two|three|four|five|six|seven|eight|nine|"
    r"ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred)"
)
CARD_WORD_PATTERN = re.compile(
    rf"\b(?:{NUMBER_WORDS}[\s,-]+){{3,}}{NUMBER_WORDS}\b",
    re.IGNORECASE,
)

# Regex for common address phrases and keywords (supports both digits and words)
ADDRESS_PATTERN = re.compile(
    r"\b(?:(?:my\s+)?address\s+is|i\s+live\s+(?:at|in)|located\s+at)\s+[^.,!?]+|"
    r"\b(?:house|flat|plot|sector|block|ward|street|st|road|rd|lane|ln|avenue|ave|nagar|colony|enclave|vihar|marg|chowk)\s*(?:no\.?|number)?\s*[a-zA-Z0-9-]+",
    re.IGNORECASE,
)

# Regex to catch capitalized names immediately following greetings (e.g., "Hello, Emily")
GREETING_NAME_PATTERN = re.compile(
    r"\b(hello|hi|hey|dear|welcome)\s*,?\s+([A-Z][a-z]+)\b"
)


def mask_sensitive_info(text: str) -> str:
    """Masks human names, card numbers (digits and spoken words), and addresses with '****'."""
    if not text:
        return text

    # 1. Mask digit-based card/number sequences
    masked = CARD_DIGIT_PATTERN.sub("****", text)

    # 2. Mask spoken-word number sequences
    masked = CARD_WORD_PATTERN.sub("****", masked)

    # 3. Mask address keywords and phrases
    masked = ADDRESS_PATTERN.sub("****", masked)

    # 4. Mask names and locations using spaCy NER
    doc = nlp(masked)
    spans = [
        (ent.start_char, ent.end_char)
        for ent in doc.ents
        if ent.label_ in {"PERSON", "GPE", "LOC", "FAC"}
    ]
    # Replace in reverse order so character indices remain valid
    for start, end in sorted(spans, key=lambda x: x[0], reverse=True):
        masked = masked[:start] + "****" + masked[end:]

    # 5. Mask capitalized names immediately after greetings
    masked = GREETING_NAME_PATTERN.sub(r"\1 ****", masked)

    return masked


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       
    allow_credentials=False,   
    allow_methods=["*"],
    allow_headers=["*"],
)


def convert_to_wav_bytes(audio_bytes: bytes) -> bytes:
    """Converts WebM audio bytes to 16kHz mono WAV directly in memory using FFmpeg."""
    process = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-i", "pipe:0",
            "-ar", str(config.SAMPLE_RATE),
            "-ac", str(config.CHANNELS),
            "-f", "wav",
            "pipe:1",
        ],
        input=audio_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if process.returncode != 0:
        return b""
    return process.stdout


def send_to_colab(wav_bytes: bytes) -> str:
    """Sends WAV audio bytes to the Colab Parakeet API using the reusable session."""
    try:
        res = session.post(
            COLAB_API_URL,
            files={"file": ("audio.wav", wav_bytes, "audio/wav")},
            timeout=15,
        )
        if res.status_code == 200:
            return res.json().get("text", "").strip()
        print(f"Colab API error: {res.status_code} - {res.text}")
    except Exception as e:
        print(f"Colab request error: {e}")
    return ""


@app.get("/")
def health_check():
    return {
        "status": "running",
        "mode": "hybrid_colab_gpu_fast_pii_masked",
        "colab_api": COLAB_API_URL,
    }


@app.websocket("/ws/transcribe")
async def websocket_transcribe(websocket: WebSocket):
    await websocket.accept()
    print("Live call connected!")
    try:
        while True:
            audio_bytes = await websocket.receive_bytes()
            if len(audio_bytes) < 1000:
                continue

            # Run FFmpeg conversion and API call in background threads to avoid blocking
            wav_bytes = await asyncio.to_thread(convert_to_wav_bytes, audio_bytes)
            if not wav_bytes:
                continue

            text = await asyncio.to_thread(send_to_colab, wav_bytes)
            if text:
                safe_text = await asyncio.to_thread(mask_sensitive_info, text)
                await websocket.send_json({"text": safe_text})

    except WebSocketDisconnect:
        print("Call disconnected.")
    except Exception as e:
        print(f"Error: {e}")