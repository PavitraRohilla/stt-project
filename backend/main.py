import os
import re
import json
import asyncio
import tempfile
import subprocess
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import spacy
import torch

app = FastAPI(title="Hotel Call STT API")

# CORS fix for WebSocket & HTTP requests from Cloudflare Pages / Vercel
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,  # Must be False when allow_origins=["*"] to avoid 403
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model references (loaded lazily so server starts fast)
asr_model = None
nlp = None

CARD_REGEX = re.compile(r"\b(?:\d[ -]*?){13,16}\b")
ADDRESS_REGEX = re.compile(
    r"\b\d{1,5}\s+(?:[A-Za-z0-9#.,'-]+\s+){1,4}"
    r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Sector|Block|Nagar|Colony)\b\.?",
    re.IGNORECASE,
)


def get_spacy_model():
    global nlp
    if nlp is None:
        print("Loading spaCy model (en_core_web_sm)...")
        nlp = spacy.load("en_core_web_sm")
        print("spaCy model loaded.")
    return nlp


def get_asr_model():
    global asr_model
    if asr_model is None:
        print("Loading NVIDIA Parakeet model (nvidia/parakeet-tdt-0.6b-v3)...")
        import nemo.collections.asr as nemo_asr

        device = "cuda" if torch.cuda.is_available() else "cpu"
        asr_model = nemo_asr.models.ASRModel.from_pretrained(
            model_name="nvidia/parakeet-tdt-0.6b-v3"
        )
        asr_model = asr_model.to(device)
        asr_model.eval()
        print(f"Parakeet model loaded on {device}.")
    return asr_model


def mask_pii(text: str) -> str:
    """Redact person names, card numbers, and street addresses with ****."""
    if not text:
        return text

    # 1. Redact card numbers
    masked = CARD_REGEX.sub("****", text)

    # 2. Redact street addresses
    masked = ADDRESS_REGEX.sub("****", masked)

    # 3. Redact person names & location/org entities via spaCy
    model = get_spacy_model()
    doc = model(masked)
    entities_to_mask = [ent for ent in doc.ents if ent.label_ in ("PERSON",)]

    # Replace from end to start so character offsets stay valid
    for ent in sorted(entities_to_mask, key=lambda e: e.start_char, reverse=True):
        masked = masked[: ent.start_char] + "****" + masked[ent.end_char :]

    return masked


def convert_webm_to_wav(webm_bytes: bytes) -> Optional[str]:
    """Convert incoming WebM/Opus audio bytes to 16kHz mono WAV using ffmpeg."""
    in_path = None
    out_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as in_file:
            in_file.write(webm_bytes)
            in_path = in_file.name

        out_path = in_path.replace(".webm", ".wav")
        result = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                in_path,
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "wav",
                out_path,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
        if result.returncode == 0 and os.path.exists(out_path):
            return out_path
        return None
    except Exception as e:
        print(f"Audio conversion error: {e}")
        return None
    finally:
        if in_path and os.path.exists(in_path):
            os.remove(in_path)


def transcribe_audio_bytes(webm_bytes: bytes) -> str:
    """Run Parakeet ASR + PII masking on audio bytes."""
    wav_path = convert_webm_to_wav(webm_bytes)
    if not wav_path:
        return ""

    try:
        model = get_asr_model()
        with torch.no_grad():
            outputs = model.transcribe([wav_path], batch_size=1)
        raw_text = ""
        if outputs and len(outputs) > 0:
            item = outputs[0]
            raw_text = item.text if hasattr(item, "text") else str(item)
        return mask_pii(raw_text.strip())
    except Exception as e:
        print(f"Transcription error: {e}")
        return ""
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)


@app.get("/")
async def root():
    return {"status": "ok", "service": "STT Backend Live"}


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("WebSocket client connected.")
    audio_buffer = bytearray()

    try:
        while True:
            message = await websocket.receive()

            if message.get("type") == "websocket.disconnect":
                break

            data = message.get("bytes")
            if not data:
                continue

            audio_buffer.extend(data)

            # Process audio when enough bytes arrive (~2-3 seconds of webm audio)
            if len(audio_buffer) >= 24000:
                chunk_bytes = bytes(audio_buffer)
                loop = asyncio.get_event_loop()
                text = await loop.run_in_executor(
                    None, transcribe_audio_bytes, chunk_bytes
                )
                if text:
                    await websocket.send_text(json.dumps({"text": text}))
                audio_buffer.clear()

    except WebSocketDisconnect:
        print("WebSocket client disconnected.")
    except Exception as e:
        print(f"WebSocket error: {e}")
    finally:
        audio_buffer.clear()
        print("WebSocket session closed.")