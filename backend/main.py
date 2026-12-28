import os
import re
import json
import wave
import asyncio
import warnings
import tempfile
import threading
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
import spacy
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from starlette.websockets import WebSocketState

warnings.filterwarnings("ignore", message=".*pin_memory.*")

asr_model = None
nlp = None
asr_lock = threading.Lock()
nlp_lock = threading.Lock()

SAMPLE_RATE = 16000
CHUNK_SECONDS = 4.0       # 4s windows give Parakeet real phrase context
SILENCE_RMS = 0.008       # Skip near-silence to prevent hallucinations

CARD_REGEX = re.compile(r"\b(?:\d[ -]*?){13,16}\b")
ADDRESS_REGEX = re.compile(
    r"\b\d{1,5}\s+(?:[A-Za-z0-9#.,'-]+\s+){1,4}"
    r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Sector|Block|Nagar|Colony)\b\.?",
    re.IGNORECASE,
)


def get_spacy_model():
    global nlp
    if nlp is None:
        with nlp_lock:
            if nlp is None:
                print("Loading spaCy model (en_core_web_sm)...", flush=True)
                nlp = spacy.load("en_core_web_sm")
                print("spaCy model loaded.", flush=True)
    return nlp


def get_asr_model():
    global asr_model
    if asr_model is None:
        with asr_lock:
            if asr_model is None:
                print(
                    "Loading NVIDIA Parakeet model (nvidia/parakeet-tdt-0.6b-v3)...",
                    flush=True,
                )
                import nemo.collections.asr as nemo_asr

                device = "cuda" if torch.cuda.is_available() else "cpu"
                model = nemo_asr.models.ASRModel.from_pretrained(
                    model_name="nvidia/parakeet-tdt-0.6b-v3"
                )
                model = model.to(device)
                model.eval()
                asr_model = model
                print(f"Parakeet model loaded on {device}.", flush=True)
    return asr_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Preloading models at startup...", flush=True)
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, get_spacy_model)
    await loop.run_in_executor(None, get_asr_model)
    print("All models ready in memory!", flush=True)
    yield


app = FastAPI(title="Hotel Call STT API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def mask_pii(text: str) -> str:
    if not text:
        return text

    masked = CARD_REGEX.sub("****", text)
    masked = ADDRESS_REGEX.sub("****", masked)

    model = get_spacy_model()
    doc = model(masked)
    entities_to_mask = [ent for ent in doc.ents if ent.label_ in ("PERSON",)]

    for ent in sorted(entities_to_mask, key=lambda e: e.start_char, reverse=True):
        masked = masked[: ent.start_char] + "****" + masked[ent.end_char :]

    return masked


def write_pcm16_to_wav(pcm_bytes: bytes) -> Optional[str]:
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = tmp.name

        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # Int16 = 2 bytes
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(pcm_bytes)

        return wav_path
    except Exception as e:
        print(f"[WAV WRITE ERROR] {e}", flush=True)
        return None


def transcribe_pcm16(pcm_bytes: bytes) -> str:
    wav_path = write_pcm16_to_wav(pcm_bytes)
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

        raw_text = raw_text.strip()
        if not raw_text:
            return ""

        print(f"[STT] Raw: {repr(raw_text)}", flush=True)
        return mask_pii(raw_text)
    except Exception as e:
        print(f"[STT ERROR] {e}", flush=True)
        return ""
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)


async def safe_send_json(websocket: WebSocket, send_lock: asyncio.Lock, payload: dict) -> bool:
    """Task-safe WebSocket send that never raises on an already-closed socket."""
    async with send_lock:
        if websocket.client_state != WebSocketState.CONNECTED:
            return False
        try:
            await websocket.send_text(json.dumps(payload))
            return True
        except Exception:
            return False


async def keep_alive(websocket: WebSocket, send_lock: asyncio.Lock):
    try:
        while websocket.client_state == WebSocketState.CONNECTED:
            await asyncio.sleep(15)
            sent = await safe_send_json(websocket, send_lock, {"type": "ping"})
            if not sent:
                break
    except Exception:
        pass


@app.get("/")
async def root():
    return {"status": "ok", "service": "STT Backend Live"}


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("WebSocket client connected.", flush=True)

    send_lock = asyncio.Lock()
    ping_task = asyncio.create_task(keep_alive(websocket, send_lock))

    audio_buffer = bytearray()
    min_chunk_bytes = int(SAMPLE_RATE * CHUNK_SECONDS) * 2  # 2 bytes per Int16 sample

    try:
        while True:
            message = await websocket.receive()

            if message.get("type") == "websocket.disconnect":
                print(f"[WS] Client disconnected: {message}", flush=True)
                break

            # Handle JSON keepalive ping from frontend
            if "text" in message and message["text"]:
                try:
                    data = json.loads(message["text"])
                    if data.get("type") == "ping":
                        await safe_send_json(websocket, send_lock, {"type": "pong"})
                except Exception:
                    pass
                continue

            # Receive Int16 PCM audio bytes
            data = message.get("bytes")
            if not data:
                continue

            audio_buffer.extend(data)

            if len(audio_buffer) >= min_chunk_bytes:
                chunk_bytes = bytes(audio_buffer)
                audio_buffer.clear()

                # Check RMS energy to skip dead silence
                pcm16 = np.frombuffer(chunk_bytes, dtype=np.int16)
                float_audio = pcm16.astype(np.float32) / 32768.0
                rms = float(np.sqrt(np.mean(float_audio ** 2)))
                if rms < SILENCE_RMS:
                    continue

                loop = asyncio.get_running_loop()
                masked_text = await loop.run_in_executor(
                    None, transcribe_pcm16, chunk_bytes
                )

                if masked_text:
                    sent = await safe_send_json(
                        websocket,
                        send_lock,
                        {
                            "type": "transcript",
                            "text": masked_text,
                            "is_final": True,
                        },
                    )
                    if sent:
                        print(f"[WS] Sent ({len(masked_text)} chars)", flush=True)
                    else:
                        print("[WS] Client closed before send.", flush=True)
                        break

    except WebSocketDisconnect:
        print("WebSocket client disconnected.", flush=True)
    except Exception as e:
        print(f"[WS ERROR] {e}", flush=True)
    finally:
        ping_task.cancel()
        audio_buffer.clear()
        print("WebSocket session closed.", flush=True)