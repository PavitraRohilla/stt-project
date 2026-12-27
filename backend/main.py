import os
import re
import json
import asyncio
import warnings
import tempfile
import threading
import subprocess
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from starlette.websockets import WebSocketState
import spacy
import torch

# Hide harmless PyTorch CPU pin_memory warning
warnings.filterwarnings("ignore", message=".*pin_memory.*")

# Global model references + thread locks (guaranteed single load)
asr_model = None
nlp = None
asr_lock = threading.Lock()
nlp_lock = threading.Lock()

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
    """Redact person names, card numbers, and street addresses with ****."""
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


def convert_webm_to_wav(webm_bytes: bytes, max_seconds: Optional[float] = None) -> Optional[str]:
    """Convert incoming WebM/Opus bytes to 16kHz mono WAV.
    If max_seconds is given, decode from the END (sliding window) using -sseof.
    """
    in_path = None
    out_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as in_file:
            in_file.write(webm_bytes)
            in_path = in_file.name

        out_path = in_path.replace(".webm", ".wav")
        cmd = ["ffmpeg", "-y"]
        if max_seconds:
            cmd += ["-sseof", f"-{max_seconds}"]
        cmd += ["-i", in_path, "-ac", "1", "-ar", "16000", "-f", "wav", out_path]

        result = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=20,
        )
        if result.returncode == 0 and os.path.exists(out_path):
            return out_path
        err_msg = result.stderr.decode("utf-8", errors="ignore").strip()
        print(f"[FFMPEG ERROR] returncode={result.returncode}: {err_msg[-300:]}", flush=True)
        return None
    except Exception as e:
        print(f"[FFMPEG EXCEPTION] {e}", flush=True)
        return None
    finally:
        if in_path and os.path.exists(in_path):
            os.remove(in_path)


def transcribe_window(webm_bytes: bytes, window_sec: float = 8.0) -> str:
    """Transcribe only the latest window_sec of audio for speed + accuracy."""
    wav_path = convert_webm_to_wav(webm_bytes, max_seconds=window_sec)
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
        print(f"[STT] Window raw: {repr(raw_text)}", flush=True)
        return mask_pii(raw_text)
    except Exception as e:
        print(f"[STT ERROR] {e}", flush=True)
        return ""
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)


def merge_transcript(finalized: str, new_chunk: str) -> str:
    """Merge a new sliding-window transcript onto finalized text without repeating overlapping words."""
    if not new_chunk:
        return finalized
    if not finalized:
        return new_chunk

    fin_words = finalized.split()
    new_words = new_chunk.split()

    def norm(w: str) -> str:
        return re.sub(r"[^a-z0-9]", "", w.lower())

    # Check the longest suffix of finalized that matches a prefix of new_chunk
    max_overlap = min(len(fin_words), len(new_words), 20)
    best_overlap = 0
    for k in range(max_overlap, 0, -1):
        if all(norm(fin_words[-k + i]) == norm(new_words[i]) for i in range(k)):
            best_overlap = k
            break

    if best_overlap > 0:
        return " ".join(fin_words + new_words[best_overlap:])
    return finalized + " " + new_chunk


async def keep_alive(websocket: WebSocket):
    """Send a silent ping every 10s only while socket is actively connected."""
    try:
        while websocket.client_state == WebSocketState.CONNECTED:
            await asyncio.sleep(10)
            if websocket.client_state == WebSocketState.CONNECTED:
                await websocket.send_text(json.dumps({"type": "ping"}))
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

    ping_task = asyncio.create_task(keep_alive(websocket))

    audio_buffer = bytearray()
    last_processed_len = 0
    finalized_text = ""
    # ~4 seconds of new audio triggers a window pass; window looks back 8s for overlap & full context
    MIN_NEW_BYTES = 32000

    try:
        while True:
            message = await websocket.receive()

            if message.get("type") == "websocket.disconnect":
                print(f"[WS] Client initiated disconnect: {message}", flush=True)
                break

            data = message.get("bytes")
            if not data:
                continue

            audio_buffer.extend(data)

            if len(audio_buffer) - last_processed_len >= MIN_NEW_BYTES:
                chunk_bytes = bytes(audio_buffer)
                last_processed_len = len(audio_buffer)
                loop = asyncio.get_running_loop()
                window_text = await loop.run_in_executor(
                    None, transcribe_window, chunk_bytes, 8.0
                )
                if window_text:
                    merged = merge_transcript(finalized_text, window_text)
                    if merged != finalized_text:
                        finalized_text = merged
                        if websocket.client_state == WebSocketState.CONNECTED:
                            await websocket.send_text(
                                json.dumps({"type": "transcript", "text": finalized_text})
                            )
                            print(f"[WS] Sent merged ({len(finalized_text)} chars)", flush=True)
                        else:
                            print("[WS] Client disconnected before send.", flush=True)
                            break

    except WebSocketDisconnect:
        print("WebSocket client disconnected.", flush=True)
    except Exception as e:
        print(f"[WS ERROR] {e}", flush=True)
    finally:
        ping_task.cancel()
        audio_buffer.clear()
        print("WebSocket session closed.", flush=True)