import os
import re
import json
import asyncio
import warnings
import tempfile
import threading
import subprocess
from difflib import SequenceMatcher
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from starlette.websockets import WebSocketState
import spacy
import torch

warnings.filterwarnings("ignore", message=".*pin_memory.*")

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
    in_path = None
    out_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as in_file:
            in_file.write(webm_bytes)
            in_path = in_file.name

        out_path = in_path.replace(".webm", ".wav")
        cmd = ["ffmpeg", "-y", "-i", in_path, "-ac", "1", "-ar", "16000", "-f", "wav", out_path]

        result = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=20,
        )
        if result.returncode != 0 or not os.path.exists(out_path):
            err_msg = result.stderr.decode("utf-8", errors="ignore").strip()
            print(f"[FFMPEG ERROR] returncode={result.returncode}: {err_msg[-300:]}", flush=True)
            return None

        # Trim last max_seconds cleanly from the decoded WAV (avoids WebM keyframe seek bugs)
        if max_seconds:
            trimmed_path = in_path.replace(".webm", "_trim.wav")
            trim_res = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-sseof",
                    f"-{max_seconds}",
                    "-i",
                    out_path,
                    "-c",
                    "copy",
                    trimmed_path,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=10,
            )
            if trim_res.returncode == 0 and os.path.exists(trimmed_path):
                os.remove(out_path)
                return trimmed_path

        return out_path
    except Exception as e:
        print(f"[FFMPEG EXCEPTION] {e}", flush=True)
        return None
    finally:
        if in_path and os.path.exists(in_path):
            os.remove(in_path)


def transcribe_window(webm_bytes: bytes, window_sec: float = 10.0) -> str:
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
    """Fuzzy overlap merge so corrected tail words never trigger full-sentence repetition."""
    if not new_chunk:
        return finalized
    if not finalized:
        return new_chunk

    def norm(w: str) -> str:
        return re.sub(r"[^a-z0-9]", "", w.lower())

    fin_words = finalized.split()
    new_words = new_chunk.split()

    # Exact duplicate / subset check
    fin_norm = " ".join(norm(w) for w in fin_words)
    new_norm = " ".join(norm(w) for w in new_words)
    if new_norm and new_norm in fin_norm:
        return finalized

    # Fuzzy suffix-prefix overlap check (handles slight word corrections like "city" -> "six-seater")
    max_k = min(len(fin_words), len(new_words), 40)
    best_k = 0
    best_ratio = 0.0

    for k in range(max_k, 2, -1):
        tail = " ".join(norm(w) for w in fin_words[-k:])
        head = " ".join(norm(w) for w in new_words[:k])
        ratio = SequenceMatcher(None, tail, head).ratio()
        if ratio >= 0.72 and ratio > best_ratio:
            best_ratio = ratio
            best_k = k

    if best_k > 0:
        return " ".join(fin_words + new_words[best_k:])

    # If the new chunk starts with the exact same sentence opening as finalized, keep the longer/newer one
    if len(new_words) >= 6 and SequenceMatcher(
        None,
        " ".join(norm(w) for w in fin_words[:6]),
        " ".join(norm(w) for w in new_words[:6]),
    ).ratio() >= 0.8:
        return new_chunk if len(new_words) >= len(fin_words) else finalized

    return finalized + " " + new_chunk


async def safe_send_json(websocket: WebSocket, send_lock: asyncio.Lock, payload: dict) -> bool:
    """Thread/task-safe WebSocket send that never raises on an already-closed socket."""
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
            await asyncio.sleep(10)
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
    last_processed_len = 0
    finalized_text = ""
    MIN_NEW_BYTES = 36000  # ~4.5s of new audio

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
                    None, transcribe_window, chunk_bytes, 10.0
                )
                if window_text:
                    merged = merge_transcript(finalized_text, window_text)
                    if merged != finalized_text:
                        finalized_text = merged
                        sent = await safe_send_json(
                            websocket,
                            send_lock,
                            {"type": "transcript", "text": finalized_text},
                        )
                        if sent:
                            print(f"[WS] Sent merged ({len(finalized_text)} chars)", flush=True)
                        else:
                            print("[WS] Client already closed before send.", flush=True)
                            break

    except WebSocketDisconnect:
        print("WebSocket client disconnected.", flush=True)
    except Exception as e:
        print(f"[WS ERROR] {e}", flush=True)
    finally:
        ping_task.cancel()
        audio_buffer.clear()
        print("WebSocket session closed.", flush=True)