import asyncio
import json
import logging
import os
import re
import time
import uuid
import wave
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import List, Optional

import numpy as np
import spacy
from fastapi import FastAPI, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from google import genai
from google.genai import types
from pydantic import BaseModel

from report_generator import generate_report_pdf, render_report_html

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("hotel-call-stt")


# ---------------------------------------------------------------------------
# UTC ISO Timestamp (No hardcoded timezone — frontend formats to local time)
# ---------------------------------------------------------------------------
def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Audio Recording & Retention Settings (48 hours auto-delete)
# ---------------------------------------------------------------------------
RECORDINGS_DIR = os.environ.get("RECORDINGS_DIR", "recordings")
RETENTION_SECONDS = int(os.environ.get("AUDIO_RETENTION_HOURS", "48")) * 3600
SILENCE_TIMEOUT_SEC = float(os.environ.get("SILENCE_TIMEOUT_SEC", "10.0"))
os.makedirs(RECORDINGS_DIR, exist_ok=True)


async def cleanup_old_recordings():
    """Deletes recorded .wav files older than RETENTION_SECONDS (default 48h)."""
    while True:
        try:
            now = time.time()
            if os.path.exists(RECORDINGS_DIR):
                for filename in os.listdir(RECORDINGS_DIR):
                    if not filename.endswith(".wav"):
                        continue
                    file_path = os.path.join(RECORDINGS_DIR, filename)
                    if (now - os.path.getmtime(file_path)) > RETENTION_SECONDS:
                        os.remove(file_path)
                        logger.info("Auto-deleted expired audio: %s", filename)
        except Exception as e:
            logger.exception("Error during audio cleanup: %s", e)
        await asyncio.sleep(3600)


@asynccontextmanager
async def lifespan(app: FastAPI):
    cleanup_task = asyncio.create_task(cleanup_old_recordings())
    yield
    cleanup_task.cancel()


app = FastAPI(title="Hotel Call STT & Report API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://stt-project.pages.dev",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost",
        "https://localhost",
        "capacitor://localhost",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)

# ---------------------------------------------------------------------------
# Lazy Model Loading (onnx-asr + spaCy) & Smart Silence Chunking
# ---------------------------------------------------------------------------
SAMPLE_RATE = 16000
ONNX_MODEL_NAME = os.environ.get("ONNX_ASR_MODEL", "nemo-parakeet-tdt-0.6b-v2")

SPEECH_RMS_THRESHOLD = float(os.environ.get("SPEECH_RMS_THRESHOLD", "0.012"))
END_OF_UTTERANCE_SILENCE_SEC = float(os.environ.get("EOU_SILENCE_SEC", "0.85"))
MIN_SPEECH_DURATION_SEC = float(os.environ.get("MIN_SPEECH_SEC", "0.6"))
MAX_BUFFER_DURATION_SEC = float(os.environ.get("MAX_BUFFER_SEC", "12.0"))

asr_model = None
nlp = None


def get_asr_model():
    global asr_model
    if asr_model is None:
        import onnx_asr

        logger.info("Loading onnx-asr model: %s ...", ONNX_MODEL_NAME)
        asr_model = onnx_asr.load_model(ONNX_MODEL_NAME)
        logger.info("onnx-asr model loaded.")
    return asr_model


def get_spacy_nlp():
    global nlp
    if nlp is None:
        logger.info("Loading spaCy en_core_web_sm...")
        nlp = spacy.load("en_core_web_sm")
        logger.info("spaCy loaded.")
    return nlp


# ---------------------------------------------------------------------------
# PII Masking Helpers (Strict PII only — no over-redacting hotel terms)
# ---------------------------------------------------------------------------
CARD_REGEX = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
PHONE_REGEX = re.compile(
    r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}\b"
)


def mask_pii(text: str) -> str:
    if not text:
        return text

    masked = CARD_REGEX.sub("[REDACTED_CARD]", text)
    masked = EMAIL_REGEX.sub("[REDACTED_EMAIL]", masked)
    masked = PHONE_REGEX.sub("[REDACTED_PHONE]", masked)

    doc = get_spacy_nlp()(masked)
    spans = []
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            spans.append((ent.start_char, ent.end_char, "[REDACTED_NAME]"))

    for start, end, replacement in sorted(spans, key=lambda x: x[0], reverse=True):
        masked = masked[:start] + replacement + masked[end:]

    return masked


# ---------------------------------------------------------------------------
# Auto Conversation Segmentation (No speaker labels)
# ---------------------------------------------------------------------------
class ConversationManager:
    def __init__(
        self,
        sample_rate=SAMPLE_RATE,
        channels=1,
        sampwidth=2,
        silence_timeout=SILENCE_TIMEOUT_SEC,
    ):
        self.sample_rate = sample_rate
        self.channels = channels
        self.sampwidth = sampwidth
        self.silence_timeout = silence_timeout
        self.conv_counter = 0
        self.current_conv_id: Optional[str] = None
        self.current_filename: Optional[str] = None
        self.audio_buffer = bytearray()
        self.start_time: Optional[float] = None
        self.last_speech_time: Optional[float] = None
        self.active: bool = False

    def _format_offset(self) -> str:
        if not self.start_time:
            return "00:00"
        elapsed = max(0, int(time.time() - self.start_time))
        mins, secs = divmod(elapsed, 60)
        return f"{mins:02d}:{secs:02d}"

    def start_new(self) -> dict:
        self.conv_counter += 1
        short_token = uuid.uuid4().hex[:8]
        self.current_conv_id = f"conv_{self.conv_counter:03d}"
        self.current_filename = f"{self.current_conv_id}_{short_token}.wav"
        self.audio_buffer = bytearray()
        self.start_time = time.time()
        self.last_speech_time = time.time()
        self.active = True
        return {
            "type": "conversation_boundary",
            "action": "start",
            "conversation_id": self.current_conv_id,
            "timestamp": now_utc_iso(),
        }

    def add_pcm_bytes(self, pcm_bytes: bytes):
        if self.active:
            self.audio_buffer.extend(pcm_bytes)

    def check_timeout(self) -> Optional[dict]:
        if self.active and self.last_speech_time:
            if (time.time() - self.last_speech_time) >= self.silence_timeout:
                return self.end_current()
        return None

    def build_transcript_events(
        self, masked_text: str, raw_pcm_for_chunk: bytes
    ) -> List[dict]:
        events: List[dict] = []
        now = time.time()
        pause_sec = (now - self.last_speech_time) if self.last_speech_time else 0.0

        if self.active and pause_sec >= self.silence_timeout:
            end_evt = self.end_current()
            if end_evt:
                events.append(end_evt)

        if not self.active:
            events.append(self.start_new())
            self.audio_buffer.extend(raw_pcm_for_chunk)

        self.last_speech_time = now

        events.append({
            "type": "transcript",
            "conversation_id": self.current_conv_id,
            "text": masked_text,
            "timestamp": now_utc_iso(),
            "offset": self._format_offset(),
            "is_final": True,
        })
        return events

    def end_current(self) -> Optional[dict]:
        if not self.active:
            return None

        audio_url = None
        if self.audio_buffer and self.current_filename:
            file_path = os.path.join(RECORDINGS_DIR, self.current_filename)
            with wave.open(file_path, "wb") as wf:
                wf.setnchannels(self.channels)
                wf.setsampwidth(self.sampwidth)
                wf.setframerate(self.sample_rate)
                wf.writeframes(self.audio_buffer)
            audio_url = f"/recordings/{self.current_filename}"
            logger.info("Saved conversation audio: %s", file_path)

        event = {
            "type": "conversation_boundary",
            "action": "end",
            "conversation_id": self.current_conv_id,
            "audio_url": audio_url,
            "timestamp": now_utc_iso(),
        }
        self.active = False
        self.audio_buffer = bytearray()
        self.current_filename = None
        return event


# ---------------------------------------------------------------------------
# Health Check & Audio Download Route
# ---------------------------------------------------------------------------
@app.get("/")
async def root():
    return {"status": "ok", "service": "hotel-call-stt"}


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.get("/recordings/{filename}")
async def get_recording(filename: str):
    """Serves recorded call audio for up to 48 hours before auto-deletion."""
    safe_name = os.path.basename(filename)
    file_path = os.path.join(RECORDINGS_DIR, safe_name)
    if not os.path.exists(file_path):
        return JSONResponse(
            status_code=404,
            content={"error": "Audio not found or expired (auto-deleted after 48 hours)."},
        )
    return FileResponse(file_path, media_type="audio/wav", filename=safe_name)


# ---------------------------------------------------------------------------
# WebSocket Live Transcription Endpoint (/ws and /ws/transcribe)
# ---------------------------------------------------------------------------
@app.websocket("/ws")
@app.websocket("/ws/transcribe")
async def websocket_transcribe(websocket: WebSocket):
    await websocket.accept()
    logger.info("WebSocket client connected.")

    audio_buffer = np.array([], dtype=np.float32)
    raw_chunk_bytes = bytearray()
    conv_mgr = ConversationManager()

    in_speech = False
    silence_duration = 0.0
    speech_duration = 0.0

    try:
        while True:
            message = await websocket.receive()

            if message.get("type") == "websocket.disconnect":
                break

            if "text" in message and message["text"] is not None:
                try:
                    data = json.loads(message["text"])
                    if data.get("type") == "ping":
                        timeout_evt = conv_mgr.check_timeout()
                        if timeout_evt:
                            await websocket.send_json(timeout_evt)
                        await websocket.send_json({"type": "pong"})
                        continue

                    if data.get("type") == "flush" and len(audio_buffer) > 0:
                        transcript = await asyncio.to_thread(_transcribe_buffer, audio_buffer)
                        if transcript:
                            masked = mask_pii(transcript)
                            for evt in conv_mgr.build_transcript_events(
                                masked, bytes(raw_chunk_bytes)
                            ):
                                await websocket.send_json(evt)
                        audio_buffer = np.array([], dtype=np.float32)
                        raw_chunk_bytes = bytearray()
                        in_speech = False
                        silence_duration = 0.0
                        speech_duration = 0.0
                        continue
                except json.JSONDecodeError:
                    continue

            if "bytes" in message and message["bytes"] is not None:
                raw_bytes = message["bytes"]
                conv_mgr.add_pcm_bytes(raw_bytes)

                pcm16 = np.frombuffer(raw_bytes, dtype=np.int16)
                float_chunk = pcm16.astype(np.float32) / 32768.0
                chunk_dur = len(float_chunk) / SAMPLE_RATE
                rms = float(np.sqrt(np.mean(float_chunk ** 2))) if len(float_chunk) else 0.0

                if rms >= SPEECH_RMS_THRESHOLD:
                    in_speech = True
                    silence_duration = 0.0
                    speech_duration += chunk_dur
                    audio_buffer = np.concatenate((audio_buffer, float_chunk))
                    raw_chunk_bytes.extend(raw_bytes)
                else:
                    if in_speech:
                        silence_duration += chunk_dur
                        audio_buffer = np.concatenate((audio_buffer, float_chunk))
                        raw_chunk_bytes.extend(raw_bytes)
                    else:
                        timeout_evt = conv_mgr.check_timeout()
                        if timeout_evt:
                            await websocket.send_json(timeout_evt)

                total_dur = len(audio_buffer) / SAMPLE_RATE
                should_flush = (
                    (in_speech and silence_duration >= END_OF_UTTERANCE_SILENCE_SEC)
                    or total_dur >= MAX_BUFFER_DURATION_SEC
                )

                if should_flush:
                    if speech_duration >= MIN_SPEECH_DURATION_SEC and len(audio_buffer) > 0:
                        chunk_to_process = audio_buffer.copy()
                        chunk_pcm_copy = bytes(raw_chunk_bytes)

                        audio_buffer = np.array([], dtype=np.float32)
                        raw_chunk_bytes = bytearray()
                        in_speech = False
                        silence_duration = 0.0
                        speech_duration = 0.0

                        transcript = await asyncio.to_thread(_transcribe_buffer, chunk_to_process)
                        if transcript:
                            masked = mask_pii(transcript)
                            for evt in conv_mgr.build_transcript_events(masked, chunk_pcm_copy):
                                await websocket.send_json(evt)
                    else:
                        audio_buffer = np.array([], dtype=np.float32)
                        raw_chunk_bytes = bytearray()
                        in_speech = False
                        silence_duration = 0.0
                        speech_duration = 0.0

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected.")
    except Exception as e:
        logger.exception("WebSocket error: %s", e)
    finally:
        end_evt = conv_mgr.end_current()
        if end_evt:
            logger.info("Closed conversation on disconnect: %s", end_evt.get("conversation_id"))


def _transcribe_buffer(audio: np.ndarray) -> str:
    model = get_asr_model()
    result = model.recognize(audio, sample_rate=SAMPLE_RATE)
    if isinstance(result, str):
        return result.strip()
    if hasattr(result, "text"):
        return str(result.text).strip()
    return str(result).strip()


# ---------------------------------------------------------------------------
# Score Normalization & Deterministic Math Helpers (0.0 - 5.0 scale)
# ---------------------------------------------------------------------------
CHECKIN_STANDARD_KEYS = [
    "welcome",
    "id_check",
    "credit",
    "loyalty",
    "name_use",
    "amenities",
    "closing",
]
CHECKIN_HIGH_KEYS = ["sales_lead", "upsell", "review"]
CHECKOUT_KEYS = ["greeting", "problem_resolution", "review_request", "closing"]


def to_scale_5(value) -> float:
    """Safely normalize any score to 0.0 - 5.0 even if the LLM returns 0-100."""
    try:
        val = float(value or 0.0)
    except (TypeError, ValueError):
        val = 0.0
    if val > 5.0:
        val = val / 20.0
    return round(min(max(val, 0.0), 5.0), 2)


def normalize_checkin_row(row: dict) -> dict:
    for k in CHECKIN_STANDARD_KEYS + CHECKIN_HIGH_KEYS:
        row[k] = to_scale_5(row.get(k, 0.0))
    weighted_sum = sum(row[k] * 1.0 for k in CHECKIN_STANDARD_KEYS) + sum(
        row[k] * 2.0 for k in CHECKIN_HIGH_KEYS
    )
    max_weighted = (len(CHECKIN_STANDARD_KEYS) * 5.0) + (len(CHECKIN_HIGH_KEYS) * 10.0)  # 65.0
    row["score_pct"] = round((weighted_sum / max_weighted) * 100.0, 1) if max_weighted else 0.0
    return row


def normalize_checkout_row(row: dict) -> dict:
    for k in CHECKOUT_KEYS:
        row[k] = to_scale_5(row.get(k, 0.0))
    total = round(sum(row[k] for k in CHECKOUT_KEYS), 1)
    max_score = 5.0 * len(CHECKOUT_KEYS)  # 20.0
    row["total_score"] = total
    row["score_pct"] = round((total / max_score) * 100.0, 1) if max_score else 0.0
    return row


def normalize_report_data(report_data: dict) -> dict:
    """Enforces consistent 0-5 scales and exact arithmetic before PDF rendering."""
    # Check-in rows
    checkin_rows = [normalize_checkin_row(r) for r in (report_data.get("checkin_scores") or [])]
    report_data["checkin_scores"] = checkin_rows
    if report_data.get("checkin_overall"):
        report_data["checkin_overall"] = normalize_checkin_row(report_data["checkin_overall"])

    # Check-out rows
    checkout_rows = [normalize_checkout_row(r) for r in (report_data.get("checkout_scores") or [])]
    report_data["checkout_scores"] = checkout_rows
    if report_data.get("checkout_overall"):
        report_data["checkout_overall"] = normalize_checkout_row(report_data["checkout_overall"])

    # Soft skills
    soft_skill_scores = []
    for shift_block in report_data.get("soft_skills") or []:
        metric_scores = []
        for metric in shift_block.get("metrics") or []:
            metric["score"] = to_scale_5(metric.get("score", 0.0))
            metric_scores.append(metric["score"])
        if metric_scores:
            shift_block["overall_score"] = round(sum(metric_scores) / len(metric_scores), 2)
        else:
            shift_block["overall_score"] = to_scale_5(shift_block.get("overall_score", 0.0))
        soft_skill_scores.append(shift_block["overall_score"])

    # KPIs synchronized with normalized rows
    kpis = report_data.get("kpis") or {}
    if report_data.get("checkin_overall"):
        kpis["checkin_score"] = report_data["checkin_overall"]["score_pct"]
    if report_data.get("checkout_overall"):
        kpis["checkout_score"] = report_data["checkout_overall"]["score_pct"]
    if soft_skill_scores:
        kpis["soft_skills_avg"] = round(sum(soft_skill_scores) / len(soft_skill_scores), 2)
    else:
        kpis["soft_skills_avg"] = to_scale_5(kpis.get("soft_skills_avg", 0.0))
    kpis["ops_issues_count"] = len(report_data.get("ops_issues") or [])
    report_data["kpis"] = kpis

    # Normalize trend series for soft skills to 0-5 scale
    ts_soft = report_data.get("trends_soft_skills") or {}
    if isinstance(ts_soft.get("values"), list):
        ts_soft["values"] = [to_scale_5(v) for v in ts_soft["values"]]
        if ts_soft["values"]:
            ts_soft["values"][-1] = kpis["soft_skills_avg"]
    report_data["trends_soft_skills"] = ts_soft

    # Ensure checkin_logs list exists
    if report_data.get("checkin_logs") is None:
        report_data["checkin_logs"] = []

    return report_data


# ---------------------------------------------------------------------------
# Report Generation Schemas & Endpoints
# ---------------------------------------------------------------------------
class KPIItem(BaseModel):
    checkin_score: float
    checkin_count: int
    checkout_score: float
    checkout_count: int
    soft_skills_avg: float
    soft_skills_peak_label: str
    ops_issues_count: int
    ops_delta_label: str
    ops_top_category: str
    review_requests: int
    upsell_attempts: int
    sales_leads: int


class TrendSeries(BaseModel):
    labels: List[str]
    values: List[float]


class OpsIssue(BaseModel):
    category: str
    priority: str
    summary: str


class ShiftCheckinRow(BaseModel):
    shift: str
    count: int
    welcome: float
    id_check: float
    credit: float
    loyalty: float
    name_use: float
    amenities: float
    closing: float
    sales_lead: float
    upsell: float
    review: float
    score_pct: float


class ShiftCheckoutRow(BaseModel):
    shift: str
    count: int
    greeting: float
    problem_resolution: float
    review_request: float
    closing: float
    total_score: float
    score_pct: float


class SkillMetric(BaseModel):
    name: str
    score: float
    strengths: str
    gaps: str


class ShiftSoftSkills(BaseModel):
    device: str
    shift: str
    overall_score: float
    metrics: List[SkillMetric]


class CheckinLogRow(BaseModel):
    shift: str
    time: str
    welcome: int
    id_check: int
    credit: int
    loyalty: int
    name_use: int
    amenities: int
    closing: int
    sales_lead: int
    total: int
    pct: int


class ReportPayload(BaseModel):
    hotel_name: str
    window_label: str
    report_date: str
    terminals: List[str]
    kpis: KPIItem
    strengths: List[str]
    actions: List[str]
    trends_checkin: TrendSeries
    trends_checkout: TrendSeries
    trends_soft_skills: TrendSeries
    trends_ops: TrendSeries
    checkin_scores: List[ShiftCheckinRow]
    checkin_overall: ShiftCheckinRow
    checkout_scores: List[ShiftCheckoutRow]
    checkout_overall: ShiftCheckoutRow
    ops_issues: List[OpsIssue]
    soft_skills: List[ShiftSoftSkills]
    checkin_logs: Optional[List[CheckinLogRow]] = []


class TranscriptReportRequest(BaseModel):
    hotel_name: str
    transcript: List[str]
    terminals: Optional[List[str]] = ["FRONTDESK1"]


@app.post("/api/report/generate-from-transcript")
async def generate_report_from_transcript(req: TranscriptReportRequest):
    """Analyzes live transcript using Gemini and returns a dynamic 4-page PDF."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return JSONResponse(status_code=500, content={"error": "GEMINI_API_KEY not set on server."})

    if not req.transcript:
        return JSONResponse(status_code=400, content={"error": "Transcript is empty."})

    joined_transcript = "\n".join(f"- {line}" for line in req.transcript)
    today_str = datetime.now(timezone.utc).strftime("%A, %b %d, %Y")

    prompt = f"""
You are a Hotel Front Desk Operations & Coaching Analyst.
Analyze the following live front desk transcript for "{req.hotel_name}" and produce a strictly grounded Daily Operations & Coaching Report.

CRITICAL GROUNDING & SCORING RULES:
- ONLY include operational issues, strengths, coaching actions, and guest events that are EXPLICITLY mentioned in the transcript below.
- Do NOT invent, assume, or pad counts (if there is 1 operational issue, return 1 issue; if none, return []).
- ALL individual criterion scores (check-in, check-out, soft skills, and trends_soft_skills values) MUST be strictly on a 0.0 to 5.0 float scale (NEVER 0-100).
- If a metric (like upsell or review request) wasn't mentioned, score it 0.0.
- Populate `checkin_logs` with one entry per check-in conversation found in the transcript (matching `kpis.checkin_count`).
- Use "{today_str}" for report_date and "{req.hotel_name}" for hotel_name.
- Provide 7-day trend arrays with 7 labels (Fri-Thu) ending with today's calculated score.
- Output strictly valid JSON matching the requested schema.

Transcript:
{joined_transcript}
"""

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ReportPayload,
                temperature=0.1,
            ),
        )
        raw_report = json.loads(response.text)
        report_data = normalize_report_data(raw_report)

        pdf_bytes = await generate_report_pdf(report_data)
        logger.info("AI PDF generated successfully (%d bytes) for %s", len(pdf_bytes), req.hotel_name)

        safe_hotel = re.sub(r"[^a-z0-9_]+", "_", req.hotel_name.lower()).strip("_") or "hotel"
        filename = f"{safe_hotel}_daily_report.pdf"
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Content-Length": str(len(pdf_bytes)),
            },
        )
    except Exception as e:
        logger.exception("AI report generation failed: %s", e)
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/api/report/preview", response_class=HTMLResponse)
async def preview_report(payload: ReportPayload):
    data = normalize_report_data(payload.model_dump())
    html = render_report_html(data)
    return HTMLResponse(content=html)


@app.post("/api/report/pdf")
async def download_report_pdf(payload: ReportPayload):
    try:
        data = normalize_report_data(payload.model_dump())
        pdf_bytes = await generate_report_pdf(data)
        safe_hotel = re.sub(r"[^a-z0-9_]+", "_", payload.hotel_name.lower()).strip("_")
        filename = f"{safe_hotel}_daily_report.pdf"
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Content-Length": str(len(pdf_bytes)),
            },
        )
    except Exception as e:
        logger.exception("PDF generation failed: %s", e)
        return JSONResponse(status_code=500, content={"error": str(e)})


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8080))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)