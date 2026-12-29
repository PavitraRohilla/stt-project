import asyncio
import json
import logging
import os
import re
from typing import List, Optional

import numpy as np
import spacy
from faster_whisper import WhisperModel
from fastapi import FastAPI, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from report_generator import generate_report_pdf, render_report_html

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("hotel-call-stt")

app = FastAPI(title="Hotel Call STT & Report API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Lazy / Startup Model Loading
# ---------------------------------------------------------------------------
SAMPLE_RATE = 16000
CHUNK_SECONDS = 4
CHUNK_SAMPLES = SAMPLE_RATE * CHUNK_SECONDS

whisper_model: Optional[WhisperModel] = None
nlp = None


def get_whisper_model() -> WhisperModel:
    global whisper_model
    if whisper_model is None:
        logger.info("Loading faster-whisper small.en (int8 on CPU)...")
        whisper_model = WhisperModel(
            "small.en",
            device="cpu",
            compute_type="int8",
        )
        logger.info("faster-whisper loaded.")
    return whisper_model


def get_spacy_nlp():
    global nlp
    if nlp is None:
        logger.info("Loading spaCy en_core_web_sm...")
        nlp = spacy.load("en_core_web_sm")
        logger.info("spaCy loaded.")
    return nlp


# ---------------------------------------------------------------------------
# PII Masking Helpers
# ---------------------------------------------------------------------------
CARD_REGEX = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
PHONE_REGEX = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}\b")


def mask_pii(text: str) -> str:
    if not text:
        return text

    # Regex redaction for card numbers, emails, phone numbers
    masked = CARD_REGEX.sub("[REDACTED_CARD]", text)
    masked = EMAIL_REGEX.sub("[REDACTED_EMAIL]", masked)
    masked = PHONE_REGEX.sub("[REDACTED_PHONE]", masked)

    # spaCy NER redaction for person names and locations/addresses
    doc = get_spacy_nlp()(masked)
    spans = []
    for ent in doc.ents:
        if ent.label_ in {"PERSON", "GPE", "LOC", "FAC"}:
            spans.append((ent.start_char, ent.end_char, f"[REDACTED_{ent.label_}]"))

    for start, end, replacement in sorted(spans, key=lambda x: x[0], reverse=True):
        masked = masked[:start] + replacement + masked[end:]

    return masked


# ---------------------------------------------------------------------------
# Health Check
# ---------------------------------------------------------------------------
@app.get("/")
async def root():
    return {"status": "ok", "service": "hotel-call-stt"}


@app.get("/health")
async def health():
    return {"status": "healthy"}


# ---------------------------------------------------------------------------
# WebSocket Live Transcription Endpoint
# ---------------------------------------------------------------------------
@app.websocket("/ws/transcribe")
async def websocket_transcribe(websocket: WebSocket):
    await websocket.accept()
    logger.info("WebSocket client connected.")

    audio_buffer = np.array([], dtype=np.float32)

    try:
        while True:
            message = await websocket.receive()

            if message.get("type") == "websocket.disconnect":
                break

            # Handle ping / control messages
            if "text" in message and message["text"] is not None:
                try:
                    data = json.loads(message["text"])
                    if data.get("type") == "ping":
                        await websocket.send_json({"type": "pong"})
                        continue
                    if data.get("type") == "flush" and len(audio_buffer) > 0:
                        transcript = await asyncio.to_thread(_transcribe_buffer, audio_buffer)
                        if transcript:
                            await websocket.send_json({
                                "type": "transcript",
                                "text": mask_pii(transcript),
                                "is_final": True,
                            })
                        audio_buffer = np.array([], dtype=np.float32)
                        continue
                except json.JSONDecodeError:
                    continue

            # Handle binary PCM16 audio chunks
            if "bytes" in message and message["bytes"] is not None:
                raw_bytes = message["bytes"]
                pcm16 = np.frombuffer(raw_bytes, dtype=np.int16)
                float_chunk = pcm16.astype(np.float32) / 32768.0
                audio_buffer = np.concatenate((audio_buffer, float_chunk))

                if len(audio_buffer) >= CHUNK_SAMPLES:
                    chunk_to_process = audio_buffer.copy()
                    audio_buffer = np.array([], dtype=np.float32)

                    transcript = await asyncio.to_thread(_transcribe_buffer, chunk_to_process)
                    if transcript:
                        await websocket.send_json({
                            "type": "transcript",
                            "text": mask_pii(transcript),
                            "is_final": True,
                        })

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected.")
    except Exception as e:
        logger.exception("WebSocket error: %s", e)


def _transcribe_buffer(audio: np.ndarray) -> str:
    model = get_whisper_model()
    segments, _ = model.transcribe(
        audio,
        language="en",
        beam_size=1,
        vad_filter=True,
    )
    return " ".join(seg.text.strip() for seg in segments if seg.text.strip())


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
    priority: str  # "High" | "Medium" | "Low"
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


@app.post("/api/report/preview", response_class=HTMLResponse)
async def preview_report(payload: ReportPayload):
    """Returns rendered HTML report for browser preview."""
    html = render_report_html(payload.model_dump())
    return HTMLResponse(content=html)


@app.post("/api/report/pdf")
async def download_report_pdf(payload: ReportPayload):
    """Generates and returns downloadable PDF report."""
    pdf_bytes = generate_report_pdf(payload.model_dump())
    safe_hotel = re.sub(r"[^a-z0-9_]+", "_", payload.hotel_name.lower()).strip("_")
    filename = f"{safe_hotel}_daily_report.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8080))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)