import React, { useEffect, useRef, useState, useCallback } from "react";
import { Network } from "@capacitor/network";

const WS_URL = "wss://stt-project-production-3a32140c.up.railway.app/ws";
const API_BASE_URL = "https://stt-project-production-3a32140c.up.railway.app"; // Use "http://127.0.0.1:8080" for local backend testing

const PROMPTS = [
  "Would you like help with your luggage?",
  "Do you have a reservation under your name?",
  "May I see a valid photo ID and payment card?",
  "Breakfast is served from 6:30 AM to 9:30 AM in the lobby.",
  "Is there anything else I can assist you with during your stay?",
];

const PROMPT_INTERVAL_SEC = 30;
const TARGET_SAMPLE_RATE = 16000;
const STORAGE_KEY = "suniyo_hotel_info";

export default function App() {
  // Dynamic Hotel Info (persisted per device via localStorage)
  const [hotelInfo, setHotelInfo] = useState(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      return saved ? JSON.parse(saved) : { name: "", location: "" };
    } catch {
      return { name: "", location: "" };
    }
  });
  const [showSetup, setShowSetup] = useState(() => {
    try {
      return !localStorage.getItem(STORAGE_KEY);
    } catch {
      return true;
    }
  });
  const [draftName, setDraftName] = useState(hotelInfo.name);
  const [draftLocation, setDraftLocation] = useState(hotelInfo.location);

  // UI & Status States
  const [transcript, setTranscript] = useState([]);
  const [partialText, setPartialText] = useState("");
  const [listeningState, setListeningState] = useState("idle"); // 'listening' | 'idle' | 'error'
  const [isPaused, setIsPaused] = useState(false);
  const [errorReason, setErrorReason] = useState("");
  const [wsState, setWsState] = useState("connecting"); // 'connected' | 'reconnecting' | 'disconnected'
  const [isGeneratingPdf, setIsGeneratingPdf] = useState(false);
  const [networkState, setNetworkState] = useState({
    online: navigator.onLine,
    label: navigator.onLine ? "Checking..." : "No Network",
  });

  // Prompt Rotation (no timer UI)
  const [promptIndex, setPromptIndex] = useState(0);

  // Battery Overlay (< 50%)
  const [batteryLevel, setBatteryLevel] = useState(100);
  const [isCharging, setIsCharging] = useState(false);
  const [batteryDismissed, setBatteryDismissed] = useState(false);

  // Refs for audio & socket lifecycle
  const wsRef = useRef(null);
  const audioCtxRef = useRef(null);
  const streamRef = useRef(null);
  const processorRef = useRef(null);
  const reconnectTimerRef = useRef(null);
  const pingTimerRef = useRef(null);
  const reconnectAttemptsRef = useRef(0);
  const isUnmountingRef = useRef(false);
  const isPausedRef = useRef(false);
  const transcriptEndRef = useRef(null);

  const saveHotelInfo = (e) => {
    e.preventDefault();
    if (!draftName.trim() || !draftLocation.trim()) return;
    const updated = {
      name: draftName.trim().toUpperCase(),
      location: draftLocation.trim(),
    };
    setHotelInfo(updated);
    localStorage.setItem(STORAGE_KEY, JSON.stringify(updated));
    setShowSetup(false);
  };

  // Download PDF Report from FastAPI Backend
  const handleDownloadReport = async () => {
    setIsGeneratingPdf(true);
    try {
      const reportHotelName = hotelInfo.name || "Aloft Beachwood";
      const payload = {
        hotel_name: reportHotelName,
        window_label: "Aug 26, 2026 11:01 PM - Aug 27, 2026 11:00 PM",
        report_date: new Date().toLocaleDateString("en-US", {
          weekday: "long",
          month: "short",
          day: "numeric",
          year: "numeric",
        }),
        terminals: ["FRONTDESK1", "Desk Terminal (Unassigned)"],
        kpis: {
          checkin_score: 35.5,
          checkin_count: 37,
          checkout_score: 55.2,
          checkout_count: 27,
          soft_skills_avg: 2.75,
          soft_skills_peak_label: "Morning peak: 3.25",
          ops_issues_count: 11,
          ops_delta_label: "-61% vs Wed",
          ops_top_category: "7 Maintenance",
          review_requests: 1,
          upsell_attempts: 0,
          sales_leads: 0,
        },
        strengths: [
          "Card & Credit Verification: Consistently strong across shifts (4.50/5).",
          "Morning Warmth (4.0/5): Natural, welcoming guest interactions.",
          "Ops Issues Dropped: Decreased sharply from 28 (Wed) to 11 (Thu).",
        ],
        actions: [
          "Zero Upsells & Low Review Requests: Add 1 closing prompt per shift.",
          "Evening ID Check Gap (0.83/5): Reinforce ID verification SOP.",
          "Reduce Internal Side Chatter during Night Audit & Evening shifts.",
        ],
        trends_checkin: {
          labels: ["Fri", "Sat", "Sun", "Mon", "Tue", "Wed", "Thu"],
          values: [32.1, 34.8, 30.5, 36.0, 31.2, 33.8, 35.5],
        },
        trends_checkout: {
          labels: ["Fri", "Sat", "Sun", "Mon", "Tue", "Wed", "Thu"],
          values: [58.4, 53.2, 56.7, 66.6, 60.0, 63.1, 55.2],
        },
        trends_soft_skills: {
          labels: ["Fri", "Sat", "Sun", "Mon", "Tue", "Wed", "Thu"],
          values: [2.54, 3.11, 2.73, 3.1, 2.95, 2.57, 2.75],
        },
        trends_ops: {
          labels: ["Fri", "Sat", "Sun", "Mon", "Tue", "Wed", "Thu"],
          values: [31, 32, 33, 18, 26, 28, 11],
        },
        checkin_scores: [
          {
            shift: "Night Audit",
            count: 6,
            welcome: 2.33,
            id_check: 1.67,
            credit: 4.17,
            loyalty: 0.0,
            name_use: 2.67,
            amenities: 0.0,
            closing: 3.5,
            sales_lead: 0.0,
            upsell: 0.0,
            review: 0.0,
            score_pct: 31.7,
          },
          {
            shift: "Morning",
            count: 5,
            welcome: 0.75,
            id_check: 5.0,
            credit: 5.0,
            loyalty: 1.25,
            name_use: 1.5,
            amenities: 3.0,
            closing: 4.0,
            sales_lead: 0.0,
            upsell: 0.0,
            review: 0.0,
            score_pct: 45.4,
          },
          {
            shift: "Evening",
            count: 26,
            welcome: 2.5,
            id_check: 0.83,
            credit: 4.17,
            loyalty: 1.33,
            name_use: 2.0,
            amenities: 2.5,
            closing: 1.33,
            sales_lead: 0.67,
            upsell: 0.0,
            review: 0.0,
            score_pct: 34.4,
          },
        ],
        checkin_overall: {
          shift: "Overall",
          count: 37,
          welcome: 1.8,
          id_check: 2.5,
          credit: 4.5,
          loyalty: 1.3,
          name_use: 1.8,
          amenities: 2.7,
          closing: 2.4,
          sales_lead: 0.4,
          upsell: 0.0,
          review: 0.0,
          score_pct: 35.5,
        },
        checkout_scores: [
          {
            shift: "Night Audit",
            count: 10,
            greeting: 4.0,
            problem_resolution: 0.8,
            review_request: 0.0,
            closing: 4.3,
            total_score: 12.8,
            score_pct: 64.0,
          },
          {
            shift: "Morning",
            count: 15,
            greeting: 3.0,
            problem_resolution: 0.9,
            review_request: 0.0,
            closing: 3.3,
            total_score: 11.2,
            score_pct: 56.0,
          },
          {
            shift: "Evening",
            count: 2,
            greeting: 0.0,
            problem_resolution: 4.0,
            review_request: 0.0,
            closing: 2.0,
            total_score: 8.5,
            score_pct: 42.5,
          },
        ],
        checkout_overall: {
          shift: "Overall",
          count: 27,
          greeting: 3.3,
          problem_resolution: 0.9,
          review_request: 0.0,
          closing: 3.6,
          total_score: 11.7,
          score_pct: 55.2,
        },
        ops_issues: [
          { category: "Maintenance", priority: "High", summary: "Guest unable to access Room 430" },
          { category: "Maintenance", priority: "High", summary: "PMS system freezing during transactions" },
          { category: "Admin", priority: "High", summary: "Non-refundable prepaid reservation dispute" },
        ],
        soft_skills: [
          {
            device: "FRONTDESK1",
            shift: "Morning",
            overall_score: 3.25,
            metrics: [
              { name: "Empathy", score: 3.5, strengths: "Warmly acknowledged guests.", gaps: "Tone shifted during peak stress." },
              { name: "Warmth", score: 4.0, strengths: "Personalized greetings.", gaps: "Occasional informal side chatter." },
            ],
          },
        ],
        checkin_logs: [],
      };

      const response = await fetch(`${API_BASE_URL}/api/report/pdf`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!response.ok) {
        throw new Error(`Server returned ${response.status}`);
      }

      const blob = await response.blob();
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${reportHotelName.toLowerCase().replace(/\s+/g, "_")}_daily_report.pdf`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.URL.revokeObjectURL(url);
    } catch (err) {
      console.error("Report download error:", err);
      alert("Could not generate PDF report. Please check that the backend is running.");
    } finally {
      setIsGeneratingPdf(false);
    }
  };

  // Auto-scroll to newest transcript
  useEffect(() => {
    transcriptEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [transcript, partialText]);

  // 1. Prompt Rotation (silent background rotation, no countdown UI)
  useEffect(() => {
    if (PROMPTS.length === 0) return;
    const timer = setInterval(() => {
      setPromptIndex((idx) => (idx + 1) % PROMPTS.length);
    }, PROMPT_INTERVAL_SEC * 1000);
    return () => clearInterval(timer);
  }, []);

  // 2. Network Monitoring (Exact Wi-Fi vs Mobile Network via Capacitor)
  useEffect(() => {
    let listenerHandle = null;

    const applyStatus = (status) => {
      if (!status.connected) {
        setNetworkState({ online: false, label: "No Network" });
      } else if (status.connectionType === "wifi") {
        setNetworkState({ online: true, label: "Wi-Fi" });
      } else if (status.connectionType === "cellular") {
        setNetworkState({ online: true, label: "Mobile Network" });
      } else {
        setNetworkState({ online: true, label: "Connected" });
      }
    };

    const initNetwork = async () => {
      try {
        const status = await Network.getStatus();
        applyStatus(status);
        listenerHandle = await Network.addListener(
          "networkStatusChange",
          applyStatus
        );
      } catch {
        setNetworkState({
          online: navigator.onLine,
          label: navigator.onLine ? "Connected" : "No Network",
        });
      }
    };

    initNetwork();

    return () => {
      if (listenerHandle) {
        listenerHandle.remove();
      }
    };
  }, []);

  // 3. Battery Monitoring (< 50% triggers red overlay; 50% does NOT)
  useEffect(() => {
    let batteryObj = null;

    const updateBattery = () => {
      if (!batteryObj) return;
      const pct = Math.round(batteryObj.level * 100);
      setBatteryLevel(pct);
      setIsCharging(batteryObj.charging);
      if (pct >= 50) {
        setBatteryDismissed(false);
      }
    };

    if (navigator.getBattery) {
      navigator.getBattery().then((b) => {
        batteryObj = b;
        updateBattery();
        b.addEventListener("levelchange", updateBattery);
        b.addEventListener("chargingchange", updateBattery);
      });
    }

    // Re-show warning after 15s if temporarily dismissed while still < 50%
    const recheck = setInterval(() => {
      if (batteryLevel < 50 && !isCharging) {
        setBatteryDismissed(false);
      }
    }, 15000);

    return () => {
      clearInterval(recheck);
      if (batteryObj) {
        batteryObj.removeEventListener("levelchange", updateBattery);
        batteryObj.removeEventListener("chargingchange", updateBattery);
      }
    };
  }, [batteryLevel, isCharging]);

  // Helper: downsample Float32 audio to 16kHz Int16 PCM
  const downsampleToInt16 = (buffer, inputSampleRate) => {
    if (inputSampleRate === TARGET_SAMPLE_RATE) {
      const result = new Int16Array(buffer.length);
      for (let i = 0; i < buffer.length; i++) {
        const s = Math.max(-1, Math.min(1, buffer[i]));
        result[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
      }
      return result;
    }
    const ratio = inputSampleRate / TARGET_SAMPLE_RATE;
    const newLength = Math.round(buffer.length / ratio);
    const result = new Int16Array(newLength);
    let offsetResult = 0;
    let offsetBuffer = 0;
    while (offsetResult < result.length) {
      const nextOffsetBuffer = Math.round((offsetResult + 1) * ratio);
      let accum = 0;
      let count = 0;
      for (let i = offsetBuffer; i < nextOffsetBuffer && i < buffer.length; i++) {
        accum += buffer[i];
        count++;
      }
      const s = Math.max(-1, Math.min(1, accum / (count || 1)));
      result[offsetResult] = s < 0 ? s * 0x8000 : s * 0x7fff;
      offsetResult++;
      offsetBuffer = nextOffsetBuffer;
    }
    return result;
  };

  // Stop audio capture cleanly
  const stopAudio = useCallback(() => {
    if (processorRef.current) {
      processorRef.current.disconnect();
      processorRef.current.onaudioprocess = null;
      processorRef.current = null;
    }
    if (audioCtxRef.current) {
      audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
  }, []);

  // Connect WebSocket with keepalive heartbeat & fast reconnect (0.5s - 1.5s)
  const connectWebSocket = useCallback(() => {
    if (isUnmountingRef.current || isPausedRef.current) return;
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) return;

    setWsState(reconnectAttemptsRef.current === 0 ? "connecting" : "reconnecting");

    const ws = new WebSocket(WS_URL);
    ws.binaryType = "arraybuffer";
    wsRef.current = ws;

    ws.onopen = () => {
      reconnectAttemptsRef.current = 0;
      setWsState("connected");
      setErrorReason("");

      // Ping every 15s so Railway proxy doesn't kill idle sockets
      clearInterval(pingTimerRef.current);
      pingTimerRef.current = setInterval(() => {
        if (ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: "ping" }));
        }
      }, 15000);
    };

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.type === "pong" || data.type === "ping") return;

        if (data.text) {
          if (data.is_final) {
            setTranscript((prev) => [
              ...prev,
              { id: Date.now() + Math.random(), text: data.text },
            ]);
            setPartialText("");
          } else {
            setPartialText(data.text);
          }
        }
      } catch {
        if (typeof event.data === "string" && event.data.trim()) {
          setTranscript((prev) => [
            ...prev,
            { id: Date.now() + Math.random(), text: event.data.trim() },
          ]);
        }
      }
    };

    ws.onerror = () => {
      if (!isPausedRef.current) {
        setWsState("reconnecting");
      }
    };

    ws.onclose = () => {
      clearInterval(pingTimerRef.current);
      if (isUnmountingRef.current || isPausedRef.current) return;

      setWsState("reconnecting");
      const delay = Math.min(500 * Math.pow(1.2, reconnectAttemptsRef.current), 1500);
      reconnectAttemptsRef.current += 1;
      clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = setTimeout(connectWebSocket, delay);
    };
  }, []);

  // Start Mic Capture
  const startListening = useCallback(async () => {
    try {
      reconnectAttemptsRef.current = 0;
      clearTimeout(reconnectTimerRef.current);
      connectWebSocket();

      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
      });
      streamRef.current = stream;

      const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      audioCtxRef.current = audioCtx;
      const source = audioCtx.createMediaStreamSource(stream);

      const processor = audioCtx.createScriptProcessor(4096, 1, 1);
      processorRef.current = processor;

      processor.onaudioprocess = (e) => {
        if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) return;
        const floatData = e.inputBuffer.getChannelData(0);
        const pcm16 = downsampleToInt16(floatData, audioCtx.sampleRate);
        wsRef.current.send(pcm16.buffer);
      };

      source.connect(processor);
      processor.connect(audioCtx.destination);

      setListeningState("listening");
      setErrorReason("");
    } catch (err) {
      setListeningState("error");
      setErrorReason(
        err?.name === "NotAllowedError" ? "Mic permission denied" : "Mic unavailable"
      );
    }
  }, [connectWebSocket]);

  // Manual Pause / Resume toggle
  const toggleListening = () => {
    if (isPausedRef.current) {
      isPausedRef.current = false;
      setIsPaused(false);
      reconnectAttemptsRef.current = 0;
      clearTimeout(reconnectTimerRef.current);
      startListening();
    } else {
      isPausedRef.current = true;
      setIsPaused(true);
      clearTimeout(reconnectTimerRef.current);
      clearInterval(pingTimerRef.current);
      stopAudio();
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
      setListeningState("idle");
      setWsState("disconnected");
      setPartialText("");
    }
  };

  // Auto-start on launch
  useEffect(() => {
    isUnmountingRef.current = false;
    startListening();

    return () => {
      isUnmountingRef.current = true;
      clearTimeout(reconnectTimerRef.current);
      clearInterval(pingTimerRef.current);
      stopAudio();
      if (wsRef.current) {
        wsRef.current.close();
      }
    };
  }, [startListening, stopAudio]);

  // Derived Status Labels
  const showBatteryOverlay = batteryLevel < 50 && !batteryDismissed;

  const deviceStatus = (() => {
    if (listeningState === "error") {
      return {
        color: "#dc2626",
        title: "DEVICE ISSUE",
        sub: errorReason || "Audio error",
      };
    }
    if (isPaused) {
      return {
        color: "#6b7280",
        title: "DEVICE PAUSED",
        sub: "Tap LISTENING to resume",
      };
    }
    if (wsState === "reconnecting" || wsState === "connecting") {
      return {
        color: "#d97706",
        title: "CHECK DEVICE",
        sub: "Reconnecting...",
      };
    }
    return { color: "#16a34a", title: "DEVICE ACTIVE", sub: "Ready" };
  })();

  return (
    <div style={styles.screen}>
      {/* 1. Hotel Identity (tap to edit) */}
      <div
        style={styles.headerCard}
        onClick={() => {
          setDraftName(hotelInfo.name);
          setDraftLocation(hotelInfo.location);
          setShowSetup(true);
        }}
      >
        <div style={styles.hotelName}>
          {hotelInfo.name || "TAP TO SET HOTEL"}
        </div>
        <div style={styles.hotelLocation}>
          {hotelInfo.location || "City, State"}
        </div>
      </div>

      {/* 2. Suggested Prompt (timer removed) */}
      <div style={styles.promptCard}>
        <div style={styles.promptAction}>Ask the guest:</div>
        <div style={styles.promptText}>
          {PROMPTS.length > 0 ? `"${PROMPTS[promptIndex]}"` : "No prompt available"}
        </div>
      </div>

      {/* 3. Live Transcript */}
      <div style={styles.transcriptCard}>
        <div style={styles.transcriptHeader}>
          <span style={styles.transcriptTitle}>LIVE TRANSCRIPT</span>

          <div style={styles.headerActions}>
            <button
              onClick={handleDownloadReport}
              disabled={isGeneratingPdf}
              style={{
                ...styles.reportBtn,
                backgroundColor: isGeneratingPdf ? "#94a3b8" : "#2563eb",
                cursor: isGeneratingPdf ? "not-allowed" : "pointer",
              }}
            >
              {isGeneratingPdf ? "Generating..." : "PDF Report"}
            </button>

            <div
              style={{ ...styles.listeningBadge, cursor: "pointer" }}
              onClick={toggleListening}
            >
              <span
                style={{
                  color:
                    listeningState === "error" || listeningState === "listening"
                      ? "#dc2626"
                      : "#6b7280",
                  fontWeight: 700,
                  fontSize: 12,
                  letterSpacing: 0.4,
                }}
              >
                {listeningState === "listening"
                  ? "LISTENING"
                  : listeningState === "error"
                  ? "AUDIO ERROR"
                  : "NOT LISTENING"}
              </span>
              <span
                style={{
                  ...styles.statusDot,
                  backgroundColor:
                    listeningState === "listening" || listeningState === "error"
                      ? "#dc2626"
                      : "#6b7280",
                }}
              />
            </div>
          </div>
        </div>

        <div style={styles.transcriptBody}>
          {transcript.length === 0 && !partialText && (
            <div style={styles.emptyTranscript}>
              {isPaused
                ? "Paused — tap NOT LISTENING to resume."
                : wsState === "connected"
                ? "Waiting for speech..."
                : "Connecting to server..."}
            </div>
          )}
          {transcript.map((item) => (
            <div key={item.id} style={styles.transcriptLine}>
              {item.text}
            </div>
          ))}
          {partialText && <div style={styles.partialLine}>{partialText}</div>}
          <div ref={transcriptEndRef} />
        </div>
      </div>

      {/* 4. Bottom Status Strip */}
      <div style={styles.statusStrip}>
        <div style={styles.statusItem}>
          <span
            style={{ ...styles.bigDot, backgroundColor: deviceStatus.color }}
          />
          <div>
            <div style={styles.statusTitle}>{deviceStatus.title}</div>
            <div style={styles.statusSub}>{deviceStatus.sub}</div>
          </div>
        </div>

        <div style={styles.statusItem}>
          <span
            style={{
              ...styles.bigDot,
              backgroundColor: networkState.online ? "#16a34a" : "#dc2626",
            }}
          />
          <div>
            <div style={styles.statusTitle}>NETWORK</div>
            <div style={styles.statusSub}>{networkState.label}</div>
          </div>
        </div>
      </div>

      {/* 5. First-Time / Edit Hotel Setup Modal */}
      {showSetup && (
        <div
          style={{
            ...styles.batteryOverlay,
            backgroundColor: "rgba(17, 24, 39, 0.78)",
          }}
        >
          <form onSubmit={saveHotelInfo} style={styles.batteryModal}>
            <div style={styles.batteryTitle}>Setup Hotel</div>
            <input
              type="text"
              placeholder="Hotel Name (e.g., Sunset Inn)"
              value={draftName}
              onChange={(e) => setDraftName(e.target.value)}
              style={styles.input}
              required
            />
            <input
              type="text"
              placeholder="City, State (e.g., Fremont, California)"
              value={draftLocation}
              onChange={(e) => setDraftLocation(e.target.value)}
              style={{ ...styles.input, marginBottom: "16px" }}
              required
            />
            <button
              type="submit"
              style={{ ...styles.batteryBtn, backgroundColor: "#2563eb" }}
            >
              Save
            </button>
            {hotelInfo.name && (
              <button
                type="button"
                onClick={() => setShowSetup(false)}
                style={{
                  ...styles.batteryBtn,
                  backgroundColor: "#e5e7eb",
                  color: "#111827",
                  marginTop: "8px",
                }}
              >
                Cancel
              </button>
            )}
          </form>
        </div>
      )}

      {/* 6. Battery Warning Overlay (< 50%) */}
      {showBatteryOverlay && (
        <div style={styles.batteryOverlay}>
          <div style={styles.batteryModal}>
            <div style={styles.batteryIcon}>!</div>
            <div style={styles.batteryTitle}>Connect to charger</div>
            <div style={styles.batteryBody}>
              Battery is below 50%.
              <br />
              Please connect the device to power.
            </div>
            <button
              style={styles.batteryBtn}
              onClick={() => setBatteryDismissed(true)}
            >
              OK
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

const styles = {
  screen: {
    display: "flex",
    flexDirection: "column",
    height: "100vh",
    width: "100%",
    backgroundColor: "#ffffff",
    padding: "16px",
    boxSizing: "border-box",
    gap: "12px",
    fontFamily: "system-ui, -apple-system, BlinkMacSystemFont, sans-serif",
    overflow: "hidden",
    position: "relative",
  },
  headerCard: {
    backgroundColor: "#f4f6f9",
    borderRadius: "12px",
    padding: "14px 16px",
    textAlign: "center",
    flexShrink: 0,
    cursor: "pointer",
  },
  hotelName: {
    fontSize: "18px",
    fontWeight: 800,
    color: "#111827",
    letterSpacing: "0.5px",
  },
  hotelLocation: {
    fontSize: "13px",
    color: "#6b7280",
    marginTop: "2px",
  },
  promptCard: {
    backgroundColor: "#eff6ff",
    borderRadius: "12px",
    padding: "14px 16px",
    flexShrink: 0,
    minHeight: "96px",
    display: "flex",
    flexDirection: "column",
    justifyContent: "center",
  },
  promptAction: {
    fontSize: "14px",
    fontWeight: 700,
    color: "#111827",
    marginTop: "6px",
  },
  promptText: {
    fontSize: "16px",
    color: "#1f2937",
    marginTop: "4px",
    lineHeight: 1.35,
  },
  transcriptCard: {
    flex: 1,
    minHeight: 0,
    border: "1.5px solid #111827",
    borderRadius: "14px",
    padding: "14px",
    display: "flex",
    flexDirection: "column",
    backgroundColor: "#ffffff",
  },
  transcriptHeader: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: "10px",
    flexShrink: 0,
    gap: "8px",
  },
  headerActions: {
    display: "flex",
    alignItems: "center",
    gap: "10px",
  },
  reportBtn: {
    color: "#ffffff",
    border: "none",
    borderRadius: "6px",
    padding: "5px 10px",
    fontSize: "11px",
    fontWeight: 700,
    letterSpacing: "0.3px",
  },
  transcriptTitle: {
    fontSize: "13px",
    fontWeight: 800,
    color: "#111827",
    letterSpacing: "0.4px",
  },
  listeningBadge: {
    display: "flex",
    alignItems: "center",
    gap: "6px",
  },
  statusDot: {
    width: "12px",
    height: "12px",
    borderRadius: "50%",
    display: "inline-block",
  },
  transcriptBody: {
    flex: 1,
    overflowY: "auto",
    display: "flex",
    flexDirection: "column",
    gap: "10px",
  },
  transcriptLine: {
    fontSize: "15px",
    color: "#111827",
    lineHeight: 1.45,
  },
  partialLine: {
    fontSize: "15px",
    color: "#4b5563",
    fontStyle: "italic",
    lineHeight: 1.45,
  },
  emptyTranscript: {
    fontSize: "14px",
    color: "#9ca3af",
  },
  statusStrip: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    backgroundColor: "#f4f6f9",
    borderRadius: "12px",
    padding: "12px 16px",
    flexShrink: 0,
  },
  statusItem: {
    display: "flex",
    alignItems: "center",
    gap: "10px",
  },
  bigDot: {
    width: "12px",
    height: "12px",
    borderRadius: "50%",
    flexShrink: 0,
  },
  statusTitle: {
    fontSize: "12px",
    fontWeight: 800,
    color: "#111827",
  },
  statusSub: {
    fontSize: "11px",
    color: "#6b7280",
  },
  input: {
    width: "100%",
    padding: "10px 12px",
    marginBottom: "10px",
    borderRadius: "8px",
    border: "1px solid #d1d5db",
    fontSize: "14px",
    boxSizing: "border-box",
  },
  batteryOverlay: {
    position: "fixed",
    inset: 0,
    backgroundColor: "rgba(220, 38, 38, 0.78)",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    zIndex: 9999,
    padding: "24px",
  },
  batteryModal: {
    backgroundColor: "#ffffff",
    borderRadius: "16px",
    padding: "28px 24px",
    width: "100%",
    maxWidth: "320px",
    textAlign: "center",
    boxShadow: "0 12px 32px rgba(0,0,0,0.25)",
  },
  batteryIcon: {
    width: "44px",
    height: "44px",
    borderRadius: "50%",
    backgroundColor: "#dc2626",
    color: "#ffffff",
    fontSize: "24px",
    fontWeight: 800,
    display: "inline-flex",
    alignItems: "center",
    justifyContent: "center",
    marginBottom: "12px",
  },
  batteryTitle: {
    fontSize: "19px",
    fontWeight: 800,
    color: "#111827",
    marginBottom: "12px",
  },
  batteryBody: {
    fontSize: "14px",
    color: "#6b7280",
    lineHeight: 1.5,
    marginBottom: "20px",
  },
  batteryBtn: {
    backgroundColor: "#dc2626",
    color: "#ffffff",
    border: "none",
    borderRadius: "8px",
    padding: "12px 0",
    width: "100%",
    fontSize: "15px",
    fontWeight: 700,
    cursor: "pointer",
  },
};