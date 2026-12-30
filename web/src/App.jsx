import React, { useEffect, useRef, useState, useCallback } from "react";
import { Capacitor } from "@capacitor/core";
import { Filesystem, Directory } from "@capacitor/filesystem";
import { Share } from "@capacitor/share";
import { Network } from "@capacitor/network";

const WS_URL = "wss://stt-project-production-3a32140c.up.railway.app/ws";
const API_BASE_URL = "https://stt-project-production-3a32140c.up.railway.app";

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
const CONVERSATIONS_KEY = "suniyo_live_conversations";

const formatLocalTime = (isoOrTime) => {
  if (!isoOrTime) return "";
  const d = new Date(isoOrTime);
  if (isNaN(d.getTime())) return isoOrTime;
  return d.toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
};

export default function App() {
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

  const [conversations, setConversations] = useState(() => {
    try {
      const saved = localStorage.getItem(CONVERSATIONS_KEY);
      return saved ? JSON.parse(saved) : [];
    } catch {
      return [];
    }
  });
  const [partialText, setPartialText] = useState("");
  const [listeningState, setListeningState] = useState("idle");
  const [isPaused, setIsPaused] = useState(false);
  const [errorReason, setErrorReason] = useState("");
  const [wsState, setWsState] = useState("connecting");
  const [isGeneratingPdf, setIsGeneratingPdf] = useState(false);
  const [downloadPopup, setDownloadPopup] = useState(null);
  const [downloadingRecId, setDownloadingRecId] = useState(null);

  const [networkState, setNetworkState] = useState({
    online: navigator.onLine,
    label: navigator.onLine ? "Checking..." : "No Network",
  });

  const [promptIndex, setPromptIndex] = useState(0);

  const [batteryLevel, setBatteryLevel] = useState(100);
  const [isCharging, setIsCharging] = useState(false);
  const [batteryDismissed, setBatteryDismissed] = useState(false);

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

  useEffect(() => {
    try {
      localStorage.setItem(CONVERSATIONS_KEY, JSON.stringify(conversations));
    } catch {
      // storage full fallback
    }
  }, [conversations]);

  const totalMessagesCount = conversations.reduce(
    (sum, conv) => sum + (conv.messages?.length || 0),
    0
  );

  const handleClearTranscript = () => {
    if (conversations.length === 0) return;
    if (window.confirm("Clear saved conversations?")) {
      setConversations([]);
      localStorage.removeItem(CONVERSATIONS_KEY);
    }
  };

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

  const blobToBase64 = (blob) =>
    new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onloadend = () => {
        const result = reader.result;
        resolve(result.split(",")[1]);
      };
      reader.onerror = reject;
      reader.readAsDataURL(blob);
    });

  const saveOrShareBlob = async (blob, fileName, title, text) => {
    if (Capacitor.isNativePlatform()) {
      const base64Data = await blobToBase64(blob);
      const savedFile = await Filesystem.writeFile({
        path: fileName,
        data: base64Data,
        directory: Directory.Cache,
      });

      await Share.share({
        title,
        text,
        url: savedFile.uri,
        dialogTitle: `Open or Save ${fileName}`,
      });
    } else {
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = fileName;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.URL.revokeObjectURL(url);
    }
  };

  const handleDownloadReport = async (e) => {
    if (e) e.stopPropagation();
    if (totalMessagesCount === 0) {
      alert("No transcript recorded yet. Please capture some audio first.");
      return;
    }

    setIsGeneratingPdf(true);
    try {
      const reportHotelName = hotelInfo.name || "Hotel Front Desk";
      const fileName = `${reportHotelName
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, "_")}_daily_report.pdf`;

      const formattedLines = [];
      conversations.forEach((conv) => {
        formattedLines.push(
          `--- ${conv.id.toUpperCase()} (Started: ${formatLocalTime(
            conv.startTime
          )}${
            conv.endTime ? `, Ended: ${formatLocalTime(conv.endTime)}` : ""
          }) ---`
        );
        conv.messages.forEach((m) => {
          formattedLines.push(
            `[${m.offset || formatLocalTime(m.timestamp)}] ${m.text}`
          );
        });
      });

      const response = await fetch(
        `${API_BASE_URL}/api/report/generate-from-transcript`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            hotel_name: reportHotelName,
            transcript: formattedLines,
            terminals: ["FRONTDESK1"],
          }),
        }
      );

      if (!response.ok) {
        const errData = await response.json().catch(() => ({}));
        throw new Error(errData.error || `Server returned ${response.status}`);
      }

      const pdfBlob = await response.blob();

      const recordings = conversations
        .filter((c) => c.audioUrl)
        .map((c, idx) => ({
          id: c.id || `rec_${idx}`,
          label: `Recording ${idx + 1}${
            c.endTime ? ` (Ended ${formatLocalTime(c.endTime)})` : ""
          }`,
          fileName: `${c.id || `recording_${idx + 1}`}.wav`,
          url: `${API_BASE_URL}${c.audioUrl}`,
        }));

      setDownloadPopup({
        hotelName: reportHotelName,
        pdfBlob,
        pdfFileName: fileName,
        recordings,
      });
    } catch (err) {
      console.error("Report download error:", err);
      alert(`Could not generate AI report: ${err.message}`);
    } finally {
      setIsGeneratingPdf(false);
    }
  };

  const handleSavePdfFromPopup = async () => {
    if (!downloadPopup?.pdfBlob) return;
    try {
      await saveOrShareBlob(
        downloadPopup.pdfBlob,
        downloadPopup.pdfFileName,
        `${downloadPopup.hotelName} Daily Report`,
        "Daily Operations & Coaching Report (PDF)"
      );
    } catch (err) {
      alert(`Could not download PDF: ${err.message}`);
    }
  };

  const handleSaveRecordingFromPopup = async (rec) => {
    setDownloadingRecId(rec.id);
    try {
      const res = await fetch(rec.url);
      if (!res.ok) {
        throw new Error("Recording not found or expired (48h retention).");
      }
      const audioBlob = await res.blob();
      await saveOrShareBlob(
        audioBlob,
        rec.fileName,
        rec.label,
        "Call Audio Recording (.wav)"
      );
    } catch (err) {
      alert(`Could not download recording: ${err.message}`);
    } finally {
      setDownloadingRecId(null);
    }
  };

  useEffect(() => {
    transcriptEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [conversations, partialText]);

  useEffect(() => {
    if (PROMPTS.length === 0) return;
    const timer = setInterval(() => {
      setPromptIndex((idx) => (idx + 1) % PROMPTS.length);
    }, PROMPT_INTERVAL_SEC * 1000);
    return () => clearInterval(timer);
  }, []);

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

        if (data.type === "conversation_boundary") {
          if (data.action === "start") {
            setConversations((prev) => {
              if (prev.some((c) => c.id === data.conversation_id)) return prev;
              return [
                ...prev,
                {
                  id: data.conversation_id,
                  startTime: data.timestamp || "",
                  endTime: null,
                  audioUrl: null,
                  messages: [],
                },
              ];
            });
          } else if (data.action === "end") {
            setConversations((prev) =>
              prev.map((conv) =>
                conv.id === data.conversation_id
                  ? {
                      ...conv,
                      endTime: data.timestamp || "",
                      audioUrl: data.audio_url || null,
                    }
                  : conv
              )
            );
          }
          return;
        }

        if (data.text) {
          if (data.is_final !== false) {
            const convId = data.conversation_id || "conv_001";
            const newMsg = {
              id: Date.now() + Math.random(),
              text: data.text,
              timestamp: data.timestamp || "",
              offset: data.offset || "00:00",
            };

            setConversations((prev) => {
              const exists = prev.some((c) => c.id === convId);
              if (!exists) {
                return [
                  ...prev,
                  {
                    id: convId,
                    startTime: data.timestamp || "",
                    endTime: null,
                    audioUrl: null,
                    messages: [newMsg],
                  },
                ];
              }
              return prev.map((conv) =>
                conv.id === convId
                  ? { ...conv, messages: [...conv.messages, newMsg] }
                  : conv
              );
            });
            setPartialText("");
          } else {
            setPartialText(data.text);
          }
        }
      } catch {
        if (typeof event.data === "string" && event.data.trim()) {
          const fallbackMsg = {
            id: Date.now() + Math.random(),
            text: event.data.trim(),
            timestamp: "",
            offset: "",
          };
          setConversations((prev) => {
            if (prev.length === 0) {
              return [
                {
                  id: "conv_001",
                  startTime: "",
                  endTime: null,
                  audioUrl: null,
                  messages: [fallbackMsg],
                },
              ];
            }
            const last = prev[prev.length - 1];
            return [
              ...prev.slice(0, -1),
              { ...last, messages: [...last.messages, fallbackMsg] },
            ];
          });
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
        sub: "Tap NOT LISTENING to resume",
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
      {/* 1. Top Header */}
      <div
        style={styles.headerCard}
        onClick={() => {
          setDraftName(hotelInfo.name);
          setDraftLocation(hotelInfo.location);
          setShowSetup(true);
        }}
      >
        <div style={styles.headerTextGroup}>
          <div style={styles.hotelName}>
            {hotelInfo.name || "TAP TO SET HOTEL"}
          </div>
          <div style={styles.hotelLocation}>
            {hotelInfo.location || "City, State"}
          </div>
        </div>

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
      </div>

      {/* 2. Suggested Prompt */}
      <div style={styles.promptCard}>
        <div style={styles.promptAction}>Ask the guest:</div>
        <div style={styles.promptText}>
          {PROMPTS.length > 0 ? `"${PROMPTS[promptIndex]}"` : "No prompt available"}
        </div>
      </div>

      {/* 3. Live Transcript (Inline audio player removed) */}
      <div style={styles.transcriptCard}>
        <div style={styles.transcriptHeader}>
          <span style={styles.transcriptTitle}>LIVE TRANSCRIPT</span>

          <div style={styles.headerActions}>
            <button
              onClick={handleClearTranscript}
              style={{
                ...styles.clearBtn,
                cursor: conversations.length === 0 ? "not-allowed" : "pointer",
                opacity: conversations.length === 0 ? 0.5 : 1,
              }}
              disabled={conversations.length === 0}
            >
              Clear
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
          {conversations.length === 0 && !partialText && (
            <div style={styles.emptyTranscript}>
              {isPaused
                ? "Paused — tap NOT LISTENING to resume."
                : wsState === "connected"
                ? "Waiting for speech..."
                : "Connecting to server..."}
            </div>
          )}

          {conversations.map((conv) => (
            <div key={conv.id} style={styles.convBlock}>
              <div style={styles.convDividerStart}>
                {conv.id.toUpperCase()}
                {conv.startTime
                  ? ` • Started ${formatLocalTime(conv.startTime)}`
                  : ""}
              </div>

              {conv.messages.map((msg) => (
                <div key={msg.id} style={styles.messageRow}>
                  <div style={styles.messageMeta}>
                    {msg.timestamp ? formatLocalTime(msg.timestamp) : ""}
                    {msg.offset ? ` (${msg.offset})` : ""}
                  </div>
                  <div style={styles.messageBubble}>{msg.text}</div>
                </div>
              ))}

              {conv.endTime && (
                <div style={styles.convDividerEnd}>
                  <div>Ended {formatLocalTime(conv.endTime)}</div>
                </div>
              )}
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

      {/* 5. Download Report & Recordings Popup */}
      {downloadPopup && (
        <div
          style={{
            ...styles.batteryOverlay,
            backgroundColor: "rgba(17, 24, 39, 0.72)",
          }}
        >
          <div style={styles.batteryModal}>
            <div style={styles.batteryTitle}>Report Ready</div>
            <div style={styles.batteryBody}>
              Aapka PDF report ready hai. Neeche se report aur call recording
              download kar sakte hain.
            </div>

            <button
              onClick={handleSavePdfFromPopup}
              style={{
                ...styles.batteryBtn,
                backgroundColor: "#2563eb",
                marginBottom: "10px",
              }}
            >
              Download PDF Report
            </button>

            {downloadPopup.recordings.length > 0 ? (
              <div style={styles.recordingsList}>
                {downloadPopup.recordings.map((rec) => (
                  <button
                    key={rec.id}
                    disabled={downloadingRecId === rec.id}
                    onClick={() => handleSaveRecordingFromPopup(rec)}
                    style={styles.recordingBtn}
                  >
                    {downloadingRecId === rec.id
                      ? "Downloading..."
                      : `Download ${rec.label}`}
                  </button>
                ))}
              </div>
            ) : (
              <div style={styles.noRecText}>
                Is report ke liye koi recording available nahi hai.
              </div>
            )}

            <button
              onClick={() => setDownloadPopup(null)}
              style={{
                ...styles.batteryBtn,
                backgroundColor: "#e5e7eb",
                color: "#111827",
                marginTop: "12px",
              }}
            >
              Close
            </button>
          </div>
        </div>
      )}

      {/* 6. First-Time / Edit Hotel Setup Modal */}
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

      {/* 7. Battery Warning Overlay (< 50%) */}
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
    padding: "14px",
    boxSizing: "border-box",
    gap: "10px",
    fontFamily: "system-ui, -apple-system, BlinkMacSystemFont, sans-serif",
    overflow: "hidden",
    position: "relative",
  },
  headerCard: {
    backgroundColor: "#f4f6f9",
    borderRadius: "12px",
    padding: "12px 14px",
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    flexShrink: 0,
    cursor: "pointer",
    gap: "10px",
  },
  headerTextGroup: {
    textAlign: "left",
    minWidth: 0,
    flex: 1,
  },
  hotelName: {
    fontSize: "17px",
    fontWeight: 800,
    color: "#111827",
    letterSpacing: "0.4px",
    whiteSpace: "nowrap",
    overflow: "hidden",
    textOverflow: "ellipsis",
  },
  hotelLocation: {
    fontSize: "12px",
    color: "#6b7280",
    marginTop: "2px",
  },
  promptCard: {
    backgroundColor: "#eff6ff",
    borderRadius: "10px",
    padding: "8px 12px",
    flexShrink: 0,
    minHeight: "52px",
    display: "flex",
    flexDirection: "column",
    justifyContent: "center",
  },
  promptAction: {
    fontSize: "11px",
    fontWeight: 700,
    color: "#1e40af",
    textTransform: "uppercase",
    letterSpacing: "0.3px",
  },
  promptText: {
    fontSize: "13px",
    color: "#1f2937",
    marginTop: "2px",
    lineHeight: 1.3,
  },
  transcriptCard: {
    flex: 1,
    minHeight: 0,
    border: "1.5px solid #111827",
    borderRadius: "14px",
    padding: "12px",
    display: "flex",
    flexDirection: "column",
    backgroundColor: "#ffffff",
  },
  transcriptHeader: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: "8px",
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
    borderRadius: "8px",
    padding: "8px 12px",
    fontSize: "12px",
    fontWeight: 700,
    letterSpacing: "0.3px",
    flexShrink: 0,
  },
  clearBtn: {
    color: "#ffffff",
    backgroundColor: "#ef4444",
    border: "none",
    borderRadius: "6px",
    padding: "4px 8px",
    fontSize: "11px",
    fontWeight: 700,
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
    gap: "12px",
    paddingRight: "2px",
  },
  convBlock: {
    display: "flex",
    flexDirection: "column",
    gap: "8px",
    paddingBottom: "8px",
    borderBottom: "1px dashed #e5e7eb",
  },
  convDividerStart: {
    fontSize: "11px",
    fontWeight: 700,
    color: "#6b7280",
    textAlign: "center",
    backgroundColor: "#f3f4f6",
    borderRadius: "6px",
    padding: "3px 8px",
    letterSpacing: "0.3px",
  },
  convDividerEnd: {
    fontSize: "11px",
    color: "#6b7280",
    textAlign: "center",
    marginTop: "2px",
  },
  messageRow: {
    display: "flex",
    flexDirection: "column",
    alignItems: "flex-start",
    gap: "2px",
  },
  messageMeta: {
    fontSize: "10px",
    color: "#6b7280",
    padding: "0 4px",
  },
  messageBubble: {
    fontSize: "14px",
    lineHeight: 1.4,
    padding: "8px 11px",
    borderRadius: "10px",
    backgroundColor: "#f3f4f6",
    color: "#111827",
    maxWidth: "95%",
    wordWrap: "break-word",
  },
  partialLine: {
    fontSize: "14px",
    color: "#4b5563",
    fontStyle: "italic",
    lineHeight: 1.4,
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
    padding: "10px 14px",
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
  recordingsList: {
    display: "flex",
    flexDirection: "column",
    gap: "8px",
    maxHeight: "180px",
    overflowY: "auto",
  },
  recordingBtn: {
    width: "100%",
    padding: "10px 12px",
    borderRadius: "8px",
    border: "1px solid #d1d5db",
    backgroundColor: "#f9fafb",
    color: "#111827",
    fontSize: "13px",
    fontWeight: 600,
    cursor: "pointer",
  },
  noRecText: {
    fontSize: "12px",
    color: "#6b7280",
    marginTop: "4px",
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