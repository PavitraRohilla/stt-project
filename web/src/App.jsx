import { useState, useRef, useEffect } from "react";

const WS_URL = import.meta.env.VITE_WS_URL || "ws://localhost:8000/ws/transcribe";
const CHUNK_SECONDS = Number(import.meta.env.VITE_CHUNK_SECONDS || 1.5);

export default function App() {
  const [status, setStatus] = useState("Disconnected");
  const [isRecording, setIsRecording] = useState(false);
  const [transcript, setTranscript] = useState([]);

  const wsRef = useRef(null);
  const streamRef = useRef(null);
  const recordIntervalRef = useRef(null);
  const bottomRef = useRef(null);

  // Naya text aane par automatically neeche scroll karega
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [transcript]);

  // Har chunk ko complete standalone WebM file ki tarah bhejega (header drop nahi hoga)
  const sendChunk = (stream, ws) => {
    if (!stream || ws.readyState !== WebSocket.OPEN) return;

    const recorder = new MediaRecorder(stream, { mimeType: "audio/webm" });
    recorder.ondataavailable = (event) => {
      if (event.data.size > 0 && ws.readyState === WebSocket.OPEN) {
        ws.send(event.data);
      }
    };
    recorder.start();

    setTimeout(() => {
      if (recorder.state !== "inactive") {
        recorder.stop();
      }
    }, CHUNK_SECONDS * 1000);
  };

  const startCall = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;

      const ws = new WebSocket(WS_URL);
      wsRef.current = ws;

      ws.onopen = () => {
        setStatus("Live");
        setIsRecording(true);

        // Turant pehla chunk record karein
        sendChunk(stream, ws);

        // Har CHUNK_SECONDS par naya valid WebM chunk bhejein
        recordIntervalRef.current = setInterval(() => {
          sendChunk(stream, ws);
        }, CHUNK_SECONDS * 1000);
      };

      ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          if (data.text && data.text.trim()) {
            setTranscript((prev) => [...prev, data.text.trim()]);
          }
        } catch {
          if (event.data.trim()) {
            setTranscript((prev) => [...prev, event.data.trim()]);
          }
        }
      };

      ws.onclose = () => {
        clearInterval(recordIntervalRef.current);
        setStatus("Disconnected");
        setIsRecording(false);
      };

      ws.onerror = () => {
        clearInterval(recordIntervalRef.current);
        setStatus("Error");
        setIsRecording(false);
      };
    } catch (err) {
      console.error("Mic/WS error:", err);
      setStatus("Mic Error");
    }
  };

  const stopCall = () => {
    clearInterval(recordIntervalRef.current);
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
    }
    if (wsRef.current) {
      wsRef.current.close();
    }
    setIsRecording(false);
    setStatus("Disconnected");
  };

  const clearText = () => setTranscript([]);

  return (
    <div style={styles.page}>
      <div style={styles.controls}>
        <span style={styles.status}>{status}</span>
        {!isRecording ? (
          <button onClick={startCall} style={styles.startBtn}>
            Start
          </button>
        ) : (
          <button onClick={stopCall} style={styles.stopBtn}>
            Stop
          </button>
        )}
        <button onClick={clearText} style={styles.clearBtn}>
          Clear
        </button>
      </div>

      <div style={styles.transcriptBox}>
        {transcript.length === 0 ? (
          <p style={styles.placeholder}>Listening text will appear here...</p>
        ) : (
          <p style={styles.line}>{transcript.join(" ")}</p>
        )}
        <div ref={bottomRef} />
      </div>
    </div>
  );
}

const styles = {
  page: {
    maxWidth: "720px",
    margin: "40px auto",
    padding: "20px",
    fontFamily: "system-ui, -apple-system, sans-serif",
  },
  controls: {
    display: "flex",
    alignItems: "center",
    gap: "12px",
    marginBottom: "20px",
  },
  status: {
    fontSize: "14px",
    color: "#555",
    marginRight: "auto",
  },
  startBtn: {
    padding: "8px 18px",
    backgroundColor: "#16a34a",
    color: "#fff",
    border: "none",
    borderRadius: "6px",
    cursor: "pointer",
    fontSize: "14px",
  },
  stopBtn: {
    padding: "8px 18px",
    backgroundColor: "#dc2626",
    color: "#fff",
    border: "none",
    borderRadius: "6px",
    cursor: "pointer",
    fontSize: "14px",
  },
  clearBtn: {
    padding: "8px 16px",
    backgroundColor: "#f3f4f6",
    color: "#111",
    border: "1px solid #d1d5db",
    borderRadius: "6px",
    cursor: "pointer",
    fontSize: "14px",
  },
  transcriptBox: {
    minHeight: "300px",
    maxHeight: "65vh",
    overflowY: "auto",
    padding: "20px",
    backgroundColor: "#ffffff",
    border: "1px solid #e5e7eb",
    borderRadius: "10px",
    lineHeight: "1.6",
    fontSize: "16px",
    color: "#1f2937",
  },
  line: {
    margin: 0,
  },
  placeholder: {
    color: "#9ca3af",
    margin: 0,
  },
};