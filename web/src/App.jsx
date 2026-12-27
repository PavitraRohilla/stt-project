import React, { useState, useRef, useEffect } from "react";

const RAILWAY_URL =
  import.meta.env.VITE_API_URL || "https://stt-project-production-3a32140c.up.railway.app";

// Convert https:// to wss:// for WebSocket connection
const WS_URL = RAILWAY_URL.replace(/^https?:\/\//, "wss://") + "/ws";

export default function App() {
  const [isRecording, setIsRecording] = useState(false);
  const [transcript, setTranscript] = useState("");
  const [status, setStatus] = useState("Ready");

  const socketRef = useRef(null);
  const mediaRecorderRef = useRef(null);
  const streamRef = useRef(null);
  const textareaRef = useRef(null);
  const isRecordingRef = useRef(false);

  // Auto-scroll textarea to bottom when new text arrives
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.scrollTop = textareaRef.current.scrollHeight;
    }
  }, [transcript]);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      stopRecording();
    };
  }, []);

  const startRecording = async () => {
    try {
      setStatus("Connecting...");
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;

      const ws = new WebSocket(WS_URL);
      socketRef.current = ws;

      ws.onopen = () => {
        setStatus("Listening...");
        setIsRecording(true);
        isRecordingRef.current = true;

        const mediaRecorder = new MediaRecorder(stream, {
          mimeType: "audio/webm",
        });
        mediaRecorderRef.current = mediaRecorder;

        mediaRecorder.ondataavailable = (event) => {
          if (event.data.size > 0 && ws.readyState === WebSocket.OPEN) {
            ws.send(event.data);
          }
        };

        // Send audio chunks every 500ms
        mediaRecorder.start(500);
      };

      ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          if (data.type === "ping") return;
          const text = data.text || data.transcript || "";
          if (text) {
            // Replace mode: zero repetition, auto-corrects earlier words
            setTranscript(text);
          }
        } catch {
          if (event.data) {
            setTranscript(event.data);
          }
        }
      };

      ws.onerror = (err) => {
        console.error("WebSocket Error:", err);
        setStatus("Connection Error");
        stopRecording();
      };

      ws.onclose = () => {
        if (isRecordingRef.current) {
          setStatus("Disconnected");
          setIsRecording(false);
          isRecordingRef.current = false;
        }
      };
    } catch (err) {
      console.error("Microphone Error:", err);
      setStatus("Microphone access denied");
    }
  };

  const stopRecording = () => {
    isRecordingRef.current = false;
    if (
      mediaRecorderRef.current &&
      mediaRecorderRef.current.state !== "inactive"
    ) {
      mediaRecorderRef.current.stop();
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (socketRef.current) {
      socketRef.current.close();
      socketRef.current = null;
    }
    setIsRecording(false);
    setStatus("Stopped");
  };

  const clearTranscript = () => {
    setTranscript("");
    setStatus(isRecording ? "Listening..." : "Ready");
  };

  return (
    <div style={styles.page}>
      <div style={styles.container}>
        <div style={styles.header}>
          <span
            style={{
              ...styles.dot,
              backgroundColor: isRecording ? "#ef4444" : "#52525b",
              boxShadow: isRecording ? "0 0 10px #ef4444" : "none",
            }}
          />
          <span style={styles.statusText}>{status}</span>
        </div>

        <textarea
          ref={textareaRef}
          value={transcript}
          onChange={(e) => setTranscript(e.target.value)}
          placeholder="Transcript will appear here..."
          style={styles.textarea}
        />

        <div style={styles.controls}>
          {!isRecording ? (
            <button onClick={startRecording} style={{ ...styles.btn, ...styles.startBtn }}>
              Start
            </button>
          ) : (
            <button onClick={stopRecording} style={{ ...styles.btn, ...styles.stopBtn }}>
              Stop
            </button>
          )}
          <button onClick={clearTranscript} style={{ ...styles.btn, ...styles.clearBtn }}>
            Clear
          </button>
        </div>
      </div>
    </div>
  );
}

const styles = {
  page: {
    minHeight: "100vh",
    width: "100%",
    backgroundColor: "#000000",
    color: "#ffffff",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    padding: "20px",
    boxSizing: "border-box",
    fontFamily: "system-ui, -apple-system, sans-serif",
  },
  container: {
    width: "100%",
    maxWidth: "780px",
    display: "flex",
    flexDirection: "column",
    gap: "16px",
  },
  header: {
    display: "flex",
    alignItems: "center",
    gap: "10px",
  },
  dot: {
    width: "10px",
    height: "10px",
    borderRadius: "50%",
    transition: "all 0.2s ease",
  },
  statusText: {
    fontSize: "14px",
    color: "#a1a1aa",
    letterSpacing: "0.3px",
  },
  textarea: {
    width: "100%",
    height: "360px",
    backgroundColor: "#09090b",
    color: "#f4f4f5",
    border: "1px solid #27272a",
    borderRadius: "12px",
    padding: "18px",
    fontSize: "16px",
    lineHeight: "1.6",
    resize: "vertical",
    outline: "none",
    boxSizing: "border-box",
    overflowY: "auto",
  },
  controls: {
    display: "flex",
    gap: "12px",
  },
  btn: {
    padding: "12px 28px",
    borderRadius: "10px",
    fontSize: "15px",
    fontWeight: "600",
    cursor: "pointer",
    border: "1px solid transparent",
    transition: "opacity 0.2s ease",
  },
  startBtn: {
    backgroundColor: "#ffffff",
    color: "#000000",
  },
  stopBtn: {
    backgroundColor: "#dc2626",
    color: "#ffffff",
  },
  clearBtn: {
    backgroundColor: "#18181b",
    color: "#e4e4e7",
    borderColor: "#27272a",
  },
};