export class STTSocketClient {
  constructor(url, { onOpen, onMessage, onClose, onError }) {
    this.url = url;
    this.ws = null;
    this.callbacks = { onOpen, onMessage, onClose, onError };
  }

  connect() {
    this.ws = new WebSocket(this.url);

    this.ws.onopen = () => {
      if (this.callbacks.onOpen) this.callbacks.onOpen();
    };

    this.ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (this.callbacks.onMessage) this.callbacks.onMessage(data);
      } catch (err) {
        console.error("Invalid JSON from server:", err);
      }
    };

    this.ws.onclose = () => {
      if (this.callbacks.onClose) this.callbacks.onClose();
    };

    this.ws.onerror = (err) => {
      if (this.callbacks.onError) this.callbacks.onError(err);
    };
  }

  sendAudio(blob) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(blob);
    }
  }

  disconnect() {
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
  }
}