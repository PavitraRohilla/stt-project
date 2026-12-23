FROM python:3.10-slim

WORKDIR /app

# System packages (ffmpeg aur audio ke liye)
RUN apt-get update && apt-get install -y \
    ffmpeg \
    git \
    libsndfile1 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch (image size chhota aur fast build rakhne ke liye)
RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Railway PORT variable automatically deta hai
CMD sh -c "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"