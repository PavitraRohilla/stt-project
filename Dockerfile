FROM python:3.10-slim

WORKDIR /app

# System packages (ffmpeg aur audio ke liye)
RUN apt-get update && apt-get install -y \
    ffmpeg \
    git \
    libsndfile1 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# pip upgrade karein taaki metadata error na aaye
RUN pip install --upgrade pip

# CPU-only PyTorch (--extra-index-url se baaki dependencies PyPI se milengi)
RUN pip install --no-cache-dir torch torchaudio --extra-index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Railway PORT variable automatically deta hai
CMD sh -c "cd backend && uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"