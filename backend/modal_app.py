import modal

app = modal.App("hotel-call-stt-gpu")


image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install(
        "fastapi",
        "uvicorn[standard]",
        "numpy",
        "spacy",
        "torch",
        "nemo_toolkit[asr]",
    )
    .run_commands("python -m spacy download en_core_web_sm")
    .add_local_file("main.py", remote_path="/root/main.py")
)

@app.function(
    image=image,
    gpu="T4",                 # Parakeet 0.6B ke liye T4 GPU kaafi fast hai
    min_containers=0,         # 0 = idle mein zero credit use
    scaledown_window=300,     # 5 min idle rehne ke baad hi shutdown hoga
    timeout=3600,             # 1 hour max WebSocket session
)
@modal.asgi_app()
def fastapi_app():
    import sys
    sys.path.insert(0, "/root")
    from main import app as web_app
    return web_app