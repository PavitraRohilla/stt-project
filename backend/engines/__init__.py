from engines.parakeet import ParakeetV3Engine

def get_asr_engine(engine_name: str, model_name: str):
    if engine_name == "parakeet_v3":
        return ParakeetV3Engine(model_name=model_name)
    raise ValueError(f"Unsupported ASR_ENGINE: {engine_name}")