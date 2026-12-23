import nemo.collections.asr as nemo_asr
from engines.base import BaseASREngine

class ParakeetV3Engine(BaseASREngine):
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model = None

    def load_model(self):
        print(f"Loading {self.model_name}...")
        self.model = nemo_asr.models.ASRModel.from_pretrained(
            model_name=self.model_name
        )
        self.model.eval()
        print("Parakeet v3 model ready!")

    def transcribe(self, wav_path: str) -> str:
        if self.model is None:
            raise RuntimeError("Model load nahi hua hai.")
        output = self.model.transcribe([wav_path], verbose=False)
        return output[0].text.strip() if output else ""