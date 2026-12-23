from abc import ABC, abstractmethod

class BaseASREngine(ABC):
    @abstractmethod
    def load_model(self):
        """Model ko memory/GPU mein load karein."""
        pass

    @abstractmethod
    def transcribe(self, wav_path: str) -> str:
        """16kHz mono WAV file se transcribed text return karein."""
        pass