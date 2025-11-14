import vosk
import numpy as np
import wave
import tempfile
import json
import soundfile as sf

# Load offline Vosk model once
MODEL_PATH = "vosk-model-small-en-us-0.15"  # Download and place locally
model = vosk.Model(MODEL_PATH)

def transcribe_audio(audio, sample_rate):
    """
    audio: numpy array
    Returns text and confidence
    """
    # Save temporary wav file
    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp_wav:
        sf.write(tmp_wav.name, audio, sample_rate)
        wf = wave.open(tmp_wav.name, "rb")
        rec = vosk.KaldiRecognizer(model, wf.getframerate())
        results = []
        while True:
            data = wf.readframes(4000)
            if len(data) == 0:
                break
            if rec.AcceptWaveform(data):
                results.append(json.loads(rec.Result()))
        results.append(json.loads(rec.FinalResult()))
        # Combine all text
        text = " ".join([r.get("text","") for r in results])
        confidence = np.mean([r.get("confidence",0.95) for r in results if "confidence" in r]) if results else 0.95
        return text, confidence
