import sounddevice as sd
import numpy as np
import requests
import tempfile
import scipy.io.wavfile as wav
from pyannote.audio import Inference
import torch
import time

# Load pyannote embedding model for speaker identification
embedding_model = Inference("pyannote/embedding", device=torch.device("cuda"))

def record_speaker():
    """Record 30 seconds of audio and compute speaker embedding"""
    sample_rate = 16000
    duration = 30
    print(f"\nRecording for {duration} seconds... Speak clearly and consistently.")
    
    # Record audio
    recording = sd.rec(int(duration * sample_rate), 
                      samplerate=sample_rate,
                      channels=1,
                      dtype='float32')
    sd.wait()
    
    # Save to temp WAV file
    temp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    wav.write(temp_wav.name, sample_rate, recording)
    
    # Compute speaker embedding
    waveform = torch.from_numpy(recording.T)
    embedding_output = embedding_model({
        "waveform": waveform,
        "sample_rate": sample_rate
    })
    embedding_data = embedding_output.data
    embedding = np.mean(embedding_data, axis=0)
    
    # Get speaker name
    name = input("\nEnter name for this speaker: ")
    
    # Send to API
    API_URL = "http://localhost:6644/api/ingest"
    response = requests.post(
        f"{API_URL}/save-speaker",
        json={
            "name": name,
            "speech_fingerprint": embedding.tolist(),
            "confidence": 0.9  # High confidence for direct recording
        }
    )
    
    if response.status_code == 200:
        print(f"Successfully saved speaker profile for {name}")
    else:
        print(f"Error saving speaker: {response.text}")

if __name__ == "__main__":
    record_speaker() 