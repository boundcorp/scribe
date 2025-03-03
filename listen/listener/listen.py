import math
import time
import numpy as np
import sounddevice as sd
import webrtcvad
import whisperx
import tempfile
import scipy.io.wavfile as wav
import torch
import queue
import warnings
import torchaudio
import torch.nn.functional as F
from pyannote.audio import Inference
import requests

# Filter out unwanted warnings.
warnings.filterwarnings("ignore", message=r".*degrees of freedom is <= 0.*")
warnings.filterwarnings("ignore", message=r".*TensorFloat-32.*")
warnings.filterwarnings("ignore", message=r".*No active speech found in audio.*")

def green(text):
    return "\033[92m%s\033[0m" % text

def yellow(text):
    return "\033[93m%s\033[0m" % text

def red(text):
    return "\033[91m%s\033[0m" % text

def color(text, score):
    if not score:
        return text
    if score > 0.7:
        return green(text)
    elif score > 0.4:
        return yellow(text)
    else:
        return red(text)

# --- Configuration ---
sample_rate = 16000         # Must be one of {8000, 16000, 32000, 48000}
frame_duration_ms = 30      # Duration (in milliseconds) of each frame for VAD
frame_size = int(sample_rate * frame_duration_ms / 1000)  # Samples per frame

# Use webrtcvad with higher aggressiveness (lower sensitivity to noise)
vad_aggressiveness = 1      # 0: less aggressive, 3: very aggressive
vad = webrtcvad.Vad(vad_aggressiveness)

max_silence_frames = 10     # Consecutive non-speech frames to mark end of an utterance

# Load WhisperX model (using GPU)
print("Loading WhisperX model...")
model = whisperx.load_model("large-v2", device="cuda", language="en")
print("WhisperX model loaded. Listening for speech...\n")

# Load pyannote embedding model for speaker identification.
embedding_model = Inference("pyannote/embedding", device=torch.device("cuda"))

# Create a queue to hold audio frames from the callback.
q = queue.Queue()

# Add configuration
API_URL = "http://localhost:6644/api/ingest"

def audio_callback(indata, frames, time_info, status):
    """Callback function for the audio stream."""
    if status:
        print(status, flush=True)
    q.put(indata.copy())

def process_utterance(frames):
    """Process utterance and send to API if confidence is sufficient"""
    audio_segment = np.concatenate(frames, axis=0)
    temp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    wav.write(temp_wav.name, sample_rate, audio_segment)
    
    # Transcribe with WhisperX
    result = model.transcribe(temp_wav.name)
    
    # Align the transcription
    model_a, metadata = whisperx.load_align_model(language_code="en", device="cuda")
    result = whisperx.align(result["segments"], model_a, metadata, temp_wav.name, device="cuda")
    
    # Calculate confidence scores
    avg_scores = []
    for seg in result["segments"]:
        if seg['words']:
            seg_avg = sum(word.get('score', 0) for word in seg['words']) / len(seg['words'])
            avg_scores.append(seg_avg)
    
    overall_avg_score = sum(avg_scores) / len(avg_scores) if avg_scores else 0
    
    # Only process if confidence is sufficient
    if overall_avg_score > 0.3:
        # Compute speaker embedding
        waveform, sr = torchaudio.load(temp_wav.name)
        embedding_output = embedding_model({
            "waveform": waveform,
            "sample_rate": sr
        })
        embedding_data = embedding_output.data
        embedding = np.mean(embedding_data, axis=0)
        
        # Send to API
        for seg in result["segments"]:
            if seg['words']:
                response = requests.post(
                    f"{API_URL}/speech-segment",
                    json={
                        "collector_name": "default",  # Could be made configurable
                        "speaker_name": "Unknown",  # API will handle speaker matching
                        "speech_fingerprint": embedding.tolist(),
                        "transcript": {
                            "text": " ".join(word['word'] for word in seg['words']),
                            "words": seg['words']
                        },
                        "transcription_confidence": overall_avg_score,
                        "start_time": seg.get('start', 0),
                        "end_time": seg.get('end', 0)
                    }
                )
                
                if response.status_code == 200:
                    print(f"\nSegment processed: {response.json()}")
                else:
                    print(f"\nError processing segment: {response.text}")
    
    # Print transcription for monitoring
    for seg in result["segments"]:
        print()
        avg = seg['words'] and sum(word.get('score', 0) for word in seg['words']) / len(seg['words']) or 0
        print(color(f"Confidence {int(avg * 100)}%", avg), end=" ")
        for word in seg['words']:
            print(color(word['word'], word.get('score', 0)), end=" ")
        print()

# Main loop: capture frames from the audio stream, run webrtcvad, and detect speech.
accumulated_frames = []
silence_counter = 0

try:
    with sd.InputStream(samplerate=sample_rate, channels=1,
                        callback=audio_callback,
                        blocksize=frame_size, dtype='int16'):
        while True:
            frame = q.get()  # Get frame from queue.
            
            # webrtcvad requires raw bytes in 16-bit PCM.
            is_voice = vad.is_speech(frame.tobytes(), sample_rate)
            
            if is_voice:
                accumulated_frames.append(frame)
                silence_counter = 0
                print(".", end="", flush=True)
            else:
                if accumulated_frames:
                    silence_counter += 1
                    if silence_counter >= max_silence_frames:
                        process_utterance(accumulated_frames)
                        accumulated_frames = []
                        silence_counter = 0
                else:
                    time.sleep(0.01)
except KeyboardInterrupt:
    print("\nStopping...")
except Exception as e:
    print(f"Error: {e}")
