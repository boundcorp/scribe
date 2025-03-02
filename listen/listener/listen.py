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
speaker_profiles = {}       # Maps speaker label to embedding tensor.
speaker_count = 0

# Create a queue to hold audio frames from the callback.
q = queue.Queue()

def audio_callback(indata, frames, time_info, status):
    """Callback function for the audio stream."""
    if status:
        print(status, flush=True)
    q.put(indata.copy())

def process_utterance(frames):
    """
    Combine frames, save as a temporary WAV file, transcribe and align using WhisperX,
    then extract a speaker embedding via pyannote and assign a consistent speaker label.
    """
    global speaker_count
    audio_segment = np.concatenate(frames, axis=0)
    temp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    wav.write(temp_wav.name, sample_rate, audio_segment)
    
    print(f"\nProcessing utterance from {temp_wav.name}...")
    
    # 1. Transcribe with WhisperX.
    result = model.transcribe(temp_wav.name)
    
    # 2. Align the transcription with the audio.
    model_a, metadata = whisperx.load_align_model(language_code="en", device="cuda")
    result = whisperx.align(result["segments"], model_a, metadata, temp_wav.name, device="cuda")
    
    # Calculate average score to determine if we should do speaker identification
    avg_scores = []
    for seg in result["segments"]:
        if seg['words']:
            seg_avg = sum(word.get('score', 0) for word in seg['words']) / len(seg['words'])
            avg_scores.append(seg_avg)
    
    overall_avg_score = sum(avg_scores) / len(avg_scores) if avg_scores else 0
    
    # Only do speaker identification if the overall average score is above threshold
    assigned_speaker = "Unknown"
    if overall_avg_score > 0.3:
        # 3. Load the audio with torchaudio and compute a speaker embedding.
        waveform, sr = torchaudio.load(temp_wav.name)  # waveform shape: [channels, samples]
        embedding_output = embedding_model({
            "waveform": waveform,
            "sample_rate": sr
        })
        # Extract embedding tensor from SlidingWindowFeature
        embedding_data = embedding_output.data  # This is a numpy array
        embedding = torch.tensor(np.mean(embedding_data, axis=0), device="cuda")  # Convert to tensor after using numpy mean
        
        # 4. Compare embedding to existing speaker profiles.
        if speaker_profiles:
            sims = []
            for speaker, profile in speaker_profiles.items():
                sim = F.cosine_similarity(embedding.unsqueeze(0), profile.unsqueeze(0), dim=1)
                sims.append((speaker, sim.item()))
            best_speaker, best_sim = max(sims, key=lambda x: x[1])
            if best_sim > 0.5:  # Lowered threshold from 0.8 to 0.65
                assigned_speaker = best_speaker
                # Update the speaker profile with a weighted average
                speaker_profiles[assigned_speaker] = 0.7 * speaker_profiles[assigned_speaker] + 0.3 * embedding
            else:
                assigned_speaker = f"Speaker {speaker_count}"
                speaker_profiles[assigned_speaker] = embedding
                speaker_count += 1
        else:
            assigned_speaker = f"Speaker {speaker_count}"
            speaker_profiles[assigned_speaker] = embedding
            speaker_count += 1
    
    # 5. Print the transcription with the assigned speaker label.
    for seg in result["segments"]:
        print()
        avg = seg['words'] and sum(word.get('score', 0) for word in seg['words']) / len(seg['words']) or 0
        print(color(f"{assigned_speaker} {int(avg * 100)}%", avg), end=" ")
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
