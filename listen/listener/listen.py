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
import gc  # For garbage collection
import os  # For file operations
import wave
import io
import base64
import json
import threading
import logging
from datetime import datetime

# Filter out unwanted warnings.
warnings.filterwarnings("ignore", message=r".*degrees of freedom is <= 0.*")
warnings.filterwarnings("ignore", message=r".*TensorFloat-32.*")
warnings.filterwarnings("ignore", message=r".*No active speech found in audio.*")

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("audio_listener")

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

whisperx_model = None
align_model = None
align_metadata = None
embedding_model = None

def load_models():
    global whisperx_model, align_model, align_metadata, embedding_model
    
    # Load WhisperX model (using GPU)
    print("Loading WhisperX model...")
    whisperx_model = whisperx.load_model("large-v2", device="cuda", language="en")
    
    # Pre-load alignment model
    print("Loading alignment model...")
    align_model, align_metadata = whisperx.load_align_model(language_code="en", device="cuda")
    
    # Load pyannote embedding model for speaker identification
    print("Loading embedding model...")
    embedding_model = Inference("pyannote/embedding", device=torch.device("cuda"))
    
    print("All models loaded. Listening for speech...\n")

# Initial model loading
load_models()

# Create a queue to hold audio frames from the callback.
q = queue.Queue()

# Add configuration
API_URL = "http://localhost:6644/api/ingest"

# Track processed temp files for cleanup
temp_files = []

def audio_callback(indata, frames, time_info, status):
    """Callback function for the audio stream."""
    if status:
        print(status, flush=True)
    q.put(indata.copy())

def process_utterance(frames, utterance_start_time):
    """Process utterance and send to API if confidence is sufficient"""
    global whisperx_model, align_model, align_metadata, embedding_model, temp_files
    
    # Reload models if they were offloaded
    if whisperx_model is None:
        load_models()
    
    audio_segment = np.concatenate(frames, axis=0)
    temp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    temp_files.append(temp_wav.name)  # Track for cleanup
    wav.write(temp_wav.name, sample_rate, audio_segment)
    
    # Calculate volume level (80th percentile) with increased sensitivity
    audio_float = audio_segment.astype(np.float32) / 32768.0  # Convert to float in range [-1, 1]
    volume_percentile = np.percentile(np.abs(audio_float), 80)
    
    # Apply scaling to increase sensitivity (adjustable factor)
    volume_scaling_factor = 100.0  # Increase this value for more sensitivity
    scaled_volume = volume_percentile * volume_scaling_factor
    
    # Read the WAV file for base64 encoding
    with open(temp_wav.name, 'rb') as audio_file:
        audio_data = audio_file.read()
        base64_audio = base64.b64encode(audio_data).decode('utf-8')
    
    try:
        # Transcribe with WhisperX
        result = whisperx_model.transcribe(temp_wav.name)
        
        # Align the transcription
        result = whisperx.align(result["segments"], align_model, align_metadata, temp_wav.name, device="cuda")
        
        # Calculate confidence scores
        avg_scores = []
        for seg in result["segments"]:
            if seg['words']:
                seg_avg = sum(word.get('score', 0) for word in seg['words']) / len(seg['words'])
                avg_scores.append(seg_avg)
        
        overall_avg_score = sum(avg_scores) / len(avg_scores) if avg_scores else 0
        
        # Only process if confidence is sufficient
        if overall_avg_score > 0.3 and scaled_volume > 0.2:
            # Compute speaker embedding
            waveform, sr = torchaudio.load(temp_wav.name)
            embedding_output = embedding_model({
                "waveform": waveform,
                "sample_rate": sr
            })
            embedding_data = embedding_output.data
            embedding = np.mean(embedding_data, axis=0)
            
            # Calculate absolute timestamps
            absolute_start = utterance_start_time + seg.get('start', 0)
            absolute_end = utterance_start_time + seg.get('end', 0)
            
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
                            "start_time": absolute_start,
                            "end_time": absolute_end,
                            "volume_level": float(scaled_volume),  # Send the scaled volume level
                            "raw_audio": base64_audio,  # Add the base64-encoded audio
                            "audio_format": "wav",
                            "audio_sample_rate": sample_rate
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
            print(color(f"C{int(avg * 100)}%", avg), end=" ")
            print(color(f"V{scaled_volume:.2f}", scaled_volume), end=" ")  # Print the scaled volume for monitoring
            for word in seg['words']:
                print(color(word['word'], word.get('score', 0)), end=" ")
            print()
    
    finally:
        # Clean up the temporary file
        try:
            os.unlink(temp_wav.name)
            temp_files.remove(temp_wav.name)
        except (OSError, ValueError):
            pass
        
        # Perform memory cleanup every 10 utterances
        if len(temp_files) % 10 == 0:
            # Clear CUDA cache
            torch.cuda.empty_cache()
            # Force garbage collection
            gc.collect()

# Memory management: function to offload models to save memory during idle periods
last_activity_time = time.time()
IDLE_TIMEOUT = 300  # 5 minutes of inactivity before offloading models

def check_and_offload_models():
    global whisperx_model, align_model, align_metadata, embedding_model, last_activity_time
    
    # If we've been idle for IDLE_TIMEOUT seconds, offload models
    if time.time() - last_activity_time > IDLE_TIMEOUT and whisperx_model is not None:
        print("Offloading models to save memory...")
        whisperx_model = None
        align_model = None
        align_metadata = None
        embedding_model = None
        # Clear CUDA cache
        torch.cuda.empty_cache()
        # Force garbage collection
        gc.collect()
        print("Models offloaded, memory freed.")

# Main loop: capture frames from the audio stream, run webrtcvad, and detect speech.
accumulated_frames = []
silence_counter = 0
utterance_start_time = None  # Track when the utterance started

try:
    with sd.InputStream(samplerate=sample_rate, channels=1,
                       callback=audio_callback,
                       blocksize=frame_size, dtype='int16'):
        while True:
            try:
                frame = q.get(timeout=1)  # Get frame from queue with timeout for periodic checks
                
                # webrtcvad requires raw bytes in 16-bit PCM.
                is_voice = vad.is_speech(frame.tobytes(), sample_rate)
                
                if is_voice:
                    # Update activity time
                    last_activity_time = time.time()
                    
                    # If this is the first frame of an utterance, record the current time
                    if not accumulated_frames:
                        utterance_start_time = time.time()
                    accumulated_frames.append(frame)
                    silence_counter = 0
                    print(".", end="", flush=True)
                else:
                    if accumulated_frames:
                        silence_counter += 1
                        if silence_counter >= max_silence_frames:
                            process_utterance(accumulated_frames, utterance_start_time)
                            accumulated_frames = []
                            silence_counter = 0
                            utterance_start_time = None
                    else:
                        # Check if we should offload models
                        check_and_offload_models()
            except queue.Empty:
                # Periodic check even when no audio
                check_and_offload_models()
                
except KeyboardInterrupt:
    print("\nStopping...")
except Exception as e:
    print(f"Error: {e}")
finally:
    # Clean up any remaining temp files
    for temp_file in temp_files:
        try:
            os.unlink(temp_file)
        except OSError:
            pass

class AudioListener:
    def __init__(
        self,
        api_url: str = "http://localhost:8000/api/speech-segment",
        collector_name: str = "default_collector",
        sample_rate: int = 16000,
        frame_duration_ms: int = 30,
        buffer_duration_sec: int = 3,
        aggressiveness: int = 3,
        silence_threshold_sec: float = 0.5,
        max_segment_duration_sec: float = 30.0,
    ):
        """
        Initialize the audio listener.
        
        Args:
            api_url: URL to send the speech segments
            collector_name: Name of the collector device
            sample_rate: Audio sample rate in Hz
            frame_duration_ms: Duration of each VAD frame in milliseconds
            buffer_duration_sec: Size of the audio buffer in seconds
            aggressiveness: VAD aggressiveness (0-3)
            silence_threshold_sec: Duration of silence to consider a segment complete
            max_segment_duration_sec: Maximum segment duration even without silence
        """
        self.api_url = api_url
        self.collector_name = collector_name
        self.sample_rate = sample_rate
        self.frame_duration_ms = frame_duration_ms
        self.buffer_duration_sec = buffer_duration_sec
        self.aggressiveness = aggressiveness
        self.silence_threshold_sec = silence_threshold_sec
        self.max_segment_duration_sec = max_segment_duration_sec
        
        # Calculate frame size from sample rate and frame duration
        self.frame_size = int(sample_rate * frame_duration_ms / 1000)
        self.vad = webrtcvad.Vad(aggressiveness)
        
        # Initialize state
        self.frames_queue = queue.Queue()
        self.audio_buffer = []
        self.is_speaking = False
        self.silence_frames = 0
        self.speaking_frames = 0
        self.segment_start_time = 0
        self.segment_data = []
        self.volume_levels = []
        self.reference_time = None
        
        # Initialize models for transcription and fingerprinting
        logger.info("Initializing models...")
        self.whisperx_model = whisperx.load_model("large-v2", device="cuda", language="en")
        self.align_model, self.align_metadata = whisperx.load_align_model(language_code="en", device="cuda")
        self.embedding_model = Inference("pyannote/embedding", device=torch.device("cuda"))
        logger.info("Models loaded")
        
    def _calculate_volume(self, audio_data: np.ndarray) -> float:
        """Calculate volume level of audio data"""
        if len(audio_data) == 0:
            return 0
        # Calculate RMS amplitude
        return float(np.sqrt(np.mean(np.square(audio_data))))

    def callback(self, indata, frames, time, status):
        """Callback for audio input stream"""
        if status:
            logger.warning(f"Audio input status: {status}")
        
        # Convert input data to the right format for VAD
        audio_mono = indata[:, 0] if indata.ndim > 1 else indata  # Use first channel if stereo
        audio_scaled = (audio_mono * 32767).astype(np.int16)  # Convert to int16
        
        # Put the frame into the queue
        self.frames_queue.put((time.inputBufferAdcTime, audio_scaled))

    def process_frames(self):
        """Process frames from the queue"""
        while True:
            if not self.frames_queue.empty():
                timestamp, audio_data = self.frames_queue.get()
                
                # If this is our first frame, set reference time
                if self.reference_time is None:
                    self.reference_time = timestamp
                
                # Check if the frame contains speech
                is_speech = False
                try:
                    is_speech = self.vad.is_speech(audio_data.tobytes(), self.sample_rate)
                except Exception as e:
                    logger.error(f"VAD error: {e}")
                
                # Calculate volume level
                volume = self._calculate_volume(audio_data)
                
                # State machine for speech detection
                if is_speech:
                    # Speech detected
                    if not self.is_speaking:
                        # Starting a new speech segment
                        logger.info("Speech started")
                        self.is_speaking = True
                        self.segment_start_time = timestamp
                        self.audio_buffer = []  # Clear the buffer
                    
                    # Reset silence counter
                    self.silence_frames = 0
                    self.speaking_frames += 1
                    
                    # Add frame to buffer
                    self.audio_buffer.append(audio_data)
                    self.volume_levels.append(volume)
                    
                    # Check if segment is too long
                    segment_duration = timestamp - self.segment_start_time
                    if segment_duration > self.max_segment_duration_sec:
                        logger.info(f"Max duration reached ({segment_duration:.2f}s)")
                        self._process_segment(timestamp)
                        
                else:
                    # No speech detected
                    if self.is_speaking:
                        # Add the frame to the buffer anyway to capture trailing silence
                        self.audio_buffer.append(audio_data)
                        self.volume_levels.append(volume)
                        
                        # Increment silence counter
                        self.silence_frames += 1
                        
                        # Check if silence is long enough to end the segment
                        silence_duration = self.silence_frames * self.frame_duration_ms / 1000
                        if silence_duration >= self.silence_threshold_sec:
                            logger.info(f"Silence threshold reached ({silence_duration:.2f}s)")
                            self._process_segment(timestamp)
                    else:
                        # Not speaking, but keep a rolling buffer of recent audio
                        self.audio_buffer.append(audio_data)
                        if len(self.audio_buffer) > (self.buffer_duration_sec * 1000 / self.frame_duration_ms):
                            self.audio_buffer.pop(0)  # Remove oldest frame
            else:
                # No frames to process, wait a bit
                time.sleep(0.01)

    def _process_segment(self, end_time):
        """Process a complete speech segment"""
        if not self.audio_buffer or not self.is_speaking:
            return
        
        # Reset state
        self.is_speaking = False
        self.silence_frames = 0
        self.speaking_frames = 0
        
        # Concatenate all audio frames
        segment_audio = np.concatenate(self.audio_buffer)
        
        # Calculate average volume level
        avg_volume = np.mean(self.volume_levels) if self.volume_levels else 0
        self.volume_levels = []
        
        # Calculate timestamps relative to our reference time
        start_time_relative = self.segment_start_time - self.reference_time
        end_time_relative = end_time - self.reference_time
        
        # Save audio to temporary file for processing
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_wav:
            try:
                wav.write(temp_wav.name, self.sample_rate, segment_audio)
                
                # Convert the audio data to a WAV file in memory for API
                wav_buffer = io.BytesIO()
                with wave.open(wav_buffer, 'wb') as wav_file:
                    wav_file.setnchannels(1)
                    wav_file.setsampwidth(2)  # 16-bit audio
                    wav_file.setframerate(self.sample_rate)
                    wav_file.writeframes(segment_audio.tobytes())
                
                # Get the WAV data as base64 for sending
                wav_buffer.seek(0)
                audio_b64 = base64.b64encode(wav_buffer.read()).decode('utf-8')
                
                # Transcribe with WhisperX
                try:
                    result = self.whisperx_model.transcribe(temp_wav.name)
                    result = whisperx.align(result["segments"], self.align_model, 
                                           self.align_metadata, temp_wav.name, device="cuda")
                    
                    # Calculate confidence scores
                    avg_scores = []
                    for seg in result["segments"]:
                        if seg['words']:
                            seg_avg = sum(word.get('score', 0) for word in seg['words']) / len(seg['words'])
                            avg_scores.append(seg_avg)
                    
                    overall_avg_score = sum(avg_scores) / len(avg_scores) if avg_scores else 0
                    
                    if overall_avg_score < 0.3:
                        logger.info(f"Low confidence score ({overall_avg_score:.2f}), skipping segment")
                        return
                    
                    # Compute speaker embedding
                    waveform, sr = torchaudio.load(temp_wav.name)
                    embedding_output = self.embedding_model({
                        "waveform": waveform,
                        "sample_rate": sr
                    })
                    embedding = np.mean(embedding_output.data, axis=0).tolist()
                    
                    # Process transcript for API
                    if result["segments"]:
                        text = " ".join([segment.get('text', '') for segment in result["segments"]])
                        words = [word for segment in result["segments"] for word in segment.get('words', [])]
                        
                        transcript = {
                            "text": text,
                            "words": words
                        }
                        
                        # Send to API
                        self._send_to_api(
                            fingerprint=embedding,
                            transcript=transcript,
                            start_time=start_time_relative,
                            end_time=end_time_relative,
                            volume_level=float(avg_volume),
                            raw_audio=audio_b64,
                            reference_time=self.reference_time,
                            confidence=overall_avg_score
                        )
                    else:
                        logger.info("No transcript segments found, skipping")
                except Exception as e:
                    logger.error(f"Transcription error: {e}")
            finally:
                # Clean up
                try:
                    os.unlink(temp_wav.name)
                except Exception:
                    pass

    def _send_to_api(self, fingerprint, transcript, start_time, end_time, 
                   volume_level, raw_audio, reference_time, confidence):
        """Send the processed segment to the API"""
        payload = {
            "collector_name": self.collector_name,
            "speaker_name": "unknown",  # Will be identified by the server
            "speech_fingerprint": fingerprint,
            "transcript": transcript,
            "transcription_confidence": confidence,
            "start_time": start_time,
            "end_time": end_time,
            "volume_level": volume_level,
            "raw_audio": raw_audio,
            "audio_format": "wav",
            "audio_sample_rate": self.sample_rate,
            "reference_time": reference_time
        }
        
        try:
            logger.info(f"Sending segment: {start_time:.2f}s - {end_time:.2f}s")
            response = requests.post(self.api_url, json=payload)
            if response.status_code == 200:
                result = response.json()
                logger.info(f"API response: Speaker={result.get('speaker_name', 'Unknown')}")
            else:
                logger.error(f"API error: {response.status_code} - {response.text}")
        except Exception as e:
            logger.error(f"Error sending to API: {e}")

    def start(self):
        """Start listening to audio"""
        logger.info("Starting audio listener")
        
        # Start the frame processing thread
        processing_thread = threading.Thread(target=self.process_frames)
        processing_thread.daemon = True
        processing_thread.start()
        
        # Start audio capture
        try:
            with sd.InputStream(
                callback=self.callback,
                channels=1,
                samplerate=self.sample_rate,
                blocksize=self.frame_size
            ):
                logger.info(f"Listening at {self.sample_rate}Hz...")
                while True:
                    time.sleep(0.1)
        except KeyboardInterrupt:
            logger.info("Stopping audio listener")
        except Exception as e:
            logger.error(f"Error in audio stream: {e}")

def main():
    """Main function to start the listener"""
    listener = AudioListener(
        api_url="http://localhost:8000/api/speech-segment",
        collector_name="default_listener"
    )
    listener.start()

if __name__ == "__main__":
    main()
