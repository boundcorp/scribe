from typing import Optional, List, Dict
from datetime import datetime, timedelta
from django.db import transaction
from django.shortcuts import get_object_or_404
from django.utils import timezone
from ninja import NinjaAPI, Schema, File
from ninja.security import django_auth
from ninja.files import UploadedFile
import numpy as np
import base64

from .models import Speaker, Collector, ConversationSegment
from django.db.models import Q

api = NinjaAPI(csrf=False)

class SpeechSegmentIn(Schema):
    collector_name: str
    speaker_name: str 
    speech_fingerprint: List[float]
    transcript: dict
    transcription_confidence: float
    start_time: float  # Still accepting float (seconds since epoch)
    end_time: float    # Still accepting float (seconds since epoch)
    volume_level: Optional[float] = None
    raw_audio: Optional[str] = None  # Base64 encoded audio data
    audio_format: Optional[str] = None  # Format like 'wav', 'mp3', etc.
    audio_sample_rate: Optional[int] = None  # Sample rate in Hz
    reference_time: Optional[float] = None  # Optional reference time for relative timestamps

class SpeakerIn(Schema):
    name: str
    speech_fingerprint: List[float]
    confidence: float

@api.post("/save-speaker")
def save_speaker(request, data: SpeakerIn):
    """Save a new speaker profile with a high-quality fingerprint"""
    if data.confidence < 0.7:
        return {"error": "Speaker confidence too low", "status": 400}
        
    speaker = Speaker.objects.create(
        name=data.name,
        speech_fingerprint_vector=data.speech_fingerprint
    )
    return {"speaker_id": speaker.id}

def find_matching_speaker(fingerprint):
    """Find a speaker matching the given fingerprint"""
    new_fingerprint = np.array(fingerprint)
    matching_speaker = None
    similarity = 0
    
    for speaker in Speaker.objects.all():
        stored_fingerprint = np.array(speaker.speech_fingerprint_vector)
        current_similarity = np.dot(new_fingerprint, stored_fingerprint) / (
            np.linalg.norm(new_fingerprint) * np.linalg.norm(stored_fingerprint)
        )
        if current_similarity > 0.3:  # Threshold for considering it the same speaker
            matching_speaker = speaker
            similarity = current_similarity
            break
            
    return matching_speaker, similarity

def update_speaker_fingerprint(speaker, new_fingerprint, segment_duration, confidence):
    """Update speaker's fingerprint if this is a high-quality segment"""
    if segment_duration > 15 and confidence > 0.7:
        # Weighted average: 90% existing, 10% new fingerprint
        updated_fingerprint = 0.9 * np.array(speaker.speech_fingerprint_vector) + \
                            0.1 * np.array(new_fingerprint)
        # Normalize the vector
        updated_fingerprint = updated_fingerprint / np.linalg.norm(updated_fingerprint)
        speaker.speech_fingerprint_vector = updated_fingerprint.tolist()
        speaker.save()

@api.post("/speech-segment")
def create_speech_segment(request, data: SpeechSegmentIn):
    """
    Create a new speech segment.
    Identifies the speaker based on fingerprint similarity.
    Can optionally include raw audio data as base64 encoded string.
    """
    # Get or create collector
    collector, _ = Collector.objects.get_or_create(
        name=data.collector_name
    )

    # Convert unix timestamps to datetime objects
    if data.reference_time:
        # If reference_time is provided, treat start_time and end_time as offsets from reference_time
        reference_datetime = datetime.fromtimestamp(data.reference_time, tz=timezone.get_current_timezone())
        start_datetime = reference_datetime + timedelta(seconds=data.start_time)
        end_datetime = reference_datetime + timedelta(seconds=data.end_time)
    else:
        # Otherwise treat them as absolute timestamps
        start_datetime = datetime.fromtimestamp(data.start_time, tz=timezone.get_current_timezone())
        end_datetime = datetime.fromtimestamp(data.end_time, tz=timezone.get_current_timezone())

    # Try to find matching speaker based on fingerprint similarity
    matching_speaker, similarity = find_matching_speaker(data.speech_fingerprint)

    # Process audio data if provided
    raw_audio_binary = None
    if data.raw_audio:
        try:
            raw_audio_binary = base64.b64decode(data.raw_audio)
        except Exception as e:
            return {"error": f"Failed to decode audio data: {str(e)}", "status": 400}

    with transaction.atomic():
        if matching_speaker:
            # Update speaker fingerprint if segment is high quality
            segment_duration = (end_datetime - start_datetime).total_seconds()
            update_speaker_fingerprint(
                matching_speaker, 
                data.speech_fingerprint, 
                segment_duration, 
                data.transcription_confidence
            )

        # Create new segment (always)
        segment = ConversationSegment.objects.create(
            speaker=matching_speaker,
            collected_by=collector,
            transcript=[data.transcript['text']],
            word_confidence=[data.transcript['words']],
            transcription_confidence=data.transcription_confidence,
            start_time=start_datetime,
            end_time=end_datetime,
            speech_fingerprint=data.speech_fingerprint,
            volume_level=data.volume_level,
            raw_audio=raw_audio_binary,
            audio_format=data.audio_format,
            audio_sample_rate=data.audio_sample_rate,
            # conversation field will be set later when we assemble conversations
        )
        
        return {
            "segment_id": segment.id, 
            "speaker_id": matching_speaker.id if matching_speaker else None, 
            "transcript": segment.transcript, 
            "speaker_similarity": similarity, 
            "speaker_name": matching_speaker.name if matching_speaker else None
        }

# Update the upload-audio-segment endpoint too
@api.post("/upload-audio-segment")
def upload_audio_segment(request, 
                        collector_name: str,
                        speaker_name: str,
                        transcript: str,
                        confidence: float,
                        start_time: float,
                        end_time: float,
                        audio_file: UploadedFile = File(...)):
    """Alternative endpoint that accepts audio as a file upload instead of base64 string"""
    # Read the audio file
    audio_data = audio_file.read()
    
    # Process audio to extract fingerprint
    # This is a placeholder - you would need actual audio processing code here
    # to extract the speech fingerprint from the raw audio
    speech_fingerprint = [0.0] * 512  # Dummy fingerprint
    
    # Convert timestamps to datetime
    start_datetime = datetime.fromtimestamp(start_time, tz=timezone.get_current_timezone())
    end_datetime = datetime.fromtimestamp(end_time, tz=timezone.get_current_timezone())
    
    # Create the segment
    collector, _ = Collector.objects.get_or_create(name=collector_name)
    
    # Create the segment
    segment = ConversationSegment.objects.create(
        speaker=None,  # Would need to find the matching speaker
        collected_by=collector,
        transcript=[transcript],
        word_confidence=[[]],  # No word confidence in this simplified version
        transcription_confidence=confidence,
        start_time=start_datetime,
        end_time=end_datetime,
        speech_fingerprint=speech_fingerprint,
        raw_audio=audio_data,
        audio_format=audio_file.name.split('.')[-1],  # Get format from file extension
        # Would need to determine sample rate from the audio file
    )
    
    return {"segment_id": segment.id} 