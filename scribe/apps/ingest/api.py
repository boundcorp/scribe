from typing import Optional, List, Dict
from datetime import datetime, timedelta
from django.db import transaction
from django.shortcuts import get_object_or_404
from ninja import NinjaAPI, Schema
from ninja.security import django_auth
import numpy as np

from .models import Speaker, Collector, ConversationSegment
from django.db.models import Q

api = NinjaAPI(csrf=False)

class SpeechSegmentIn(Schema):
    collector_name: str
    speaker_name: str 
    speech_fingerprint: List[float]
    transcript: dict
    transcription_confidence: float
    start_time: float
    end_time: float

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

@api.post("/speech-segment")
def create_speech_segment(request, data: SpeechSegmentIn):
    """
    Create a new speech segment, potentially appending to an existing segment if:
    1. It's from the same speaker (based on fingerprint similarity)
    2. The gap between segments is < 5 seconds
    """
    # Get or create collector
    collector, _ = Collector.objects.get_or_create(
        name=data.collector_name
    )

    # Convert fingerprint list to numpy array for similarity comparison
    new_fingerprint = np.array(data.speech_fingerprint)

    # Try to find matching speaker based on fingerprint similarity
    matching_speaker = None
    for speaker in Speaker.objects.all():
        stored_fingerprint = np.array(speaker.speech_fingerprint_vector)
        similarity = np.dot(new_fingerprint, stored_fingerprint) / (
            np.linalg.norm(new_fingerprint) * np.linalg.norm(stored_fingerprint)
        )
        if similarity > 0.8:  # Threshold for considering it the same speaker
            matching_speaker = speaker
            break

    with transaction.atomic():
        if matching_speaker:
            # Update speaker fingerprint if segment is high quality
            segment_duration = data.end_time - data.start_time
            if segment_duration > 15 and data.transcription_confidence > 0.7:
                # Weighted average: 90% existing, 10% new fingerprint
                updated_fingerprint = 0.9 * np.array(matching_speaker.speech_fingerprint_vector) + \
                                   0.1 * np.array(data.speech_fingerprint)
                # Normalize the vector
                updated_fingerprint = updated_fingerprint / np.linalg.norm(updated_fingerprint)
                matching_speaker.speech_fingerprint_vector = updated_fingerprint.tolist()
                matching_speaker.save()

        # Look for recent segment from same speaker/collector to potentially append to
        five_seconds_ago = datetime.now() - timedelta(seconds=5)
        recent_segment = ConversationSegment.objects.filter(
            Q(speaker=matching_speaker) & 
            Q(collected_by=collector) &
            Q(created_at__gte=five_seconds_ago)
        ).order_by('-created_at').first()

        if recent_segment and (data.start_time - recent_segment.end_time) < 5.0:
            # Append to existing segment
            combined_transcript = recent_segment.transcript.copy()
            combined_transcript.append(data.transcript['text'])
            combined_word_confidence = recent_segment.word_confidence.copy()
            combined_word_confidence.append(data.transcript['words'])

            # Update the segment
            recent_segment.transcript = combined_transcript
            recent_segment.end_time = data.end_time
            # Average the confidence scores weighted by segment duration
            old_duration = recent_segment.end_time - recent_segment.start_time
            new_duration = data.end_time - data.start_time
            total_duration = old_duration + new_duration
            recent_segment.transcription_confidence = (
                (recent_segment.transcription_confidence * old_duration + 
                 data.transcription_confidence * new_duration) / total_duration
            )
            recent_segment.save()
            segment = recent_segment
        else:
            # Create new segment
            segment = ConversationSegment.objects.create(
                speaker=matching_speaker,
                collected_by=collector,
                transcript=[data.transcript['text']],
                word_confidence=[data.transcript['words']],
                transcription_confidence=data.transcription_confidence,
                start_time=data.start_time,
                end_time=data.end_time,
                speech_fingerprint=data.speech_fingerprint,
                # conversation field will be set later when we assemble conversations
            )
        return {"segment_id": segment.id, "appended": False, "speaker_id": matching_speaker and matching_speaker.id or None, "transcript": segment.transcript} 