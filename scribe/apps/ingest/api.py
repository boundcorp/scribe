from typing import Optional, List
from datetime import datetime, timedelta
from django.db import transaction
from django.shortcuts import get_object_or_404
from ninja import NinjaAPI, Schema
from ninja.security import django_auth
import numpy as np

from .models import Speaker, Collector, ConversationSegment
from django.db.models import Q

api = NinjaAPI(auth=django_auth)

class SpeechSegmentIn(Schema):
    collector_name: str
    speaker_name: str 
    speech_fingerprint: List[float]
    transcript: dict
    transcription_confidence: float
    start_time: float
    end_time: float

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
        # Create new speaker if no match found
        if not matching_speaker:
            matching_speaker = Speaker.objects.create(
                name=data.speaker_name,
                speech_fingerprint_vector=data.speech_fingerprint
            )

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
            combined_transcript.update(data.transcript)
            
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
            return {"segment_id": recent_segment.id, "appended": True}
        else:
            # Create new segment
            new_segment = ConversationSegment.objects.create(
                speaker=matching_speaker,
                collected_by=collector,
                transcript=data.transcript,
                transcription_confidence=data.transcription_confidence,
                start_time=data.start_time,
                end_time=data.end_time,
                # conversation field will be set later when we assemble conversations
            )
            return {"segment_id": new_segment.id, "appended": False} 