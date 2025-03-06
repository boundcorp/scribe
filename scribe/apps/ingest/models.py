from django.db import models
from django.utils import timezone
from scribe.utils.models import TimestampMixin
from pgvector.django import VectorField
from datetime import datetime, timedelta

class Speaker(TimestampMixin):
    name = models.CharField(max_length=255)
    speech_fingerprint_vector = VectorField(dimensions=512)


class Collector(TimestampMixin):
    name = models.CharField(max_length=255)

    def __str__(self):
        return self.name

class Conversation(TimestampMixin):
    speakers = models.ManyToManyField(Speaker, related_name="conversations")
    collected_by = models.ForeignKey(Collector, on_delete=models.CASCADE, related_name="conversations")
    unknown_speakers = models.JSONField(default=list)
    transcript = models.JSONField()
    summary = models.TextField()

class ConversationSegment(TimestampMixin):
    collected_by = models.ForeignKey(Collector, on_delete=models.CASCADE, related_name="segments")
    conversation = models.ForeignKey(Conversation, on_delete=models.CASCADE, related_name="segments", null=True, blank=True)
    speaker = models.ForeignKey(Speaker, on_delete=models.CASCADE, related_name="segments", null=True, blank=True)
    speech_fingerprint = VectorField(dimensions=512, null=True, blank=True)
    transcription_confidence = models.FloatField()
    word_confidence = models.JSONField(default=list)
    start_time = models.DateTimeField()
    end_time = models.DateTimeField()
    transcript = models.JSONField()
    volume_level = models.FloatField(null=True, blank=True)
    raw_audio = models.BinaryField(null=True, blank=True)
    audio_format = models.CharField(max_length=10, null=True, blank=True)
    audio_sample_rate = models.IntegerField(null=True, blank=True)

    @property
    def speaker_name(self):
        return self.speaker.name if self.speaker else None

    @property
    def duration(self):
        """Duration in seconds"""
        if not self.start_time or not self.end_time:
            return 0
        return (self.end_time - self.start_time).total_seconds()

    def __str__(self):
        return f"{self.start_time} [{self.speaker_name or 'Unknown'}] ({self.transcription_confidence}) {self.transcript}"