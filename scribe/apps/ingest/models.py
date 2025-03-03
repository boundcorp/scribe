from django.db import models
from scribe.utils.models import TimestampMixin
from pgvector.django import VectorField

class Speaker(TimestampMixin):
    name = models.CharField(max_length=255)
    speech_fingerprint_vector = VectorField(dimensions=512)


class Collector(TimestampMixin):
    name = models.CharField(max_length=255)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

class Conversation(TimestampMixin):
    speakers = models.ManyToManyField(Speaker, related_name="conversations")
    collected_by = models.ForeignKey(Collector, on_delete=models.CASCADE, related_name="conversations")
    unknown_speakers = models.JSONField(default=list)
    transcript = models.JSONField()
    summary = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

class ConversationSegment(TimestampMixin):
    collected_by = models.ForeignKey(Collector, on_delete=models.CASCADE, related_name="segments")
    conversation = models.ForeignKey(Conversation, on_delete=models.CASCADE, related_name="segments", null=True, blank=True)
    speaker = models.ForeignKey(Speaker, on_delete=models.CASCADE, related_name="segments", null=True, blank=True)
    speech_fingerprint = VectorField(dimensions=512, null=True, blank=True)
    transcription_confidence = models.FloatField()
    word_confidence = models.JSONField(default=list)
    start_time = models.FloatField()
    end_time = models.FloatField()
    transcript = models.JSONField()
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)