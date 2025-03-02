
from scribe.utils import models
from scribe.utils.models import TimestampMixin

class Speaker(TimestampMixin):
    name = models.CharField(max_length=255)
    speech_fingerprint_vector = models.VectorField(dimensions=1536)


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
    conversation = models.ForeignKey(Conversation, on_delete=models.CASCADE, related_name="segments")
    collected_by = models.ForeignKey(Collector, on_delete=models.CASCADE, related_name="segments")
    speaker = models.ForeignKey(Speaker, on_delete=models.CASCADE, related_name="segments")
    transcription_confidence = models.FloatField()
    start_time = models.FloatField()
    end_time = models.FloatField()
    transcript = models.JSONField()
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)