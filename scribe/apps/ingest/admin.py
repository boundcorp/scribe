from django.contrib import admin
from django.utils.html import format_html
from .models import Speaker, Collector, Conversation, ConversationSegment
from scribe.utils.admin import register
import numpy as np
from django.contrib import messages
from django import forms
from datetime import datetime

@register(Speaker)
class SpeakerAdmin(admin.ModelAdmin):
    list_display = ('name', 'created_at', 'updated_at', 'segment_count')
    search_fields = ('name',)
    list_filter = ('created_at',)
    readonly_fields = ('created_at', 'updated_at', 'fingerprint_visualization')
    
    def segment_count(self, obj):
        return obj.segments.count()
    segment_count.short_description = 'Segments'
    
    def fingerprint_visualization(self, obj):
        # Simple visualization of the fingerprint vector (first 20 elements)
        # This is just a placeholder - you might want a better visualization
        if not obj.speech_fingerprint_vector:
            return "No fingerprint data"
        
        vector_sample = obj.speech_fingerprint_vector[:20]
        bars = ""
        for value in vector_sample:
            normalized = (value + 1) / 2  # Assuming values between -1 and 1
            bars += f'<div style="display:inline-block;width:10px;height:20px;background-color:#0066cc;margin-right:1px;opacity:{normalized}"></div>'
        
        return format_html(f'<div>{bars}</div><div>First 20 elements shown (of 512)</div>')
    fingerprint_visualization.short_description = 'Fingerprint Visualization'

@register(Collector)
class CollectorAdmin(admin.ModelAdmin):
    list_display = ('name', 'created_at', 'updated_at', 'segment_count', 'conversation_count')
    search_fields = ('name',)
    list_filter = ('created_at',)
    readonly_fields = ('created_at', 'updated_at')
    
    def segment_count(self, obj):
        return obj.segments.count()
    segment_count.short_description = 'Segments'
    
    def conversation_count(self, obj):
        return obj.conversations.count()
    conversation_count.short_description = 'Conversations'

class ConversationSegmentInline(admin.TabularInline):
    model = ConversationSegment
    extra = 0
    fields = ('speaker', 'start_time', 'end_time', 'transcription_confidence', 'short_transcript', 'has_audio')
    readonly_fields = ('speaker', 'start_time', 'end_time', 'transcription_confidence', 'short_transcript', 'has_audio')
    can_delete = False
    
    def short_transcript(self, obj):
        if not obj.transcript:
            return "No transcript"
        text = obj.transcript[0] if isinstance(obj.transcript, list) else str(obj.transcript)
        return text[:50] + "..." if len(text) > 50 else text
    short_transcript.short_description = 'Transcript Preview'
    
    def has_audio(self, obj):
        return bool(obj.raw_audio)
    has_audio.boolean = True
    has_audio.short_description = 'Has Audio'

@register(Conversation)
class ConversationAdmin(admin.ModelAdmin):
    list_display = ('id', 'created_at', 'speaker_list', 'segment_count', 'word_count')
    search_fields = ('summary', 'id')
    list_filter = ('created_at', 'collected_by')
    readonly_fields = ('created_at', 'updated_at', 'word_count')
    filter_horizontal = ('speakers',)
    inlines = [ConversationSegmentInline]
    
    def speaker_list(self, obj):
        return ", ".join([speaker.name for speaker in obj.speakers.all()])
    speaker_list.short_description = 'Speakers'
    
    def segment_count(self, obj):
        return obj.segments.count()
    segment_count.short_description = 'Segments'
    
    def word_count(self, obj):
        # Estimate word count from transcript
        if not obj.transcript:
            return 0
        
        if isinstance(obj.transcript, list):
            text = " ".join(obj.transcript)
        elif isinstance(obj.transcript, dict) and 'text' in obj.transcript:
            text = obj.transcript['text']
        else:
            text = str(obj.transcript)
            
        return len(text.split())
    word_count.short_description = 'Word Count'

@register(ConversationSegment)
class ConversationSegmentAdmin(admin.ModelAdmin):
    list_display = ('id', 'speaker_name', 'collected_by', 'start_time_display', 'end_time_display', 
                    'duration', 'transcription_confidence', 'short_transcript', 'has_audio')
    list_filter = ('collected_by', 'created_at')
    search_fields = ('transcript', 'speaker__name', 'collected_by__name')
    readonly_fields = ('created_at', 'updated_at', 'duration', 'formatted_transcript', 
                       'audio_player', 'fingerprint_visualization')
    raw_id_fields = ('speaker', 'collected_by', 'conversation')
    actions = ['create_speaker_from_segments']
    
    def speaker_name(self, obj):
        return obj.speaker.name if obj.speaker else "Unknown"
    speaker_name.short_description = 'Speaker'
    
    def short_transcript(self, obj):
        if not obj.transcript:
            return "No transcript"
        
        if isinstance(obj.transcript, list) and obj.transcript:
            text = obj.transcript[0]
        else:
            text = str(obj.transcript)
            
        return text[:150] + "..." if len(text) > 150 else text
    short_transcript.short_description = 'Transcript Preview'
    
    def start_time_display(self, obj):
        if obj.start_time:
            return obj.start_time.strftime("%Y-%m-%d %H:%M:%S %Z")
        return "-"
    start_time_display.short_description = 'Start Time'
    
    def end_time_display(self, obj):
        if obj.end_time:
            return obj.end_time.strftime("%Y-%m-%d %H:%M:%S %Z")
        return "-"
    end_time_display.short_description = 'End Time'
    
    def duration(self, obj):
        if obj.start_time is None or obj.end_time is None:
            return None
        duration_sec = (obj.end_time - obj.start_time).total_seconds()
        minutes = int(duration_sec // 60)
        seconds = int(duration_sec % 60)
        return f"{minutes}:{seconds:02d}"
    duration.short_description = 'Duration'
    
    def formatted_transcript(self, obj):
        if not obj.transcript:
            return "No transcript available"
            
        if isinstance(obj.transcript, list):
            html = "<div>"
            for item in obj.transcript:
                html += f"<p>{item}</p>"
            html += "</div>"
            return format_html(html)
        else:
            return str(obj.transcript)
    formatted_transcript.short_description = 'Full Transcript'
    
    def has_audio(self, obj):
        return bool(obj.raw_audio)
    has_audio.boolean = True
    has_audio.short_description = 'Has Audio'
    
    def audio_player(self, obj):
        if not obj.raw_audio:
            return "No audio data available"
        
        # This is a placeholder - in a real implementation, you'd need to:
        # 1. Serve the audio file through a URL
        # 2. Create an audio player with the appropriate format
        # For now, we'll just indicate that audio exists and its format
        
        format_info = f"Audio format: {obj.audio_format or 'unknown'}"
        sample_rate_info = f"Sample rate: {obj.audio_sample_rate or 'unknown'} Hz" if obj.audio_sample_rate else ""
        size_info = f"Size: {len(obj.raw_audio) / 1024:.1f} KB"
        
        return format_html(f"""
            <p>{format_info}</p>
            <p>{sample_rate_info}</p>
            <p>{size_info}</p>
            <p>Audio player functionality requires serving the audio through a URL.</p>
        """)
    audio_player.short_description = 'Audio'
    
    def fingerprint_visualization(self, obj):
        # Simple visualization of the fingerprint vector (first 20 elements)
        if not obj.speech_fingerprint:
            return "No fingerprint data"
        
        vector_sample = obj.speech_fingerprint[:20]
        bars = ""
        for value in vector_sample:
            normalized = (value + 1) / 2  # Assuming values between -1 and 1
            bars += f'<div style="display:inline-block;width:10px;height:20px;background-color:#0066cc;margin-right:1px;opacity:{normalized}"></div>'
        
        return format_html(f'<div>{bars}</div><div>First 20 elements shown (of 512)</div>')
    fingerprint_visualization.short_description = 'Fingerprint Visualization'
    
    def create_speaker_from_segments(self, request, queryset):
        # Check if we have valid segments with fingerprints
        valid_segments = queryset.filter(speech_fingerprint__isnull=False)
        
        if not valid_segments:
            self.message_user(request, "No valid segments with fingerprints selected", level=messages.ERROR)
            return
            
        # Calculate weighted average fingerprint
        total_weight = 0
        weighted_fingerprint = np.zeros(len(valid_segments[0].speech_fingerprint))
        
        for segment in valid_segments:
            if segment.start_time and segment.end_time:
                # Calculate segment duration in seconds
                duration = (segment.end_time - segment.start_time).total_seconds()
                if duration <= 0:
                    continue
                    
                # Add weighted fingerprint to total
                fingerprint = np.array(segment.speech_fingerprint)
                weighted_fingerprint += fingerprint * duration
                total_weight += duration
        
        if total_weight > 0:
            # Calculate the weighted average and normalize
            averaged_fingerprint = weighted_fingerprint / total_weight
            normalized_fingerprint = averaged_fingerprint / np.linalg.norm(averaged_fingerprint)
            
            # Generate a name based on timestamp
            speaker_name = f"Speaker-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
            
            # Create the new speaker
            speaker = Speaker.objects.create(
                name=speaker_name,
                speech_fingerprint_vector=normalized_fingerprint.tolist()
            )
            
            self.message_user(
                request, 
                f"Created new speaker '{speaker_name}' from {len(valid_segments)} segments with a combined duration of {total_weight:.1f} seconds"
            )
        else:
            self.message_user(request, "Could not calculate valid fingerprint (zero total duration)", level=messages.ERROR)
    create_speaker_from_segments.short_description = "Create new speaker from selected segments" 