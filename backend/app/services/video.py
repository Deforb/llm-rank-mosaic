"""Video transcript provider contract for reporting."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(slots=True)
class VideoTranscript:
    """A transcript and the provider step that produced it."""

    url: str
    title: str
    step: str
    language: str
    text: str
    error: str | None = None


class VideoTranscriptService(Protocol):
    """Transcript provider injected into report generation."""

    async def fetch(self, url: str) -> VideoTranscript:
        """Retrieve a transcript for one video.

        Args:
            url: Video URL supplied by the caller.

        Returns:
            Transcript with optional provider error details.
        """
        ...
