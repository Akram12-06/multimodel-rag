"""Public API for reusable multimodal embedding and retrieval."""

from .api import (
    embed_audio,
    embed_image,
    embed_text,
    retrieve_audio,
    retrieve_image,
    retrieve_text,
)
from .models import AudioModel, ImageModel, TextModel
from .results import RetrievalItem

__all__ = [
    "RetrievalItem",
    "TextModel",
    "ImageModel",
    "AudioModel",
    "embed_text",
    "embed_image",
    "embed_audio",
    "retrieve_text",
    "retrieve_image",
    "retrieve_audio",
]
