import chromadb
from chromadb.api.models.Collection import Collection
import os

from .config import SETTINGS

WIKI_COLLECTION = "wiki_text"
IMAGE_COLLECTION = os.getenv("IMAGE_COLLECTION_NAME", "stock_images_v2")
AUDIO_COLLECTION = os.getenv("AUDIO_COLLECTION_NAME", "esc50_audio")


def get_client(collection_name: str | None = None) -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=SETTINGS.chroma_persist_dir)


def get_or_create_collection(name: str, metadata: dict | None = None) -> Collection:
    client = get_client(name)
    if metadata is None:
        return client.get_or_create_collection(name=name)
    return client.get_or_create_collection(name=name, metadata=metadata)


def recreate_collection(name: str, metadata: dict | None = None) -> Collection:
    client = get_client(name)
    try:
        client.delete_collection(name=name)
    except Exception:
        pass
    if metadata is None:
        return client.get_or_create_collection(name=name)
    return client.get_or_create_collection(name=name, metadata=metadata)
