from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from PIL import Image

from .results import RetrievalItem


def _encode_with_sentence_transformer(model: Any, items: Sequence[Any]) -> np.ndarray:
    if not hasattr(model, "encode"):
        raise TypeError("Model must expose .encode(...) or modality-specific embedding methods.")
    embeddings = model.encode(
        list(items),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(embeddings, dtype=np.float32)


def _to_embedding_list(embedding: np.ndarray) -> list[float]:
    return np.asarray(embedding, dtype=np.float32).tolist()


def embed_text(texts: Sequence[str], model: Any) -> np.ndarray:
    if hasattr(model, "embed_text"):
        embeddings = model.embed_text(texts)
        return np.asarray(embeddings, dtype=np.float32)
    return _encode_with_sentence_transformer(model, texts)


def embed_image(images: Sequence[Image.Image], model: Any) -> np.ndarray:
    if hasattr(model, "embed_images"):
        embeddings = model.embed_images(images)
        return np.asarray(embeddings, dtype=np.float32)
    return _encode_with_sentence_transformer(model, images)


def embed_audio(audio_arrays: Sequence[np.ndarray], model: Any, sampling_rate: int) -> np.ndarray:
    if not hasattr(model, "embed_audio_arrays"):
        raise TypeError("Audio model must expose .embed_audio_arrays(audio_arrays, sampling_rate).")
    embeddings = model.embed_audio_arrays(audio_arrays, sampling_rate=sampling_rate)
    return np.asarray(embeddings, dtype=np.float32)


def _normalize_results(result: dict[str, list], modality: str) -> list[RetrievalItem]:
    items: list[RetrievalItem] = []
    ids = result.get("ids", [[]])[0]
    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    dists = result.get("distances", [[]])[0]

    for item_id, doc, meta, dist in zip(ids, docs, metas, dists):
        metadata = meta or {}
        url = None
        file_path = None
        if modality == "text":
            url_value = metadata.get("url")
            if url_value:
                url = str(url_value)
        if modality in {"image", "audio"}:
            path_value = metadata.get("file_path")
            if path_value:
                file_path = str(path_value)

        items.append(
            RetrievalItem(
                modality=modality,
                id=str(item_id),
                score=float(1.0 - dist),
                document=doc or "",
                url=url,
                file_path=file_path,
                metadata=metadata,
            )
        )
    return items


def retrieve_text(query: str, collection: Any, model: Any, top_k: int = 3) -> list[RetrievalItem]:
    query_embedding = embed_text([query], model)[0]
    result = collection.query(query_embeddings=[_to_embedding_list(query_embedding)], n_results=top_k)
    return _normalize_results(result, "text")


def retrieve_image(
    query: str | Image.Image,
    collection: Any,
    model: Any,
    top_k: int = 3,
) -> list[RetrievalItem]:
    if isinstance(query, str):
        query_embedding = embed_text([query], model)[0]
    else:
        query_embedding = embed_image([query], model)[0]
    result = collection.query(query_embeddings=[_to_embedding_list(query_embedding)], n_results=top_k)
    return _normalize_results(result, "image")


def retrieve_audio(
    query: str | np.ndarray,
    collection: Any,
    model: Any,
    top_k: int = 3,
    sampling_rate: int | None = None,
) -> list[RetrievalItem]:
    if isinstance(query, str):
        if not hasattr(model, "embed_text"):
            raise TypeError("Audio model must expose .embed_text(texts) for text-to-audio retrieval.")
        query_embedding = np.asarray(model.embed_text([query]), dtype=np.float32)[0]
    else:
        if sampling_rate is None:
            raise ValueError("sampling_rate is required when query is an audio array.")
        query_embedding = embed_audio([query], model, sampling_rate=sampling_rate)[0]

    result = collection.query(query_embeddings=[_to_embedding_list(query_embedding)], n_results=top_k)
    return _normalize_results(result, "audio")
