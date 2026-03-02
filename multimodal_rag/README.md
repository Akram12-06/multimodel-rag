# multimodal_rag

Production-oriented, model-agnostic helpers for:
- embedding text, image, and audio
- retrieving from vector collections using modality-specific embeddings

This package is independent from the app code under `src/`.

## Installation

From repo root:

```bash
pip install -e .
```

## Public API

```python
from multimodal_rag import (
    embed_text,
    embed_image,
    embed_audio,
    retrieve_text,
    retrieve_image,
    retrieve_audio,
    RetrievalItem,
)
```

### Optional default model wrappers

```python
from multimodal_rag import TextModel, ImageModel, AudioModel
```

These wrappers are included for convenience. You can pass any custom model object if it implements the required method(s) listed below.

## Data and model contracts

### `embed_text(texts, model)`
- `texts`: `Sequence[str]`
- `model`:
  - either has `embed_text(texts) -> np.ndarray`
  - or has `encode(...)` compatible with Sentence-Transformers

### `embed_image(images, model)`
- `images`: `Sequence[PIL.Image.Image]`
- `model`:
  - either has `embed_images(images) -> np.ndarray`
  - or has `encode(...)` compatible with Sentence-Transformers

### `embed_audio(audio_arrays, model, sampling_rate)`
- `audio_arrays`: `Sequence[np.ndarray]` (mono waveforms)
- `sampling_rate`: `int`
- `model` must implement:
  - `embed_audio_arrays(audio_arrays, sampling_rate) -> np.ndarray`

### `retrieve_text(query, collection, model, top_k=3)`
- embeds query text, runs `collection.query(...)`, returns normalized `RetrievalItem` list
- expects `collection.query` response fields like Chroma (`ids`, `documents`, `metadatas`, `distances`)

### `retrieve_image(query, collection, model, top_k=3)`
- `query`: `str` (text-to-image) or `PIL.Image.Image` (image-to-image)
- returns normalized `RetrievalItem` list

### `retrieve_audio(query, collection, model, top_k=3, sampling_rate=None)`
- `query`: `str` (text-to-audio) or `np.ndarray` waveform
- if waveform query is used, `sampling_rate` is required

## Return type

All retrieval functions return:

```python
RetrievalItem(
    modality: str,
    id: str,
    score: float,        # computed as 1 - distance
    document: str,
    url: str | None,     # populated for text if metadata has `url`
    file_path: str | None,  # populated for image/audio if metadata has `file_path`
    metadata: dict,
)
```

## Internal behavior

- Embedding output is normalized to `np.float32`.
- Retrieval normalizes result schema into one dataclass across modalities.
- Score mapping assumes distance semantics (`score = 1 - distance`).
- Metadata projection:
  - `url` from metadata for text entries.
  - `file_path` from metadata for image/audio entries.

## Example usage

```python
import chromadb
import numpy as np
from PIL import Image

from multimodal_rag import (
    AudioModel,
    ImageModel,
    TextModel,
    embed_text,
    retrieve_audio,
    retrieve_image,
    retrieve_text,
)

text_model = TextModel()
image_model = ImageModel()
audio_model = AudioModel()

client = chromadb.PersistentClient(path="./chroma_db")
text_collection = client.get_collection("wiki_text")
image_collection = client.get_collection("stock_images_v2")
audio_collection = client.get_collection("esc50_audio")

vectors = embed_text(["traffic in urban environments"], text_model)

text_hits = retrieve_text("traffic noise", text_collection, text_model, top_k=3)
image_hits = retrieve_image("busy road", image_collection, image_model, top_k=3)
audio_hits = retrieve_audio("car horns and engine sounds", audio_collection, audio_model, top_k=3)

# audio-to-audio retrieval
wave = np.random.randn(48000).astype(np.float32)
audio_by_wave = retrieve_audio(wave, audio_collection, audio_model, top_k=3, sampling_rate=48000)

# image-to-image retrieval
img = Image.new("RGB", (224, 224), color="white")
image_by_image = retrieve_image(img, image_collection, image_model, top_k=3)
```

## Integration notes

- This package does not depend on your ingestion pipeline.
- Any vector DB/collection object is supported if it exposes a Chroma-like `query(...)` response shape.
- For offline environments, preload model weights once.
