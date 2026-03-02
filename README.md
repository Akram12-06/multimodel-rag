# Multimodal RAG (Text + Image + Audio) with ChromaDB and Azure OpenAI GPT-4.1

This project builds a multimodal RAG pipeline in this directory using:
- Text: local `wikipedia_embeddings.json`
- Images: `KoalaAI/StockImages-CC0`
- Audio: `ashraq/esc50`
- Vector store: ChromaDB
- LLM: Azure OpenAI GPT-4.1

## 1) Setup

Option A (`uv`, recommended):

```bash
export UV_CACHE_DIR=./.uv-cache
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env
```

Option B (`venv` + `pip`):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Fill `.env` with your Azure OpenAI values.

## 2) Ingest data into Chroma

```bash
python3 -m src.ingest --max-image 1500 --max-audio 1500
```

Options:
- `--skip-wiki`
- `--skip-image`
- `--skip-audio`
- `--offline` (use only local HF cache)
- `--fail-fast` (stop on first ingestion error)

## 3) Ask questions

Single query:

```bash
python3 -m src.app "What sounds and visuals relate to traffic in cities?" --show-retrieved
```

Interactive mode:

```bash
python3 -m src.app
```

## 4) Reusable package API

Install in editable mode:

```bash
pip install -e .
```

Then import and use the function-level API:

```python
import chromadb
from multimodal_rag import (
    AudioModel,
    ImageModel,
    TextModel,
    embed_audio,
    embed_image,
    embed_text,
    retrieve_audio,
    retrieve_image,
    retrieve_text,
)

text_model = TextModel()
image_model = ImageModel()
audio_model = AudioModel()

client = chromadb.PersistentClient(path="./chroma_db")
wiki = client.get_collection("wiki_text")
images = client.get_collection("stock_images_v2")
audio = client.get_collection("esc50_audio")

text_vectors = embed_text(["urban traffic"], text_model)
image_hits = retrieve_image("city traffic", images, image_model, top_k=3)
audio_hits = retrieve_audio("traffic sounds", audio, audio_model, top_k=3)
```

`retrieve_text` returns items with `url` for text sources.
`retrieve_image` and `retrieve_audio` return items with `file_path` for media sources.
Full package documentation is available at `multimodal_rag/README.md`.

## Notes

- The Wikipedia file already contains embeddings (384-dim), so ingestion stores them directly.
- Image retrieval is CLIP text-to-image embedding search.
- Audio retrieval is CLAP text-to-audio embedding search.
- Final response synthesis uses Azure OpenAI `gpt-4.1` deployment configured via `.env`.
- Hugging Face cache paths are automatically redirected to `./.hf_home` to avoid permissions issues on locked home directories.
