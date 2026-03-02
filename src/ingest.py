from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
from typing import Any


def _pick_first(row: dict[str, Any], keys: list[str], default: str = "") -> str:
    for key in keys:
        value = row.get(key)
        if value is not None and value != "":
            return str(value)
    return default


def batch_iter(items, batch_size: int):
    batch = []
    for item in items:
        batch.append(item)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _load_hf_dataset(dataset_name: str, split: str):
    from datasets import DownloadConfig, load_dataset

    from .config import SETTINGS

    kwargs = {
        "split": split,
        "cache_dir": SETTINGS.hf_datasets_cache,
    }
    try:
        return load_dataset(dataset_name, **kwargs)
    except Exception as first_error:
        print(f"[dataset] Online load failed for '{dataset_name}': {first_error}")
        print("[dataset] Retrying with local cache only...")
        offline_kwargs = dict(kwargs)
        offline_kwargs["download_config"] = DownloadConfig(local_files_only=True)
        try:
            return load_dataset(dataset_name, **offline_kwargs)
        except Exception as second_error:
            raise RuntimeError(
                f"Failed to load dataset '{dataset_name}' for split '{split}'. "
                "Ensure internet access on first run or pre-cache the dataset locally."
            ) from second_error


def ingest_wikipedia() -> None:
    from .chroma_store import WIKI_COLLECTION, get_or_create_collection
    from .config import SETTINGS
    from tqdm import tqdm

    collection = get_or_create_collection(
        WIKI_COLLECTION,
        metadata={"hnsw:space": "cosine", "modality": "text", "source": "wikipedia"},
    )

    if collection.count() > 0:
        print(f"[wiki] Collection already populated ({collection.count()} rows). Skipping.")
        return

    with open(SETTINGS.wiki_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    docs = data["documents"]
    embeddings = data["embeddings"]
    metadatas = data["metadatas"]
    ids = data["ids"]

    batch_size = 500
    total = len(ids)
    for i in tqdm(range(0, total, batch_size), desc="Ingesting Wikipedia"):
        j = min(i + batch_size, total)
        collection.add(
            ids=ids[i:j],
            documents=docs[i:j],
            embeddings=embeddings[i:j],
            metadatas=metadatas[i:j],
        )

    print(f"[wiki] Ingested {total} rows into '{WIKI_COLLECTION}'.")


def ingest_images(max_samples: int = 2000, batch_size: int = 64) -> None:
    from .chroma_store import IMAGE_COLLECTION, get_or_create_collection, recreate_collection
    from .config import SETTINGS
    from PIL import Image
    from tqdm import tqdm

    from .embedders import ClipEmbedder

    collection = get_or_create_collection(
        IMAGE_COLLECTION,
        metadata={"hnsw:space": "cosine", "modality": "image", "source": SETTINGS.image_dataset_name},
    )
    assets_dir = Path(SETTINGS.media_assets_dir).resolve() / "images"
    assets_dir.mkdir(parents=True, exist_ok=True)

    try:
        existing = collection.count()
    except Exception as exc:
        print(f"[image] Collection is unhealthy ({exc}). Recreating '{IMAGE_COLLECTION}'.")
        collection = recreate_collection(
            IMAGE_COLLECTION,
            metadata={"hnsw:space": "cosine", "modality": "image", "source": SETTINGS.image_dataset_name},
        )
        existing = 0
    if existing >= max_samples:
        sample = collection.get(limit=1, include=["metadatas"])
        sample_meta = (sample.get("metadatas") or [[{}]])[0]
        has_file_path = bool(sample_meta and isinstance(sample_meta[0], dict) and sample_meta[0].get("file_path"))
        if has_file_path:
            print(f"[image] Collection already has {existing} rows (>= {max_samples}). Skipping.")
            return
        print(f"[image] Existing rows missing file paths. Recreating '{IMAGE_COLLECTION}' for file-backed retrieval.")
        collection = recreate_collection(
            IMAGE_COLLECTION,
            metadata={"hnsw:space": "cosine", "modality": "image", "source": SETTINGS.image_dataset_name},
        )

    ds = _load_hf_dataset(SETTINGS.image_dataset_name, split="train")
    clip = ClipEmbedder()

    keys = list(ds.features.keys())
    image_key = next((k for k in keys if "image" in k.lower()), None)
    if image_key is None:
        raise ValueError(f"No image column found in dataset. Available columns: {keys}")

    text_priority = ["caption", "text", "title", "description", "prompt", "tags"]
    image_rows = []

    # Use raw Arrow rows to avoid datasets Image decoder exceptions on corrupt bytes.
    raw_rows = ds.data.to_pylist()
    for idx, row in enumerate(raw_rows):
        if len(image_rows) >= max_samples:
            break
        image_value = row.get(image_key)
        if image_value is None:
            continue

        try:
            if isinstance(image_value, Image.Image):
                image = image_value.convert("RGB")
                image.load()
            elif isinstance(image_value, dict):
                if image_value.get("bytes") is not None:
                    image = Image.open(io.BytesIO(image_value["bytes"])).convert("RGB")
                    image.load()
                elif image_value.get("path"):
                    image = Image.open(image_value["path"]).convert("RGB")
                    image.load()
                else:
                    continue
            else:
                image = image_value.convert("RGB")
                image.load()
        except Exception as exc:
            print(f"[image] Skipping sample {idx}: {exc}")
            continue

        caption = _pick_first(row, text_priority, default=f"Stock image sample {idx}")

        image_path = assets_dir / f"img_{idx}.jpg"
        image.save(image_path, format="JPEG", quality=95)

        meta = {
            "source": SETTINGS.image_dataset_name,
            "dataset_index": int(idx),
            "column": image_key,
            "caption": caption,
            "file_path": str(image_path),
        }
        image_rows.append((f"img_{idx}", image, caption, meta))

    total_batches = (len(image_rows) + batch_size - 1) // batch_size
    skipped_embed = 0
    for batch in tqdm(batch_iter(image_rows, batch_size), total=total_batches, desc="Ingesting images"):
        ids = [x[0] for x in batch]
        images = [x[1] for x in batch]
        docs = [x[2] for x in batch]
        metas = [x[3] for x in batch]
        try:
            emb = clip.embed_images(images)
            collection.upsert(
                ids=ids,
                embeddings=emb.tolist(),
                documents=docs,
                metadatas=metas,
            )
            continue
        except Exception as exc:
            print(f"[image] Batch embed failed, retrying per-sample: {exc}")

        # Fallback path: isolate bad images without aborting the whole run.
        for item_id, image, doc, meta in batch:
            try:
                emb = clip.embed_images([image])[0].tolist()
                collection.upsert(
                    ids=[item_id],
                    embeddings=[emb],
                    documents=[doc],
                    metadatas=[meta],
                )
            except Exception as exc:
                skipped_embed += 1
                print(f"[image] Skipping sample {item_id} during embedding: {exc}")

    print(
        f"[image] Processed {len(image_rows)} candidate rows into '{IMAGE_COLLECTION}'. "
        f"Skipped during embedding: {skipped_embed}."
    )


def ingest_audio(max_samples: int = 2000, batch_size: int = 32) -> None:
    from .chroma_store import AUDIO_COLLECTION, get_or_create_collection, recreate_collection
    from .config import SETTINGS
    import numpy as np
    import soundfile as sf
    from tqdm import tqdm

    from .embedders import ClapEmbedder

    collection = get_or_create_collection(
        AUDIO_COLLECTION,
        metadata={"hnsw:space": "cosine", "modality": "audio", "source": SETTINGS.audio_dataset_name},
    )
    assets_dir = Path(SETTINGS.media_assets_dir).resolve() / "audio"
    assets_dir.mkdir(parents=True, exist_ok=True)

    existing = collection.count()
    if existing >= max_samples:
        sample = collection.get(limit=1, include=["metadatas"])
        sample_meta = (sample.get("metadatas") or [[{}]])[0]
        has_file_path = bool(sample_meta and isinstance(sample_meta[0], dict) and sample_meta[0].get("file_path"))
        if has_file_path:
            print(f"[audio] Collection already has {existing} rows (>= {max_samples}). Skipping.")
            return
        print(f"[audio] Existing rows missing file paths. Recreating '{AUDIO_COLLECTION}' for file-backed retrieval.")
        collection = recreate_collection(
            AUDIO_COLLECTION,
            metadata={"hnsw:space": "cosine", "modality": "audio", "source": SETTINGS.audio_dataset_name},
        )

    ds = _load_hf_dataset(SETTINGS.audio_dataset_name, split="train")
    # Use raw Arrow rows to avoid datasets Audio decoder (torchcodec/ffmpeg runtime).
    raw_rows = ds.data.to_pylist()
    clap = ClapEmbedder()

    rows = []
    for idx, row in enumerate(raw_rows):
        if len(rows) >= max_samples:
            break

        audio = row.get("audio")
        if not isinstance(audio, dict):
            continue
        audio_array = None
        sr = None
        try:
            if audio.get("bytes") is not None:
                with sf.SoundFile(io.BytesIO(audio["bytes"])) as f:
                    sr = int(f.samplerate)
                    waveform = f.read(dtype="float32", always_2d=True)
            elif audio.get("path"):
                with sf.SoundFile(audio["path"]) as f:
                    sr = int(f.samplerate)
                    waveform = f.read(dtype="float32", always_2d=True)
            else:
                continue

            # soundfile returns shape (frames, channels); convert to mono float32.
            if waveform.ndim == 2 and waveform.shape[1] > 1:
                waveform = waveform.mean(axis=1)
            elif waveform.ndim == 2:
                waveform = waveform[:, 0]
            audio_array = np.asarray(waveform, dtype=np.float32)
        except Exception as exc:
            print(f"[audio] Skipping sample {idx}: {exc}")
            continue

        if audio_array is None or sr is None:
            continue

        category = _pick_first(row, ["category", "label", "target"], default="unknown")
        filename = _pick_first(row, ["filename", "src_file"], default=f"sample_{idx}")
        desc = f"Environmental sound: {category}. File: {filename}"
        meta = {
            "source": SETTINGS.audio_dataset_name,
            "dataset_index": int(idx),
            "category": category,
            "filename": filename,
            "sampling_rate": int(sr),
        }
        audio_path = assets_dir / f"aud_{idx}.wav"
        sf.write(str(audio_path), audio_array, int(sr))
        meta["file_path"] = str(audio_path)
        rows.append((f"aud_{idx}", audio_array, int(sr), desc, meta))

    total_batches = (len(rows) + batch_size - 1) // batch_size
    for batch in tqdm(batch_iter(rows, batch_size), total=total_batches, desc="Ingesting audio"):
        ids = [x[0] for x in batch]
        arrays = [x[1] for x in batch]
        rates = [x[2] for x in batch]
        docs = [x[3] for x in batch]
        metas = [x[4] for x in batch]

        # ESC-50 should be uniform sampling rate; handle mixed input safely.
        common_rate = max(set(rates), key=rates.count)
        aligned_arrays = []
        aligned_rows = []
        for r, a, rate in zip(batch, arrays, rates):
            if rate != common_rate:
                continue
            aligned_rows.append(r)
            aligned_arrays.append(a)

        if not aligned_arrays:
            continue

        emb = clap.embed_audio_arrays(aligned_arrays, sampling_rate=common_rate)
        collection.upsert(
            ids=[x[0] for x in aligned_rows],
            embeddings=emb.tolist(),
            documents=[x[3] for x in aligned_rows],
            metadatas=[x[4] for x in aligned_rows],
        )

    print(f"[audio] Ingested {len(rows)} rows into '{AUDIO_COLLECTION}'.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest multimodal datasets into ChromaDB.")
    parser.add_argument("--max-image", type=int, default=1500, help="Max image samples to ingest.")
    parser.add_argument("--max-audio", type=int, default=1500, help="Max audio samples to ingest.")
    parser.add_argument("--skip-wiki", action="store_true")
    parser.add_argument("--skip-image", action="store_true")
    parser.add_argument("--skip-audio", action="store_true")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use local Hugging Face cache only (no network).",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately on first modality ingestion error.",
    )
    args = parser.parse_args()

    from dotenv import load_dotenv
    from .config import configure_local_caches

    load_dotenv()
    configure_local_caches()
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"

    def _run(label: str, fn):
        try:
            fn()
        except Exception as exc:
            print(f"[{label}] ERROR: {exc}")
            if args.fail_fast:
                raise

    if not args.skip_wiki:
        _run("wiki", ingest_wikipedia)
    if not args.skip_image:
        _run("image", lambda: ingest_images(max_samples=args.max_image))
    if not args.skip_audio:
        _run("audio", lambda: ingest_audio(max_samples=args.max_audio))


if __name__ == "__main__":
    main()
