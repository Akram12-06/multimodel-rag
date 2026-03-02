from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any

import chromadb
import numpy as np
import soundfile as sf
from PIL import Image

from multimodal_rag import (
    AudioModel,
    ImageModel,
    RetrievalItem,
    TextModel,
    embed_audio,
    embed_image,
    embed_text,
    retrieve_audio,
    retrieve_image,
    retrieve_text,
)

from .config import SETTINGS


def _batch_iter(items: list[Any], batch_size: int):
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


class PackageOnlyExperiment:
    def __init__(self, enable_audio: bool = True) -> None:
        self.text_model = TextModel()
        self.image_model = ImageModel()
        self.audio_model = None
        if enable_audio:
            try:
                self.audio_model = AudioModel()
            except Exception as exc:
                print(f"[src1] Audio model unavailable, continuing without audio: {exc}")

        exp_dir = Path(SETTINGS.chroma_experiment_dir).resolve()
        exp_dir.mkdir(parents=True, exist_ok=True)
        try:
            self.client = chromadb.PersistentClient(path=str(exp_dir))
        except Exception:
            # Some Chroma/Rust runtime builds fail to initialize a fresh DB path.
            # Fallback: seed from existing working DB, then reopen as experiment DB.
            src_dir = Path("./chroma_db").resolve()
            if src_dir.exists():
                if exp_dir.exists():
                    shutil.rmtree(exp_dir)
                shutil.copytree(src_dir, exp_dir)
            self.client = chromadb.PersistentClient(path=str(exp_dir))
        self.wiki = self.client.get_or_create_collection(name=SETTINGS.wiki_collection)
        self.images = self.client.get_or_create_collection(name=SETTINGS.image_collection)
        self.audio = self.client.get_or_create_collection(name=SETTINGS.audio_collection)

    def _recreate_collection(self, name: str):
        try:
            self.client.delete_collection(name=name)
        except Exception:
            pass
        return self.client.get_or_create_collection(name=name)

    def build_index(
        self,
        max_text: int | None = None,
        max_image: int = 300,
        max_audio: int = 300,
        batch_size: int = 32,
        rebuild: bool = False,
    ) -> dict[str, int]:
        if rebuild:
            self.wiki = self._recreate_collection(SETTINGS.wiki_collection)
            self.images = self._recreate_collection(SETTINGS.image_collection)
            self.audio = self._recreate_collection(SETTINGS.audio_collection)

        counts = {
            "text_before": self.wiki.count(),
            "image_before": self.images.count(),
            "audio_before": self.audio.count(),
        }

        if self.wiki.count() == 0:
            with open(SETTINGS.wiki_json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            docs_all = data["documents"]
            metas_all = data["metadatas"]
            if max_text is None:
                docs = docs_all
                metas = metas_all
            else:
                docs = docs_all[:max_text]
                metas = metas_all[:max_text]
            ids = [f"txt_{i}" for i in range(len(docs))]

            for batch in _batch_iter(list(range(len(docs))), batch_size):
                docs_b = [docs[i] for i in batch]
                metas_b = [metas[i] for i in batch]
                ids_b = [ids[i] for i in batch]
                emb = embed_text(docs_b, self.text_model)
                self.wiki.upsert(
                    ids=ids_b,
                    documents=docs_b,
                    embeddings=emb.tolist(),
                    metadatas=metas_b,
                )

        if self.images.count() == 0:
            image_dir = Path(SETTINGS.media_assets_dir).resolve() / "images"
            image_paths = sorted(
                [p for p in image_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
            )[:max_image]
            rows = []
            for path in image_paths:
                try:
                    img = Image.open(path).convert("RGB")
                    img.load()
                    rows.append((path, img))
                except Exception:
                    continue

            for idx_batch in _batch_iter(list(range(len(rows))), batch_size):
                paths_b = [rows[i][0] for i in idx_batch]
                images_b = [rows[i][1] for i in idx_batch]
                emb = embed_image(images_b, self.image_model)
                self.images.upsert(
                    ids=[f"img_{p.stem}" for p in paths_b],
                    documents=[f"Image file: {p.name}" for p in paths_b],
                    embeddings=emb.tolist(),
                    metadatas=[
                        {
                            "file_path": str(p),
                            "filename": p.name,
                            "source": "local_media_assets",
                        }
                        for p in paths_b
                    ],
                )

        if self.audio.count() == 0:
            if self.audio_model is None:
                pass
            else:
                audio_dir = Path(SETTINGS.media_assets_dir).resolve() / "audio"
                audio_paths = sorted(
                    [p for p in audio_dir.glob("*") if p.suffix.lower() in {".wav", ".flac", ".mp3", ".ogg"}]
                )[:max_audio]

                for p in audio_paths:
                    try:
                        waveform, sr = sf.read(str(p), dtype="float32", always_2d=True)
                    except Exception:
                        continue
                    if waveform.shape[1] > 1:
                        waveform = waveform.mean(axis=1)
                    else:
                        waveform = waveform[:, 0]

                    emb = embed_audio(
                        [np.asarray(waveform, dtype=np.float32)],
                        self.audio_model,
                        sampling_rate=int(sr),
                    )[0]
                    self.audio.upsert(
                        ids=[f"aud_{p.stem}"],
                        documents=[f"Audio file: {p.name}"],
                        embeddings=[emb.tolist()],
                        metadatas=[
                            {
                                "file_path": str(p),
                                "filename": p.name,
                                "sampling_rate": int(sr),
                                "source": "local_media_assets",
                            }
                        ],
                    )

        counts.update(
            {
                "text_after": self.wiki.count(),
                "image_after": self.images.count(),
                "audio_after": self.audio.count(),
            }
        )
        return counts

    def retrieve(self, query: str, top_k_each: int = 3) -> list[RetrievalItem]:
        merged = retrieve_text(query, self.wiki, self.text_model, top_k=top_k_each) + retrieve_image(
            query, self.images, self.image_model, top_k=top_k_each
        )
        if self.audio_model is not None:
            merged += retrieve_audio(query, self.audio, self.audio_model, top_k=top_k_each)
        merged.sort(key=lambda x: x.score, reverse=True)
        return merged
