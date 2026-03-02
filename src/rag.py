from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from openai import AzureOpenAI

from .chroma_store import AUDIO_COLLECTION, IMAGE_COLLECTION, WIKI_COLLECTION, get_or_create_collection
from .config import SETTINGS, configure_local_caches
from .embedders import ClapEmbedder, ClipEmbedder, TextEmbedder


load_dotenv()
configure_local_caches()


@dataclass
class RetrievedItem:
    modality: str
    id: str
    score: float
    document: str
    url: str | None
    file_path: str | None
    metadata: dict[str, Any]


class MultiModalRAG:
    def __init__(self) -> None:
        self.text_embedder = TextEmbedder()
        self.clip_embedder = ClipEmbedder()
        self.clap_embedder = ClapEmbedder()

        self.wiki = get_or_create_collection(WIKI_COLLECTION)
        self.images = get_or_create_collection(IMAGE_COLLECTION)
        self.audio = get_or_create_collection(AUDIO_COLLECTION)

        self.client = AzureOpenAI(
            api_key=SETTINGS.azure_api_key,
            api_version=SETTINGS.azure_api_version,
            azure_endpoint=SETTINGS.azure_endpoint,
        )

    @staticmethod
    def _normalize_results(result: dict[str, list], modality: str) -> list[RetrievedItem]:
        out: list[RetrievedItem] = []
        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        dists = result.get("distances", [[]])[0]

        for item_id, doc, meta, dist in zip(ids, docs, metas, dists):
            item_meta = meta or {}
            url = None
            file_path = None
            if modality == "text":
                url_value = item_meta.get("url")
                if url_value:
                    url = str(url_value)
            if modality in {"image", "audio"}:
                path_value = item_meta.get("file_path")
                if path_value:
                    file_path = str(path_value)
            out.append(
                RetrievedItem(
                    modality=modality,
                    id=str(item_id),
                    score=float(1.0 - dist),
                    document=doc or "",
                    url=url,
                    file_path=file_path,
                    metadata=item_meta,
                )
            )
        return out

    def retrieve(self, query: str, top_k_each: int = 3) -> list[RetrievedItem]:
        text_q = self.text_embedder.embed_text([query])[0].tolist()
        image_q = self.clip_embedder.embed_text([query])[0].tolist()
        audio_q = self.clap_embedder.embed_text([query])[0].tolist()

        wiki_res = self.wiki.query(query_embeddings=[text_q], n_results=top_k_each)
        image_res = self.images.query(query_embeddings=[image_q], n_results=top_k_each)
        audio_res = self.audio.query(query_embeddings=[audio_q], n_results=top_k_each)

        merged = (
            self._normalize_results(wiki_res, "text")
            + self._normalize_results(image_res, "image")
            + self._normalize_results(audio_res, "audio")
        )

        merged.sort(key=lambda x: x.score, reverse=True)
        return merged

    def _build_context(self, items: list[RetrievedItem], max_items: int = 9) -> str:
        lines = []
        for i, item in enumerate(items[:max_items], start=1):
            if item.modality in {"image", "audio"}:
                lines.append(
                    f"[{i}] modality={item.modality} score={item.score:.4f} id={item.id}\n"
                    f"content={item.document}\n"
                    f"file_path={item.file_path or 'N/A'}"
                )
                continue
            lines.append(
                f"[{i}] modality={item.modality} score={item.score:.4f} id={item.id}\n"
                f"content={item.document}\n"
                f"url={item.url or 'N/A'}"
            )
        return "\n\n".join(lines)

    def answer(self, query: str, top_k_each: int = 3) -> dict[str, Any]:
        if not SETTINGS.azure_api_key or not SETTINGS.azure_endpoint:
            raise ValueError(
                "Missing Azure OpenAI credentials. Set AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT."
            )

        retrieved = self.retrieve(query, top_k_each=top_k_each)
        context = self._build_context(retrieved)

        system_prompt = (
            "You are a multimodal retrieval assistant. Use the provided retrieved context from text, "
            "image captions, and audio descriptions. If evidence is weak, say so clearly."
        )

        user_prompt = (
            f"Question: {query}\n\n"
            f"Retrieved context:\n{context}\n\n"
            "Answer with: (1) concise answer, (2) evidence summary grouped by modality, "
            "(3) confidence (high/medium/low).\n"
            "For references, do not use numeric 'source [n]' citations. Instead, mention concrete references:\n"
            "- Text: cite URL(s)\n"
            "- Image: cite file_path(s)\n"
            "- Audio: cite file_path(s)"
        )

        resp = self.client.chat.completions.create(
            model=SETTINGS.azure_gpt_deployment,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )

        return {
            "query": query,
            "answer": resp.choices[0].message.content,
            "retrieved": [
                (
                    {
                        "modality": x.modality,
                        "id": x.id,
                        "score": x.score,
                        "document": x.document,
                        "file_path": x.file_path,
                    }
                    if x.modality in {"image", "audio"}
                    else {
                        "modality": x.modality,
                        "id": x.id,
                        "score": x.score,
                        "document": x.document,
                        "url": x.url,
                    }
                )
                for x in retrieved
            ],
        }
