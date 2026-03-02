from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
from transformers import AutoProcessor, ClapModel


class TextModel:
    """Default text embedding model wrapper (Sentence-Transformers)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        try:
            self.model = SentenceTransformer(model_name)
        except Exception:
            self.model = SentenceTransformer(model_name, local_files_only=True)

    def embed_text(self, texts: Sequence[str]) -> np.ndarray:
        return self.model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )


class ImageModel:
    """Default image embedding model wrapper (CLIP via Sentence-Transformers)."""

    def __init__(self, model_name: str = "clip-ViT-B-32") -> None:
        try:
            self.model = SentenceTransformer(model_name)
        except Exception:
            self.model = SentenceTransformer(model_name, local_files_only=True)

    def embed_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        return self.model.encode(
            list(images),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def embed_text(self, texts: Sequence[str]) -> np.ndarray:
        return self.model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )


class AudioModel:
    """Default audio embedding model wrapper (CLAP)."""

    def __init__(self, model_name: str = "laion/clap-htsat-unfused") -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            self.processor = AutoProcessor.from_pretrained(model_name)
            self.model = ClapModel.from_pretrained(model_name).to(self.device)
        except Exception:
            self.processor = AutoProcessor.from_pretrained(model_name, local_files_only=True)
            self.model = ClapModel.from_pretrained(model_name, local_files_only=True).to(self.device)
        self.model.eval()

    @staticmethod
    def _extract_feature_tensor(features: object) -> torch.Tensor:
        if isinstance(features, torch.Tensor):
            return features
        pooler_output = getattr(features, "pooler_output", None)
        if isinstance(pooler_output, torch.Tensor):
            return pooler_output
        hidden = getattr(features, "last_hidden_state", None)
        if isinstance(hidden, torch.Tensor):
            return hidden.mean(dim=1)
        raise TypeError(f"Unsupported CLAP feature output type: {type(features)!r}")

    @staticmethod
    def _resample_linear(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        if orig_sr == target_sr:
            return np.asarray(audio, dtype=np.float32)
        if audio.size == 0:
            return np.asarray(audio, dtype=np.float32)

        audio = np.asarray(audio, dtype=np.float32)
        duration = audio.shape[0] / float(orig_sr)
        target_len = max(1, int(round(duration * target_sr)))
        x_old = np.linspace(0.0, duration, num=audio.shape[0], endpoint=False)
        x_new = np.linspace(0.0, duration, num=target_len, endpoint=False)
        return np.interp(x_new, x_old, audio).astype(np.float32)

    def embed_audio_arrays(self, audio_arrays: Sequence[np.ndarray], sampling_rate: int) -> np.ndarray:
        target_sr = int(getattr(self.processor.feature_extractor, "sampling_rate", sampling_rate))
        processed_arrays = [
            self._resample_linear(np.asarray(a, dtype=np.float32), sampling_rate, target_sr)
            for a in audio_arrays
        ]
        with torch.no_grad():
            inputs = self.processor(
                audio=processed_arrays,
                sampling_rate=target_sr,
                return_tensors="pt",
                padding=True,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            audio_features = self._extract_feature_tensor(self.model.get_audio_features(**inputs))
            audio_features = torch.nn.functional.normalize(audio_features, p=2, dim=1)
        return audio_features.cpu().numpy()

    def embed_text(self, texts: Sequence[str]) -> np.ndarray:
        with torch.no_grad():
            inputs = self.processor(text=list(texts), return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            text_features = self._extract_feature_tensor(self.model.get_text_features(**inputs))
            text_features = torch.nn.functional.normalize(text_features, p=2, dim=1)
        return text_features.cpu().numpy()
