import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()


@dataclass
class Settings:
    chroma_persist_dir: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    wiki_json_path: str = os.getenv("WIKI_JSON_PATH", "./wikipedia_embeddings.json")

    azure_api_key: str = os.getenv("AZURE_OPENAI_API_KEY", "")
    azure_endpoint: str = os.getenv("AZURE_OPENAI_ENDPOINT", "")
    azure_api_version: str = os.getenv(
        "AZURE_OPENAI_API_VERSION",
        os.getenv("OPENAI_API_VERSION", "2024-12-01-preview"),
    )
    azure_gpt_deployment: str = os.getenv(
        "AZURE_OPENAI_GPT_DEPLOYMENT",
        os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4.1"),
    )

    image_dataset_name: str = os.getenv("IMAGE_DATASET", "KoalaAI/StockImages-CC0")
    audio_dataset_name: str = os.getenv("AUDIO_DATASET", "ashraq/esc50")
    media_assets_dir: str = os.getenv("MEDIA_ASSETS_DIR", "./media_assets")
    hf_home: str = os.getenv("HF_HOME", "./.hf_home")
    hf_datasets_cache: str = os.getenv("HF_DATASETS_CACHE", "./.hf_home/datasets")
    hf_hub_cache: str = os.getenv("HUGGINGFACE_HUB_CACHE", "./.hf_home/hub")
    transformers_cache: str = os.getenv("TRANSFORMERS_CACHE", "./.hf_home/transformers")


SETTINGS = Settings()


def configure_local_caches() -> None:
    # Keep all model/dataset caches inside the project to avoid permission issues.
    mapping = {
        "HF_HOME": SETTINGS.hf_home,
        "HF_DATASETS_CACHE": SETTINGS.hf_datasets_cache,
        "HUGGINGFACE_HUB_CACHE": SETTINGS.hf_hub_cache,
        "TRANSFORMERS_CACHE": SETTINGS.transformers_cache,
    }
    for key, value in mapping.items():
        abs_path = str(Path(value).resolve())
        os.environ[key] = abs_path
        Path(abs_path).mkdir(parents=True, exist_ok=True)

    Path(SETTINGS.media_assets_dir).resolve().mkdir(parents=True, exist_ok=True)
